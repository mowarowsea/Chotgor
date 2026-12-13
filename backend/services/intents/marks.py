"""意図タグの解釈 — 書式・ID 断片の解決・新規意図の作成を1か所にまとめる。

拾い上げ（pickup.py）・行動権（actions/runner.py）・1on1 本文タグ
（character_actions/intent_settler.py）が共有する（docs/spec/aliveness.md §4.3）。

意図 ID は本人へ短縮8桁（WM スレッドと同じ short_thread_id）で見せ、本人が書いた断片は
「その場で見せた意図」の中で前方一致で解決する。曖昧・該当なしは適用しない
（本人の書き間違いで別の意図を閉じない）。
"""

import re
from datetime import datetime

from backend.services.memory.format import short_thread_id

# 書式は本人向け設問文と対で維持すること。ID は短縮・完全のどちらも受ける。
NEW_RE = re.compile(r"\[INTENT_NEW:\s*([^|\]]+?)\s*(?:\|\s*([^\]]*?)\s*)?\]")
FULFILLED_RE = re.compile(r"\[INTENT_FULFILLED:\s*([0-9a-fA-F-]+)\s*\]")
SETTLED_RE = re.compile(r"\[INTENT_SETTLED:\s*([0-9a-fA-F-]+)\s*\]")
RELEASE_RE = re.compile(r"\[INTENT_RELEASE:\s*([0-9a-fA-F-]+)\s*\]")
SOURED_RE = re.compile(r"\[INTENT_SOURED:\s*([0-9a-fA-F-]+)\s*\|\s*([^\]]+?)\s*\]")

# 1回の問い合わせで作れる新規意図の上限（暴走ガード）。整理側（終端・一区切り）には上限を置かない
# — 入口と出口が同じ枠を奪い合うと在庫が減らなくなる（めぐり §4.3）。
MAX_NEW_INTENTS = 3

# 新規意図の source_kind 推定に使う閾値（現在圧が最も高い源を当てる。全部低ければ none）
_SOURCE_KIND_MIN = 0.5

# 「なければないでいい」への素直な返答が、そのまま意図として登録される事故を塞ぐ。
_EMPTY_DESCRIPTIONS = {
    "なし", "無し", "特になし", "特に無し", "ない", "無い",
    "なかった", "特にない", "特にありません", "ありません", "none", "-", "—",
}

# 本人向け設問で共有する一行（書式の説明）
NEW_INTENT_FORMAT_LINE = (
    "`[INTENT_NEW: あなたの言葉のまま | 相手]`（相手は user / npc:名前 / self のどれか。省略可）"
)


def intent_ref(intent) -> str:
    """本人へ見せる意図 ID（短縮8桁）。"""
    return short_thread_id(str(intent.id))


def resolve_intent_ref(ref: str, intents: list) -> str | None:
    """本人が書いた ID 断片を、見せた意図の完全 ID へ解決する（前方一致・一意のときだけ）。"""
    ref = (ref or "").strip().lower()
    if not ref:
        return None
    hits = [i for i in intents if str(i.id).lower().startswith(ref)]
    if len(hits) == 1:
        return str(hits[0].id)
    return None


def _resolve_all(regex, text: str, intents: list) -> list[str]:
    """タグの ID 断片を解決し、重複を除いて出現順に返す。"""
    out: list[str] = []
    for m in regex.finditer(text or ""):
        iid = resolve_intent_ref(m.group(1), intents)
        if iid and iid not in out:
            out.append(iid)
    return out


def parse_new_intents(text: str) -> list[dict]:
    """[INTENT_NEW] を抽出する（上限 MAX_NEW_INTENTS・「なし」だけは捨てる）。

    Returns:
        [{"description": str, "target": str | None}]
    """
    new: list[dict] = []
    for m in NEW_RE.finditer(text or ""):
        description = m.group(1).strip()
        target = (m.group(2) or "").strip() or None
        if target and target not in ("user", "self") and not target.startswith("npc:"):
            # 書式外の相手表記は npc 扱いに正規化する（本人の言葉は description 側にある）
            target = f"npc:{target}"
        if description and description.strip("。．.!！ 　").lower() not in _EMPTY_DESCRIPTIONS:
            new.append({"description": description, "target": target})
    return new[:MAX_NEW_INTENTS]


def parse_marks(text: str, intents: list) -> dict:
    """意図操作タグを抽出し、ID を見せた意図の中で解決する。

    Returns:
        {"new": [...], "fulfilled": [id], "settled": [id], "release": [id],
         "soured": [{"id", "words"}]}。解決できなかったものは含まない。
    """
    soured: list[dict] = []
    for m in SOURED_RE.finditer(text or ""):
        iid = resolve_intent_ref(m.group(1), intents)
        if iid and all(s["id"] != iid for s in soured):
            soured.append({"id": iid, "words": m.group(2).strip()})
    return {
        "new": parse_new_intents(text),
        "fulfilled": _resolve_all(FULFILLED_RE, text, intents),
        "settled": _resolve_all(SETTLED_RE, text, intents),
        "release": _resolve_all(RELEASE_RE, text, intents),
        "soured": soured,
    }


def apply_resolutions(sqlite, marks: dict, exclude_id: str | None = None) -> dict:
    """parse_marks の fulfilled / settled を適用する（fulfilled 優先・exclude_id は触らない）。

    Returns:
        {"fulfilled": [id], "settled": [id]}（実際に遷移したものだけ）。
    """
    fulfilled: list[str] = []
    settled: list[str] = []
    for iid in marks.get("fulfilled", []):
        if iid != exclude_id and sqlite.resolve_intent(iid, "fulfilled"):
            fulfilled.append(iid)
    for iid in marks.get("settled", []):
        if iid != exclude_id and iid not in fulfilled and sqlite.settle_intent(iid):
            settled.append(iid)
    return {"fulfilled": fulfilled, "settled": settled}


def guess_source_kind(pressures: dict) -> str:
    """新規意図の source_kind を現在圧から推定する。

    本人に圧の名前を聞くのは過機械化なので、作成時点で最も高い圧を源とみなす
    （全部低ければ "none"）。誤推定のコストは小さく、意味層（description）は本人の言葉のまま。
    """
    best_kind, best_value = "none", _SOURCE_KIND_MIN
    for kind in ("social", "boredom", "body"):
        value = float(pressures.get(kind, 0.0))
        if value >= best_value:
            best_kind, best_value = kind, value
    return best_kind


def create_intents(
    sqlite, character_id: str, items: list[dict], *,
    born_from: str, now: datetime | None = None,
) -> list[str]:
    """parse_new_intents の結果から意図を作る（intent.created 封筒込み）。作った ID を返す。"""
    if not items:
        return []
    from backend.services.pressure import compute_pressures

    source_kind = guess_source_kind(compute_pressures(sqlite, character_id, now=now))
    created: list[str] = []
    for item in items:
        intent = sqlite.create_intent(
            character_id,
            item["description"],
            target=item["target"],
            source_kind=source_kind,
            born_from=born_from,
        )
        created.append(str(intent.id))
    return created
