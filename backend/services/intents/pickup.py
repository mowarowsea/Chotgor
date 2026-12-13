"""意図の拾い上げ — 本人への問いかけで意図を発見・裁定する。

拾い上げは2点（docs/spec/aliveness.md §4.3）:
    - 夜間 Chronicle 同乗（batch/chronicle_job.py の末尾から呼ばれる）
    - うつつシーン完走後（services/scenario_chat/service.run_usual_days_scene の末尾）

1on1 直後のフックは作らない — 会話で芽生えた意図は WM に残り、
**夢の中で発見される**（欲求は事後に遡って発見される、の実装）。

問いの原則:
    - 「あとに残りそうな『〜したい』はある？　なければないでいい。」（捏造の遮断）
    - 重複気味の意図は機械でマージせず、既存 active 一覧を設問に添えて本人に束ねさせる
    - 終端遷移は機械が候補（14日超 active）を挙げるだけで、種別は本人が裁く
    - 「満ちた」を宣言できる経路をここに置く（2026-08-27）。行動権の帰還だけが fulfilled への
      道だと、1on1 で話し切った意図が active のまま滞留し、毎ターン block_motive に載り続ける
    - 「一区切り（settled）」も選べる（2026-09-21）。終端せずに意図圧だけ落とす遷移で、
      「まだ納得してはいないが今は落ち着いた」を表す唯一の語彙
    - **回答上限は入口と出口で分ける**（2026-09-21）。新規は3件までだが、整理（終端・一区切り）は
      無制限。以前は設問が全操作まとめて「1〜3個まで」と書いていたため、在庫が溜まっても
      3枠しか使えず、しかも筆頭の「新しく残したい」に枠を食われていた
"""

import logging
import re
from datetime import datetime

from backend.services.character_query import ask_character
from backend.services.memory.format import short_date
from backend.services.intents.lifecycle import stale_candidates
from backend.services.pressure import compute_pressures

logger = logging.getLogger(__name__)

# 返答から意図操作を拾うタグ。書式は本人向け設問文と対で維持すること。
_NEW_RE = re.compile(r"\[INTENT_NEW:\s*([^|\]]+?)\s*(?:\|\s*([^\]]*?)\s*)?\]")
_FULFILLED_RE = re.compile(r"\[INTENT_FULFILLED:\s*([0-9a-fA-F-]+)\s*\]")
_SETTLED_RE = re.compile(r"\[INTENT_SETTLED:\s*([0-9a-fA-F-]+)\s*\]")
_RELEASE_RE = re.compile(r"\[INTENT_RELEASE:\s*([0-9a-fA-F-]+)\s*\]")
_SOURED_RE = re.compile(r"\[INTENT_SOURED:\s*([0-9a-fA-F-]+)\s*\|\s*([^\]]+?)\s*\]")

# 新規意図の source_kind 推定に使う閾値（現在圧が最も高い源を当てる。全部低ければ none）
_SOURCE_KIND_MIN = 0.5

# 一晩に拾い上げる新規意図の上限（暴走ガード）。整理側（終端・一区切り）には上限を置かない
# — 入口と出口が同じ枠を奪い合うと在庫が減らなくなる（めぐり §4.3）。
_MAX_NEW_INTENTS = 3

# この件数を超えて抱えているときは、設問に「整理していい」の一行を添える。
# 促すだけで、何を残すかを決めるのは本人（機械は候補を挙げ、本人が裁く）。
_TIDY_HINT_THRESHOLD = 10

# 「なければないでいい」への素直な返答が、そのまま意図として登録される事故を塞ぐ。
# description がこれらだけの [INTENT_NEW] は捨てる。
_EMPTY_DESCRIPTIONS = {
    "なし", "無し", "特になし", "特に無し", "ない", "無い",
    "なかった", "特にない", "特にありません", "ありません", "none", "-", "—",
}


def _guess_source_kind(pressures: dict) -> str:
    """新規意図の source_kind を現在圧から推定する。

    本人に圧の名前を聞くのは過機械化なので、拾い上げ時点で最も高い圧を
    源とみなす（全部低ければ "none"）。誤推定のコストは意図圧の増減カーブが
    少しずれるだけで、意味層（description）は本人の言葉のまま保たれる。
    """
    best_kind, best_value = "none", _SOURCE_KIND_MIN
    for kind in ("social", "boredom", "body"):
        value = float(pressures.get(kind, 0.0))
        if value >= best_value:
            best_kind, best_value = kind, value
    return best_kind


def build_pickup_question(
    active_intents: list,
    stale: list,
) -> str:
    """拾い上げの設問文を組み立てる。

    Args:
        active_intents: 既存の active 意図（束ね・重複判断の材料として添える）。
        stale: 終端遷移の候補（14日超 active。手放す／満ちた／不満／継続は本人が選ぶ）。

    Returns:
        ask_character に渡す設問テキスト。
    """
    lines = [
        "一日の振り返りのついでに、ひとつだけ。",
        "",
        "あとに残りそうな「〜したい」はある？　**なければないでいい。**",
        "無理にひねり出さないで。本当に残っているものだけを、あなたの言葉のままで。",
        "",
        "ここに書き留めるのは、**自分から動けば叶うもの**——いつ動くかを自分で決められる"
        "「〜したい」だけ（話す・聞く・調べる・出かける・やってみる）。",
        "相手が言う気になるのを待つもの、条件がそろうのを待つもの、「いつか機会が来たら」のものは、"
        "ここには書かなくていい。それはワーキングメモリやいつもの記憶の中で持ち続けられる。",
    ]
    if active_intents:
        lines += [
            "",
            "いまあなたの中にあるもの（すでに書き留めてある分）:",
        ]
        for intent in active_intents:
            bits = []
            if intent.target:
                bits.append(f"相手: {intent.target}")
            since = short_date(getattr(intent, "created_at", None))
            if since:
                bits.append(f"{since}から")
            suffix = "（" + "・".join(bits) + "）" if bits else ""
            lines.append(f"- [{intent.id}] {intent.description}{suffix}")
        lines += [
            "新しく挙げるものが上のどれかと同じ・ほぼ同じなら、挙げ直さなくていい。",
            "上のうち、待つものになっているものがあれば手放していい"
            "（ワーキングメモリに残っていれば、そこで持ち続けられる）。",
        ]
    if len(active_intents) > _TIDY_HINT_THRESHOLD:
        # 在庫が膨らんでいる事実だけを伝える。何を残すかは本人が決める。
        lines += [
            "",
            f"いま {len(active_intents)} 件抱えている。多いと思うなら、"
            "この機会にまとめて整理してかまわない（**何件でもいい**）。",
        ]
    if stale:
        lines += [
            "",
            "それと、書き留めてからしばらく経っているものがある。いまどうなってる？　"
            "もう果たしたのか、手放していいのか、叶わないままもどかしいのか——"
            "このまま持っておく、でも構わない:",
        ]
        for intent in stale:
            # 「しばらく経っている」だけでは、どれだけ抱えていたのか本人が判断できない。
            # 手放す／果たした／もどかしい の裁定は、経った長さが分かって初めて選べる。
            since = short_date(getattr(intent, "created_at", None))
            suffix = f"（{since}から）" if since else ""
            lines.append(f"- [{intent.id}] {intent.description}{suffix}")
    lines += [
        "",
        "答え方（当てはまるものだけ）:",
        "- 新しく残したい: `[INTENT_NEW: あなたの言葉のまま | 相手]`"
        "（相手は user / npc:名前 / self のどれか。省略可）"
        f"— **{_MAX_NEW_INTENTS}件まで**",
        "- もう果たした・満ちた: `[INTENT_FULFILLED: id]`",
        "- まだ持っているけれど、今は落ち着いた: `[INTENT_SETTLED: id]`"
        "（手放すのではない。時間が経てばまた頭をもたげる）",
        "- 手放す: `[INTENT_RELEASE: id]`",
        "- 叶わないまま不満になっている: `[INTENT_SOURED: id | 不満の言葉]`",
        "- 上の4つ（果たした／落ち着いた／手放す／不満）に**件数の制限はない**。"
        "いくつでも挙げていい。",
        "- 何もなければ、タグは書かなくていい"
        "（触れなかったものは、そのまま持ち続ける扱いになる）。",
    ]
    return "\n".join(lines)


def parse_pickup_response(text: str) -> dict:
    """本人の返答から意図操作を抽出する。

    Args:
        text: 本人の返答テキスト。

    Returns:
        {"new": [{"description": str, "target": str|None}],
         "fulfilled": [id, ...],
         "settled": [id, ...],
         "release": [id, ...],
         "soured": [{"id": str, "words": str}]} の辞書。
        new 以外に件数上限は無い（整理を3件で頭打ちにすると在庫が減らない）。
    """
    text = text or ""
    new: list[dict] = []
    for m in _NEW_RE.finditer(text):
        description = m.group(1).strip()
        target = (m.group(2) or "").strip() or None
        if target and target not in ("user", "self") and not target.startswith("npc:"):
            # 書式外の相手表記は npc 扱いに正規化する（本人の言葉は description 側にある）
            target = f"npc:{target}"
        # 「なければないでいい」への素直な返答が意図として登録される事故を塞ぐ
        if description and description.strip("。．.!！ 　").lower() not in _EMPTY_DESCRIPTIONS:
            new.append({"description": description, "target": target})
    fulfilled = [m.group(1).strip() for m in _FULFILLED_RE.finditer(text)]
    settled = [m.group(1).strip() for m in _SETTLED_RE.finditer(text)]
    release = [m.group(1).strip() for m in _RELEASE_RE.finditer(text)]
    soured = [
        {"id": m.group(1).strip(), "words": m.group(2).strip()}
        for m in _SOURED_RE.finditer(text)
    ]
    return {
        "new": new[:_MAX_NEW_INTENTS],
        "fulfilled": fulfilled,
        "settled": settled,
        "release": release,
        "soured": soured,
    }


async def run_intent_pickup(
    character_id: str,
    sqlite,
    settings: dict,
    *,
    born_from: str,
    memory_manager=None,
    working_memory_manager=None,
    now: datetime | None = None,
) -> dict:
    """意図の拾い上げを1回実行する（Chronicle 同乗／うつつシーン完走後の共通実装）。

    1. active 意図から終端遷移の候補（14日超）を挙げる
    2. ask_character（1on1 同等のシステムプロンプト）で本人に問う
    3. 返答のタグを適用する:
       - INTENT_NEW → create_intent（intent.created 封筒）
       - INTENT_FULFILLED → resolve_intent(fulfilled)（intent.fulfilled 封筒）
       - INTENT_SETTLED → settle_intent（intent.settled 封筒。status は active のまま）
       - INTENT_RELEASE → resolve_intent(expired)（intent.expired 封筒）
       - INTENT_SOURED → resolve_intent(soured)＋不満の言葉を記憶へ刻む
         （不満化＝利害と合流）

    Args:
        character_id: 対象キャラクター。
        sqlite: SQLiteStore。
        settings: グローバル設定辞書。
        born_from: "night_chronicle" / "usual_scene"（拾い上げ地点の記録）。
        memory_manager: InscribedMemoryManager（soured の言葉の刻み込みに使う。省略可）。
        working_memory_manager: WM マネージャー（1on1 同等ブロック注入用。省略可）。
        now: 基準時刻（テスト注入用）。

    Returns:
        {"status": ..., "created": int, "fulfilled": int, "settled": int,
         "expired": int, "soured": int} の集計 dict。
    """
    char = sqlite.get_character(character_id)
    if char is None:
        return {"status": "error", "error": f"キャラクターが見つかりません: {character_id}"}
    ghost_model = getattr(char, "ghost_model", None)
    if not ghost_model:
        return {"status": "skipped", "reason": "ghost_model 未設定"}

    active = sqlite.list_intents(character_id, status="active")
    # 圧力は新規意図の source_kind 推定（由来の記録）にだけ使う。意図圧には掛からない
    pressures = compute_pressures(sqlite, character_id, now=now)
    # 一区切り済みの意図は起点が移っているため裁定候補から外れる（めぐり §4.3）
    settled_map = sqlite.latest_settled_map(character_id)
    stale = stale_candidates(active, now=now, settled_map=settled_map)

    question = build_pickup_question(active, stale)
    response = await ask_character(
        character_id=character_id,
        preset_id=ghost_model,
        messages=[{"role": "user", "content": question}],
        sqlite=sqlite,
        settings=settings,
        recall_query=None,
        feature_label="intent_pickup",
        working_memory_manager=working_memory_manager,
    )
    if not response:
        return {"status": "error", "error": "本人からの返答が取得できませんでした"}

    parsed = parse_pickup_response(response)
    valid_ids = {i.id for i in active}
    created = 0
    for item in parsed["new"]:
        sqlite.create_intent(
            character_id,
            item["description"],
            target=item["target"],
            source_kind=_guess_source_kind(pressures),
            born_from=born_from,
        )
        created += 1
    fulfilled_count = 0
    for intent_id in parsed["fulfilled"]:
        if intent_id in valid_ids and sqlite.resolve_intent(intent_id, "fulfilled"):
            fulfilled_count += 1
    settled_count = 0
    for intent_id in parsed["settled"]:
        # 終端ではない — status は active のまま、意図圧の起点だけが今へ移る
        if intent_id in valid_ids and sqlite.settle_intent(intent_id):
            settled_count += 1
    expired_count = 0
    for intent_id in parsed["release"]:
        if intent_id in valid_ids and sqlite.resolve_intent(intent_id, "expired"):
            expired_count += 1
    soured_count = 0
    for item in parsed["soured"]:
        if item["id"] not in valid_ids:
            continue
        resolved = sqlite.resolve_intent(item["id"], "soured", words=item["words"])
        if resolved is None:
            continue
        soured_count += 1
        # 不満の言葉を記憶へ刻む（不満化＝利害と合流）。embedding 障害等で失敗しても
        # 遷移自体は成立させる（言葉は intent.payload に凍結済み）。
        if memory_manager is not None and item["words"]:
            try:
                memory_manager.write_inscribed_memory(
                    character_id=character_id,
                    content=f"叶わなかった「{resolved.description}」への不満: {item['words']}",
                    category="contextual",
                    contextual_importance=0.7,
                    user_importance=0.5,
                    source_preset_id=ghost_model,
                )
            except Exception:
                logger.exception("不満の刻み込みに失敗 char=%s intent=%s", char.name, item["id"])

    logger.info(
        "意図の拾い上げ完了 char=%s born_from=%s created=%d fulfilled=%d settled=%d "
        "expired=%d soured=%d",
        char.name, born_from, created, fulfilled_count, settled_count,
        expired_count, soured_count,
    )
    return {
        "status": "success",
        "created": created,
        "fulfilled": fulfilled_count,
        "settled": settled_count,
        "expired": expired_count,
        "soured": soured_count,
    }
