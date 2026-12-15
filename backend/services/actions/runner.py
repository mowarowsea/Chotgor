"""行動権ランナー — 閾値評価・本人問い合わせ・行動実行・帰還の実装。

原則（docs/spec/aliveness.md §4 冒頭・§5.3）:
    - 乱数は世界に置き意志に置かない（評価タイミングのジッターは世界の物理、
      「やるかどうか」は本人の選択のみで決まる）
    - 下流で丸めない（本人の言葉・選択をそのまま執行する）
    - コストガード: 行動問い合わせ 6回/日・行動実行 3回/日（設定で変更可）
"""

import logging
import random
import re
import uuid
from datetime import datetime, timedelta

from dataclasses import dataclass, field

from backend.character_actions import playground
from backend.services.character_query import ask_character_with_tools
from backend.services.intents.lifecycle import intent_pressure
from backend.services.intents.marks import (
    MAX_NEW_INTENTS,
    NEW_INTENT_FORMAT_LINE,
    apply_resolutions,
    create_intents,
    intent_ref,
    parse_marks,
    parse_new_intents,
    resolve_intent_ref,
)
from backend.services.pressure import compute_pressures

logger = logging.getLogger(__name__)

# 行動問い合わせを起こす意図圧の閾値
_URGE_THRESHOLD = 0.7
# 問い合わせに載せる意図の上限（多すぎる選択肢は選択を薄める）。
# 2件だった頃は、圧降順＝実質「古い順」のため3位以下が行動権に一度も出ないまま
# 14日の裁定へ流れていた（docs/adr/2026-12-13_aliveness_legacy.md「行動権の候補を4件にした」）。
_MAX_CANDIDATES = 4
# 同じ意図で連続実行しないためのクールダウン日数。settled（§4.3）を打ち忘れたときの保険で、
# 「反応を見たい」型のように完了条件が無い意図が毎日 push され続けるのを物理側で止める。
_ACTION_COOLDOWN_DAYS = 3
# 行動権の評価周期（分）と、ジッターの最大幅（分）
_EVAL_PERIOD_MINUTES = 120
_JITTER_MAX_MINUTES = 60
# 日次コストガードの既定値
_DEFAULT_INQUIRY_CAP = 6
_DEFAULT_EXEC_CAP = 3
# 作業ターンの返答を action payload に残す上限文字数
_WORK_RESULT_MAX_CHARS = 2000
# 調べものの回数の目安（設問に書くだけ。機械的な上限ではない — docs/adr/2026-12-13_research_work_turn.md）
_RESEARCH_TOOL_HINT_COUNT = 10
# 遊ぶ（play）の作業ターンで shell を叩ける手数（docs/spec/playground.md「手数の予算」）
PLAY_SHELL_BUDGET = 30


@dataclass(frozen=True)
class ActionMenu:
    """行動メニュー1件の定義（めぐり §5.3 の台帳）。

    タグの書式・設問文の説明行・実行の振り分け・相手・帰還の方式はすべてここから引く。
    メニューを足すときはこの台帳に1件足し、kind に応じた実行が無ければ run_action_cycle に足す。

    Attributes:
        tag: `[ACTION: id | tag | 中身]` のタグ値。
        toggle_key: characters.action_menu のキー（キャラ設定画面のトグル）。
        line: 設問の説明行（{user_label} を埋める）。
        body_help: 中身の説明。
        kind: "push" / "scene" / "work"（作業ターン）。
        counterpart: action.performed の相手。"user" / "intent"（意図の相手。self は除く）/ None。
        work_opening / work_lines / work_closing / work_done: 作業ターンの設問と結果の要約（kind="work" のみ）。
    """

    tag: str
    toggle_key: str
    line: str
    body_help: str
    kind: str
    counterpart: str | None
    work_opening: str = ""
    work_lines: tuple[str, ...] = field(default_factory=tuple)
    work_closing: str = ""
    work_done: str = ""


ACTION_MENUS: tuple[ActionMenu, ...] = (
    ActionMenu(
        tag="push", toggle_key="push",
        line="{user_label} に自分からメッセージを送る（新しい会話として届く）",
        body_help="送るメッセージ本文（あなたの言葉のまま届く）",
        kind="push", counterpart="user",
    ),
    ActionMenu(
        tag="research", toggle_key="research",
        line=(
            "気になっていることを調べる・探す（何度検索してもいいし、ページを開いて読める。"
            "答えだけでなく、次にやることの材料探しにも）"
        ),
        body_help="調べたいこと",
        kind="work", counterpart="intent",
        work_opening="調べよう。",
        work_lines=(
            "`web_search` で検索して、気になったページは `web_read` で開いて読める。"
            f"納得するまで続けていい（目安は合わせて{_RESEARCH_TOOL_HINT_COUNT}回くらい）。",
            "答えを探すだけでなく、次にやることの材料を探してもいい。",
        ),
        work_closing="調べ終えたら、わかったこと・わからなかったこと・次に気になったことを、自分の言葉で短く。",
        work_done="「{theme}」を調べた",
    ),
    ActionMenu(
        tag="scene", toggle_key="impromptu_scene",
        line="予定外だけど、ちょっと出かける（日常のひとコマ）",
        body_help="空でいい",
        kind="scene", counterpart=None,
    ),
    ActionMenu(
        tag="ponder", toggle_key="ponder",
        line=(
            "じっくり考える・考えをまとめる（外には出ない。"
            "まとまったことを書き留めたり、新しい「〜したい」を見つけたりできる）"
        ),
        body_help="考えたいこと",
        kind="work", counterpart=None,
        work_opening="考えよう。",
        work_lines=("外には出ない、ひとりで考える時間。じっくり考えて、考えをまとめていい。",),
        work_closing="考え終えたら、どこまで考えたか・何が残ったかを、自分の言葉で短く。",
        work_done="「{theme}」について考えた",
    ),
    ActionMenu(
        tag="play", toggle_key="play",
        line="自分の playground で遊ぶ（シェルを叩いて、CTF でもスクリプトでも何でも）",
        body_help="やりたいこと",
        kind="work", counterpart=None,
        work_opening="遊ぼう。",
        work_lines=(
            f"`shell` で自分の playground を好きに叩いていい。この時間は {PLAY_SHELL_BUDGET} 手まで"
            "（残りが少なくなったら知らせる。使い切ったら続きは次の機会に）。",
            "続きをやりたいものは、メモやスクリプトを /keep か /secret_base に置いておけば次も残っている。",
        ),
        work_closing="遊び終えたら、何をやったか・どこまで行ったか・続きにやりたいことを、自分の言葉で短く。",
        work_done="「{theme}」で遊んだ",
    ),
)

# 行動メニューのトグルキー（characters.action_menu。スケジューラ・設定画面と共有）
ACTION_MENU_KEYS = tuple(m.toggle_key for m in ACTION_MENUS)

# 本人の選択タグ（タグ値は台帳から作る。ID は短縮8桁・完全のどちらも受ける）
_ACTION_RE = re.compile(
    r"\[ACTION:\s*([0-9a-fA-F-]+)\s*\|\s*("
    + "|".join(re.escape(m.tag) for m in ACTION_MENUS)
    + r")\s*(?:\|\s*([^\]]*?)\s*)?\]"
)


def jittered_slot_time(character_id: str, slot_start: datetime) -> datetime:
    """評価スロットのジッター済み時刻を決定論導出する（乱数は世界に置く）。

    同じキャラ・同じスロットなら常に同じ時刻。ジッターは「いつ評価するか」だけを
    揺らし、「やるかどうか」には一切関与しない。

    Args:
        character_id: キャラクター ID（シードの一部）。
        slot_start: スロットの開始時刻（_EVAL_PERIOD_MINUTES の格子）。

    Returns:
        slot_start + ジッター（0〜_JITTER_MAX_MINUTES 分）。
    """
    rng = random.Random(f"meguri-action:{character_id}:{slot_start.isoformat()}")
    from datetime import timedelta
    return slot_start + timedelta(minutes=rng.randint(0, _JITTER_MAX_MINUTES))


def evaluate_action_urge(sqlite, character_id: str, now: datetime | None = None) -> list:
    """閾値評価（純関数・無料）— 意図圧が閾値を超えた active 意図を返す。

    Args:
        sqlite: SQLiteStore。
        character_id: 対象キャラクター。
        now: 基準時刻。

    直近 _ACTION_COOLDOWN_DAYS 日に実行済みの意図は候補から外す（同一意図の連続実行の抑止）。

    Returns:
        意図圧の高い順に並んだ候補 Intent リスト（最大 _MAX_CANDIDATES 件）。
        閾値超えが無ければ空リスト（LLM は呼ばれない）。
    """
    active = sqlite.list_intents(character_id, status="active")
    if not active:
        return []
    now = now or datetime.now()
    settled_map = sqlite.latest_settled_map(character_id)
    last_action = sqlite.last_action_at_map(character_id)
    cooldown = timedelta(days=_ACTION_COOLDOWN_DAYS)
    scored = [
        (intent_pressure(i, now=now, settled_at=settled_map.get(i.id)), i)
        for i in active
        if not (
            last_action.get(i.id) is not None
            and now - last_action[i.id] < cooldown
        )
    ]
    hot = [(p, i) for p, i in scored if p >= _URGE_THRESHOLD]
    hot.sort(key=lambda t: t[0], reverse=True)
    return [i for _, i in hot[:_MAX_CANDIDATES]]


def action_urge_snapshot(sqlite, character_id: str, now: datetime | None = None) -> dict:
    """閾値評価の全景を返す（決定ログ・予報パネル共用の観測用純関数）。

    evaluate_action_urge が「閾値超えだけ」を返すのに対し、こちらは active 意図
    すべての意図圧と現在圧力を返す。「閾値未達 0.52/0.7」のような不発理由の材料と、
    予報パネルの診断ヘッダの両方がこれを使う。LLM 不使用・副作用なし。

    Args:
        sqlite: SQLiteStore。
        character_id: 対象キャラクター。
        now: 基準時刻。None なら現在時刻。

    Returns:
        {"threshold": float, "pressures": {social/boredom/body: float},
         "intents": [{"intent_id", "description", "source_kind", "pressure"}...]}
        （intents は意図圧降順）。
    """
    active = sqlite.list_intents(character_id, status="active")
    pressures = compute_pressures(sqlite, character_id, now=now)
    settled_map = sqlite.latest_settled_map(character_id)
    scored = sorted(
        (
            {
                "intent_id": str(i.id),
                "description": i.description,
                "source_kind": i.source_kind,
                "pressure": round(
                    intent_pressure(i, now=now, settled_at=settled_map.get(i.id)), 3
                ),
            }
            for i in active
        ),
        key=lambda d: -d["pressure"],
    )
    return {
        "threshold": _URGE_THRESHOLD,
        "pressures": {k: round(float(v), 3) for k, v in pressures.items()},
        "intents": scored,
    }


def _enabled_menus(char) -> list[ActionMenu]:
    """キャラの行動メニュー設定で ON のものを台帳順に返す。"""
    menu = getattr(char, "action_menu", None) or {}
    if not isinstance(menu, dict):
        return []
    return [m for m in ACTION_MENUS if menu.get(m.toggle_key)]


def _build_action_question(candidates: list, menus: list[ActionMenu], user_label: str) -> str:
    """行動問い合わせの設問文を組み立てる。

    「しないならしないでいい」を必ず添える（捏造・義務化の遮断）。
    """
    lines = [
        "ふと、時間ができた。",
        "",
        "このところ、心の中にこれが残っている:",
    ]
    for intent in candidates:
        target = f"（相手: {intent.target}）" if intent.target else ""
        lines.append(f"- [{intent_ref(intent)}] {intent.description}{target}")
    lines += [
        "",
        "いま、これをする？　**しないならしないでいい。**",
        "気が向かなければ流していいし、代わりに記憶やスレッドを整えるだけでもいい。",
        "",
        "いま取れる行動:",
    ]
    for m in menus:
        lines.append(f"- {m.tag}: " + m.line.format(user_label=user_label or "相手"))
    lines += [
        "",
        "やるなら、返事のどこかにこう書いて:",
        f"  `[ACTION: 意図のid | {'/'.join(m.tag for m in menus)} | 中身]`",
        *(f"  - {m.tag} の中身 = {m.body_help}" for m in menus),
        "やらないなら、タグは書かなくていい。",
        "",
        "やらないものの中に、もう決着がついているものがあれば（いくつでも）:",
        "- まだ持っているけれど、今は落ち着いた: `[INTENT_SETTLED: 意図のid]`"
        "（手放すのではない。時間が経てばまた頭をもたげる）",
        "- もう果たした・満ちた: `[INTENT_FULFILLED: 意図のid]`",
    ]
    return "\n".join(lines)


def _parse_action_choice(text: str) -> dict | None:
    """本人の返答から行動の選択を抽出する。

    Returns:
        {"intent_ref": str（本人が書いた ID 断片）, "menu": str, "body": str} または None（見送り）。
        複数書かれていても最初の1つだけ執行する（1サイクル1行動）。
    """
    m = _ACTION_RE.search(text or "")
    if not m:
        return None
    return {
        "intent_ref": m.group(1).strip(),
        "menu": m.group(2).strip(),
        "body": (m.group(3) or "").strip(),
    }


# push セッションタイトルに含める本文冒頭の文字数
_PUSH_TITLE_HEAD_CHARS = 15


def push_session_title(char_name: str, body: str) -> str:
    """push で立てる新規セッションのタイトルを本文冒頭から生成する。

    「{char_name}より」固定だと連絡が並んだとき区別できないため、
    本文冒頭を鍵括弧で添える（例: はるより「おはよ、昨日の話なんだけど…」）。
    改行・連続空白は畳んで 1 行に収める。
    """
    head = " ".join((body or "").split())
    if len(head) > _PUSH_TITLE_HEAD_CHARS:
        return f"{char_name}より「{head[:_PUSH_TITLE_HEAD_CHARS]}…」"
    return f"{char_name}より「{head}」"


def execute_push(sqlite, char, preset, body: str) -> dict:
    """push を執行する — 新規セッションを立ててキャラ発メッセージを置く（同期・共通実装）。

    既存セッションへの追記は文脈カーブ事故のもとになるため不採用（docs/adr/2026-12-13_aliveness_legacy.md）。
    chat.message(actor=character) 封筒が dual-write で載り、社会圧も減衰する。
    行動権サイクル（run_action_cycle の push）と reach_out ツール（character_actions/messenger.py）が
    共有する唯一の push 実装。セッションタイトルもここで一元生成する
    （push_session_title — 経路によらず同じ形式にするため引数では受けない）。

    Args:
        sqlite: SQLiteStore。
        char: Character ORM。
        preset: 使用プリセット（model_id 組み立て用）。
        body: 送るメッセージ本文（本人の言葉のまま）。

    Returns:
        帰還問い合わせ用の結果 dict。
    """
    session_id = str(uuid.uuid4())
    sqlite.create_chat_session(
        session_id=session_id,
        model_id=f"{char.name}@{preset.name}",
        title=push_session_title(char.name, body),
    )
    message_id = str(uuid.uuid4())
    sqlite.create_chat_message(
        message_id=message_id,
        session_id=session_id,
        role="character",
        content=body,
        character_name=char.name,
    )
    # キャラクター回答到着完了（能動 push）→ ntfy プッシュ通知（ベストエフォート）。
    # 行動権 push / reach_out はうつつ発でも「現実にユーザへ届く」ため 1on1 扱い。
    from backend.lib.notify import notify_character_spoke
    notify_character_spoke(char.name, source="1on1", session_id=session_id, message_id=message_id)
    return {"summary": f"メッセージを送った: {body[:100]}", "session_id": session_id}


def _return_question_lines(intent) -> list[str]:
    """帰還の三択（満ちた／一区切り／まだ）の設問行。"""
    ref = intent_ref(intent)
    return [
        "これで満ちた？　それとも一区切りついただけ？　まだ？",
        f"- もう出てこないなら: `[INTENT_FULFILLED: {ref}]`",
        f"- まだ持っているけれど今は落ち着いたなら: `[INTENT_SETTLED: {ref}]`"
        "（手放すのではない。時間が経てばまた頭をもたげる）",
        "- まだ全然なら、タグは書かなくていい（そのまま心に残る）。",
    ]


def _build_work_prompt(menu: ActionMenu, intent, theme: str) -> str:
    """作業ターン（research・ponder）の設問。終えた返答で帰還まで済ませる。"""
    return "\n".join([
        f"{menu.work_opening}「{theme}」",
        f"（心にあったのは「{intent.description}」）",
        "",
        *menu.work_lines,
        "残しておきたいこと・まとまったことは、いつものようにスレッドや記憶に書き留めていい。",
        "やっているうちに、自分から動けば叶う新しい「〜したい」が生まれたら、こう書き留められる"
        f"（{MAX_NEW_INTENTS}件まで。なければないでいい）:",
        f"  {NEW_INTENT_FORMAT_LINE}",
        "",
        menu.work_closing,
        "そのうえで——",
        *_return_question_lines(intent),
    ])


async def _execute_scene(sqlite, char, settings, chat_service) -> dict:
    """scene（臨時うつつ）を執行する — スロット外で1シーン回す。

    「うつつ有効」が前提条件（無効なら実行不可の結果を返す）。
    日次コストガード（usual_days_scene_count）はうつつスケジューラと共有する。

    Args:
        sqlite: SQLiteStore。
        char: Character ORM。
        settings: グローバル設定。
        chat_service: ChatService（PC 応答の実行に必須）。

    Returns:
        帰還問い合わせ用の結果 dict。
    """
    from backend.services.scenario_chat.service import (
        ensure_usual_session,
        run_usual_days_scene,
    )

    scenario = next(
        (
            s for s in sqlite.list_usual_scenarios()
            if getattr(s, "owner_character_id", None) == char.id
            and (getattr(s, "usual_config", None) or {}).get("enabled")
        ),
        None,
    )
    if scenario is None:
        return {"summary": "出かけようとしたが、行き先（うつつ）が設定されていない", "failed": True}

    # 日次コストガード（うつつスケジューラと共有のカウンタ）
    today_str = datetime.now().date().isoformat()
    daily_cap = int(sqlite.get_setting("usual_days_daily_cap", "24") or 24)
    count_key = f"usual_days_scene_count_{today_str}"
    ran_today = int(sqlite.get_setting(count_key, "0") or 0)
    if ran_today >= daily_cap:
        return {"summary": "出かけようとしたが、今日はもう十分に動いた（日次上限）", "failed": True}

    session = ensure_usual_session(sqlite, scenario)
    if session is None:
        return {"summary": "出かけようとしたが、行き先が見つからなかった", "failed": True}
    result = await run_usual_days_scene(
        session_id=session.id,
        sqlite=sqlite,
        settings=settings,
        chat_service=chat_service,
        extra_first_gm_ooc="（予定外の外出。本人が「出かけたくなった」ので短いひとコマを）",
        slot="impromptu",
    )
    if result.get("skipped"):
        # 別のうつつシーンが進行中だった（plan §10 の排他）。カウンタは消費しない。
        return {"summary": "出かけようとしたが、すでに別のことの最中だった", "failed": True}
    sqlite.set_setting(count_key, str(ran_today + 1))
    if result.get("error"):
        return {"summary": "出かけたが、途中で流れが途切れた", "failed": True}
    return {"summary": f"ふらっと出かけてきた（{result.get('fired_turns', 0)}場面）"}


async def run_action_cycle(
    character_id: str,
    sqlite,
    settings: dict,
    *,
    chat_service=None,
    memory_manager=None,
    working_memory_manager=None,
    now: datetime | None = None,
) -> dict:
    """行動権の1サイクル（閾値評価→問い合わせ→実行→帰還）を回す。

    スケジューラ（main.py）から availability 確認済みで呼ばれる。
    コストガードはこの中で消費する（問い合わせ 6回/日・実行 3回/日）。

    Args:
        character_id: 対象キャラクター。
        sqlite: SQLiteStore。
        settings: グローバル設定辞書。
        chat_service: ChatService（scene 実行に必要。無ければ scene は失敗結果）。
        memory_manager: InscribedMemoryManager（問い合わせのツール実行に必要）。
        working_memory_manager: WM マネージャー（1on1 同等ブロック注入）。
        now: 基準時刻（テスト注入用）。

    Returns:
        {"status": "skipped"|"declined"|"executed"|"error", ...} の集計 dict。
    """
    def _record(outcome: str, reason: str | None = None, details: dict | None = None) -> None:
        # 決定ログ（予報パネルの「正常な沈黙」と「壊れた沈黙」の区別材料）。
        # 記録失敗で行動サイクル本体を巻き添えにしない。
        try:
            sqlite.record_scheduler_decision(
                "action", outcome, character_id=character_id,
                reason=reason, details=details, occurred_at=now,
            )
        except Exception:
            logger.exception("行動権: 決定ログの記録に失敗 char=%s", character_id)

    char = sqlite.get_character(character_id)
    if char is None:
        return {"status": "error", "error": f"キャラクターが見つかりません: {character_id}"}
    ghost_model = getattr(char, "ghost_model", None)
    if not ghost_model:
        _record("skipped", "ghost_model 未設定")
        return {"status": "skipped", "reason": "ghost_model 未設定"}
    preset = sqlite.get_model_preset(ghost_model)
    if preset is None:
        _record("error", f"プリセットが見つかりません: {ghost_model}")
        return {"status": "error", "error": f"プリセットが見つかりません: {ghost_model}"}
    menus = _enabled_menus(char)
    if not menus:
        _record("skipped", "行動メニューが全て OFF")
        return {"status": "skipped", "reason": "行動メニューが全て OFF"}
    if memory_manager is None:
        _record("skipped", "memory_manager なし（ツール問い合わせ不可）")
        return {"status": "skipped", "reason": "memory_manager なし（ツール問い合わせ不可）"}

    # 1. 閾値評価（無料）
    candidates = evaluate_action_urge(sqlite, character_id, now=now)
    if not candidates:
        # 不発理由に全景を残す — 「閾値未達 0.52/0.7」が予報パネルの安心材料になる
        snap = action_urge_snapshot(sqlite, character_id, now=now)
        if snap["intents"]:
            top = snap["intents"][0]["pressure"]
            reason = f"閾値未達 {top:.2f}/{snap['threshold']}"
        else:
            reason = "active 意図なし"
        _record("skipped", reason, details=snap)
        return {"status": "skipped", "reason": "閾値超えの意図なし"}

    # 2. 日次コストガード（問い合わせ）
    today_str = (now or datetime.now()).date().isoformat()
    inquiry_cap = int(settings.get("action_inquiry_daily_cap", _DEFAULT_INQUIRY_CAP))
    exec_cap = int(settings.get("action_exec_daily_cap", _DEFAULT_EXEC_CAP))
    inquiry_key = f"action_inquiry_count_{today_str}"
    exec_key = f"action_exec_count_{today_str}"
    inquiries = int(sqlite.get_setting(inquiry_key, "0") or 0)
    if inquiries >= inquiry_cap:
        _record("skipped", f"問い合わせ日次上限（{inquiries}/{inquiry_cap}）")
        return {"status": "skipped", "reason": "問い合わせ日次上限"}
    sqlite.set_setting(inquiry_key, str(inquiries + 1))

    async def _ask(messages: list[dict], batch_context: dict | None = None) -> str | None:
        # 本人問い合わせ（WM込み・ツール使用可）。問い合わせ・作業ターン・帰還で共有する
        return await ask_character_with_tools(
            batch_context=batch_context,
            character_id=character_id,
            preset_id=ghost_model,
            messages=messages,
            sqlite=sqlite,
            settings=settings,
            memory_manager=memory_manager,
            feature_label="action_cycle",
            working_memory_manager=working_memory_manager,
            return_response=True,
        )

    # 3. 本人問い合わせ
    user_label = (getattr(char, "user_label", "") or "").strip() or settings.get("user_name", "")
    question = _build_action_question(candidates, menus, user_label)
    response = await _ask([{"role": "user", "content": question}])
    if response is None:
        _record("error", "本人からの返答が取得できませんでした")
        return {"status": "error", "error": "本人からの返答が取得できませんでした"}

    # 選択の妥当性を確かめてから、見送り時の決着と実行上限を扱う（めぐり §5.3）
    choice = _parse_action_choice(response)
    marks = parse_marks(response, candidates)
    intent_id = resolve_intent_ref(choice["intent_ref"], candidates) if choice else None
    menu = next((m for m in menus if choice and m.tag == choice["menu"]), None)
    declined_reason = None
    if intent_id is None:
        declined_reason = "本人が見送り"
    elif menu is None:
        declined_reason = f"無効なメニュー: {choice['menu']}"
    elif menu.kind == "push" and not choice["body"]:
        declined_reason = "push 本文なし"
    if declined_reason:
        # 見送りも本人の選択（穴は開かない — 保守的になるだけ）。決着の宣言は全候補へ適用する
        resolutions = apply_resolutions(sqlite, marks)
        _record("declined", declined_reason, details={
            "candidates": [
                {"intent_id": str(i.id), "description": i.description}
                for i in candidates
            ],
            **resolutions,
        })
        return {"status": "declined", "reason": declined_reason, **resolutions}
    # 実行を選んだ意図は帰還で問うので、ここでは触らない
    resolutions = apply_resolutions(sqlite, marks, exclude_id=intent_id)

    # 4. 実行コストガード
    execs = int(sqlite.get_setting(exec_key, "0") or 0)
    if execs >= exec_cap:
        _record("skipped", f"実行日次上限（{execs}/{exec_cap}）")
        return {"status": "skipped", "reason": "実行日次上限"}
    sqlite.set_setting(exec_key, str(execs + 1))

    intent = sqlite.get_intent(intent_id)
    # 作業ターンは返答が帰還を兼ねる（帰還の問い合わせを別に立てない）
    work_response: str | None = None
    try:
        if menu.kind == "push":
            result = execute_push(sqlite, char, preset, choice["body"])
        elif menu.kind == "scene":
            result = await _execute_scene(sqlite, char, settings, chat_service)
        else:
            theme = choice["body"] or intent.description
            # play だけ shell に手数の予算を載せる（作業ターンごとの id で数え、終わったら片付ける）
            budget = (
                {"id": uuid.uuid4().hex, "limit": PLAY_SHELL_BUDGET} if menu.tag == "play" else None
            )
            try:
                work_response = await _ask([
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": response},
                    {"role": "user", "content": _build_work_prompt(menu, intent, theme)},
                ], batch_context={"shell_budget": budget} if budget else None)
            finally:
                if budget:
                    playground.close_budget(budget["id"])
            if work_response is None:
                result = {"summary": f"作業ターンが途中で途切れた（{theme}）", "failed": True}
            else:
                created = create_intents(
                    sqlite, character_id, parse_new_intents(work_response),
                    born_from=menu.tag, now=now,
                )
                result = {
                    "summary": menu.work_done.format(theme=theme),
                    "result_text": work_response[:_WORK_RESULT_MAX_CHARS],
                    "created_intents": created,
                }
    except Exception as e:
        logger.exception("行動実行に失敗 char=%s menu=%s", char.name, menu.tag)
        _record("error", f"行動実行に失敗: {e}")
        return {"status": "error", "error": str(e)}

    if result.get("failed"):
        # 実行が成り立たなかった — 実行に数えない（封筒も帰還もなし・クールダウンも掛からない）
        _record("skipped", f"実行できず: {result['summary']}", details={
            "menu": menu.tag, "intent_id": str(intent.id), "others": resolutions,
        })
        return {"status": "failed", "menu": menu.tag, "intent_id": intent.id, "result": result}

    # 5. action.performed 封筒（意図の消費・結果の帰還を正本に載せる）
    if menu.counterpart == "user":
        counterpart = "user"
    elif menu.counterpart == "intent" and intent.target and intent.target != "self":
        counterpart = intent.target
    else:
        counterpart = None
    sqlite.record_timeline_event(
        character_id=character_id,
        event_type="action.performed",
        actor="character",
        counterpart=counterpart,
        origin="real",
        intent_id=intent.id,
        payload={"menu": menu.tag, **result},
    )

    # 6. 帰還: 「満ちた／一区切り／まだ」を本人が宣言（fulfilled / settled / active 継続）
    if menu.kind == "work":
        return_response = work_response
    else:
        return_response = await _ask([
            {"role": "user", "content": question},
            {"role": "assistant", "content": response},
            {"role": "user", "content": "\n".join([
                f"さっきの「{intent.description}」、{result['summary']}。",
                "",
                *_return_question_lines(intent),
            ])},
        ])
    returned = apply_resolutions(sqlite, parse_marks(return_response or "", [intent]))
    fulfilled = intent.id in returned["fulfilled"]
    settled = intent.id in returned["settled"]

    logger.info(
        "行動サイクル完了 char=%s menu=%s intent=%s fulfilled=%s settled=%s",
        char.name, menu.tag, intent.id, fulfilled, settled,
    )
    _record("fired", f"{menu.tag} 実行", details={
        "menu": menu.tag,
        "intent_id": str(intent.id),
        "summary": result.get("summary"),
        "fulfilled": fulfilled,
        "settled": settled,
        "others": resolutions,
    })
    return {
        "status": "executed",
        "menu": menu.tag,
        "intent_id": intent.id,
        "fulfilled": fulfilled,
        "settled": settled,
        "result": result,
    }
