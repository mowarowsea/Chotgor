"""コンテキスト別ツール出し分け — どの文脈でどの追加ツールをキャラへ渡すかの単一判定点。

基本ツール（executor.ANTHROPIC_TOOLS / api/mcp_tools の基本リスト）は全文脈共通だが、
以下のツールは文脈によって露出が変わる（2026-07-11 要件: プッシュ送信・対面ON・スケジュール更新）:

    - reach_out         : うつつ（origin=="usual"）専用。相手へ現実のメッセージを送る。
                          日次上限（Spontaneous Initiative 共有）到達日は露出自体を消す。
    - visit_user        : 1on1（origin=="real" かつ session_id あり）専用。対面モードON。
                          すでに対面中なら露出しない。
    - peek_at_schedule  : 1on1 専用かつ生活カレンダー有効のみ。対面中も出す（予定の pull 窓）。
    - override_schedule : 1on1 専用かつ生活カレンダー有効（living_schedule_enabled=1）のみ。
                          対面中は出さない（OnTime 強制で意味を持たず、予定を push しない方針）。
    - speak_later       : 1on1 専用かつ発話予約有効（speak_later_enabled=1）のみ。
                          時限発話の仕掛け（cap は発火側で見るため露出は絞らない）。
                          対面中は出さない（同じ空間にいれば「あとで」にする理由がない）。
    - wake_up           : 1on1 専用かつ対面中に眠っている間のみ（就寝中に対面が始まったとき）。
                          目を覚ます（docs/spec/schedule.md「寝ているところを対面で起こす」）。
    - react             : 1on1 専用。相手の最新の発言に絵文字のリアクションを付ける。
                          対面中は出さない（同じ空間にいてバッジを付けるのは不自然。
                          docs/spec/message_reactions.md）。

    対面中の出し分けは docs/spec/schedule.md「二つの時計」。

出し分けの消費者は3系統あり、すべてこのモジュールを参照する（判定の重複を作らない）:
    1. in-process tool-use プロバイダー（anthropic/openai/google）
       — chat_flow/flow.py が resolve_context_tools() の結果を provider.extra_tools へ渡す。
    2. Claude CLI の MCP 経路
       — mcp_server.py が tools/list 時にクエリで文脈を伝え、api/mcp_tools.py が
         resolve_context_tools() で追加分を合成する。
    3. システムプロンプトの操作ガイド
       — flow.py が resolve_context_tool_hints() の結果を request_builder へ渡す。

実行側のガード（うつつ以外から reach_out を叩かれた等）は各ツール実装
（messenger.py / rescheduler.py）が持つ。ここは「見せるかどうか」だけを決める。
"""

from datetime import datetime

from backend.character_actions.tool_specs import CONTEXT_TOOL_SPECS
from backend.lib.initiative_budget import initiative_cap_reached

# コンテキストツール名の全集合（テスト・許可設定の照合用）
CONTEXT_TOOL_NAMES: frozenset[str] = frozenset(CONTEXT_TOOL_SPECS)


def resolve_context_tool_names(
    sqlite,
    character_id: str,
    *,
    origin: str = "real",
    session_id: str | None = None,
    now: datetime | None = None,
) -> list[str]:
    """この文脈でキャラへ露出する追加ツール名のリストを返す（判定の本体）。

    Args:
        sqlite: SQLiteStore（None なら追加ツールなし — 判定材料を読めないため安全側）。
        character_id: 対象キャラクター ID。
        origin: 呼び出し文脈の origin（"real" / "usual" / "interlude"）。
        session_id: 1on1 チャットセッション ID（バッチ・シナリオ経路は None/空）。
        now: 基準時刻（テスト注入用）。

    Returns:
        露出するツール名のリスト（露出順）。該当なしなら空リスト。
    """
    if sqlite is None or not character_id:
        return []
    char = sqlite.get_character(character_id)
    if char is None:
        return []

    names: list[str] = []
    if origin == "usual":
        # うつつ専用: 現実へのメッセージ送信。上限到達日は「見せない」で使用も止まる
        if not initiative_cap_reached(sqlite, now):
            names.append("reach_out")
    elif origin == "real" and session_id:
        face_to_face = bool(int(getattr(char, "face_to_face_mode", 0) or 0))
        living_schedule = bool(int(getattr(char, "living_schedule_enabled", 0) or 0))
        # 1on1 専用: 対面切替（すでに対面中なら不要）
        if not face_to_face:
            names.append("visit_user")
        # 1on1 専用: 予定のチラ見（生活カレンダー有効キャラのみ。対面中も出す）
        if living_schedule:
            names.append("peek_at_schedule")
        # 1on1 専用: 予定の一時上書き（生活カレンダー有効キャラのみ・対面中は除く）
        if living_schedule and not face_to_face:
            names.append("override_schedule")
        # 1on1 専用: 時限発話の仕掛け（発話予約有効キャラのみ。既定 OFF のオプトイン・対面中は除く）
        if int(getattr(char, "speak_later_enabled", 0) or 0) and not face_to_face:
            names.append("speak_later")
        # 1on1 専用: 対面中に眠っている間だけ、目を覚ますツール（schedule.md「寝ているところを対面で起こす」）
        if face_to_face and living_schedule:
            from backend.services.gate.face_to_face_sleep import asleep_in_face_to_face
            if asleep_in_face_to_face(char, sqlite, now) is not None:
                names.append("wake_up")
        # 1on1 専用: 相手の発言へのリアクション（対面中は除く）
        if not face_to_face:
            names.append("react")
    return names


def resolve_context_tools(
    sqlite,
    character_id: str,
    *,
    origin: str = "real",
    session_id: str | None = None,
    now: datetime | None = None,
) -> list[dict]:
    """この文脈で追加するツール定義（Anthropic 形式）のリストを返す。

    OpenAI 形式が必要な消費者（openai/google プロバイダー）は
    executor.to_openai_tools() で変換する。
    """
    return [
        CONTEXT_TOOL_SPECS[name].as_anthropic()
        for name in resolve_context_tool_names(
            sqlite, character_id, origin=origin, session_id=session_id, now=now,
        )
    ]


def resolve_context_tool_hints(
    sqlite,
    character_id: str,
    *,
    origin: str = "real",
    session_id: str | None = None,
    now: datetime | None = None,
) -> list[str]:
    """この文脈でシステムプロンプトへ注入する操作ガイド（ヒント）のリストを返す。"""
    return [
        CONTEXT_TOOL_SPECS[name].hint
        for name in resolve_context_tool_names(
            sqlite, character_id, origin=origin, session_id=session_id, now=now,
        )
    ]
