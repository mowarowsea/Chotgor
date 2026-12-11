"""リアクションの単独配達 — ユーザが付けたリアクションを、待ち時間の後にキャラ本人へ届ける。

docs/spec/message_reactions.md。毎分スケジューラ（main.py の _reaction_delivery_tick）から呼ばれる。

- 最後のリアクションから REACTION_SETTLE_SECONDS は届けない。この間にユーザが送信すれば、
  送信のターン（api/chat.py）に併合されてここには来ない。
- 届けるかどうかの世界の物理（寝ている・仕事中）は預かりメッセージと同じ判定を使う。
  OnTime なら待ち時間の後すぐ、生活カレンダーの active / busy ならチェック点の判定、
  offline なら届けない。
- 未配達のメッセージもあるセッションは能動配達（delivery.py）に任せる。
  そちらの配達がリアクションも併合して届ける（二重に問い合わせない）。
- 返信は _deliver_session が生成開始時刻で保存する（行き違いの並び順）。
- 日次コストガードは掛けない（ユーザ起点）。
"""

import logging
from datetime import datetime, timedelta

from backend.services.chat.reactions import REACTION_SETTLE_SECONDS
from backend.services.gate.availability import check_availability, is_usual_scene_running
from backend.services.gate.delivery import _deliver_session, resolve_delivery_due

logger = logging.getLogger(__name__)


async def run_pending_reaction_deliveries(state, now: datetime | None = None) -> None:
    """未配達のユーザのリアクションを持つセッションを走査し、届けられるものを届ける。"""
    now = now or datetime.now()
    rows = state.sqlite.list_sessions_with_undelivered_reactions()
    for session, oldest_at, latest_at in rows:
        try:
            await _maybe_deliver_reactions(state, session, now, oldest_at, latest_at)
        except Exception:
            logger.exception("リアクションの配達に失敗 session=%s", session.id)
            state.sqlite.record_scheduler_decision(
                "reaction_delivery", "error",
                reason="配達処理で例外", details={"session_id": session.id},
            )


async def _maybe_deliver_reactions(
    state, session, now: datetime, oldest_at: datetime, latest_at: datetime
) -> None:
    sqlite = state.sqlite
    if latest_at is not None and now < latest_at + timedelta(seconds=REACTION_SETTLE_SECONDS):
        return  # 付けたばかり — 返事を書いている途中かもしれない
    if sqlite.list_undelivered_messages(session.id):
        return  # 預かりメッセージの配達がリアクションも一緒に届ける

    model_id = getattr(session, "model_id", "") or ""
    char_name = model_id.rsplit("@", 1)[0] if "@" in model_id else model_id
    char = sqlite.get_character_by_name(char_name)
    if char is None:
        return
    if getattr(char, "relationship_status", "active") == "estranged":
        return
    exited = getattr(session, "exited_chars", None) or []
    if any(e.get("char_name") == char_name for e in exited):
        return

    availability = check_availability(
        char, now,
        usual_scene_running=is_usual_scene_running(sqlite, char.id, now),
        sqlite=sqlite,
    )
    if availability.state != "OnTime":
        if not int(getattr(char, "living_schedule_enabled", 0) or 0):
            if not availability.available:
                return
        elif not resolve_delivery_due(
            session.id, oldest_at or now,
            availability.reply_rate, availability.check_interval, now,
        ):
            return

    await _deliver_session(
        state, session, char,
        require_pending=False,
        feature="reaction_delivery",
        stamp_at_start=True,
    )
    sqlite.record_scheduler_decision(
        "reaction_delivery", "fired", character_id=char.id,
        reason="リアクションを届けた", details={"session_id": session.id},
    )
