"""預かり（escrow）メッセージの能動配達 — 配達スケジューラ実装。

docs/spec/aliveness.md §5.1 のフォローアップ（v1 簡略化の解消）。
v1 では預かり分の配達は「次のユーザリクエスト時」のみだったが、本モジュールにより
キャラクター本人が預かり分を読み、**自分から返信を書く**。
仕事中に送っても返らないが、昼休みにユーザが何もしなくても返信が届く。

2系統の配達判定を持つ（生活カレンダーのキャラ単位トグルで切り替わる）:

**従来経路**（living_schedule_enabled = 0）:
    - availability が戻った時点で配達候補になる（unavailable 中は配達しない）。
    - 復帰の瞬間ちょうどに返信するのは機械的なので、決定論ジッター
      （0〜_JITTER_MAX_MINUTES 分・乱数は世界に置く — 行動権と同じ思想）を挟む。
      ready マーカー（settings: ``escrow_ready_{session_id}``）が
      「availability 復帰を最初に観測した時刻」を覚え、ジッター経過で配達する。
      配達前に availability が再び失われたらマーカーを破棄し、次の復帰で仕切り直す。

**生活カレンダー経路**（living_schedule_enabled = 1）— schedule.md §5:
    - ready マーカー＋ジッターを **チェック間隔格子＋決定論 reply_rate 判定**に置換する。
      「available になるまで配達しない」ではなく、**busy 中もチェック点で配達しうる**。
    - チェック間隔 = 溜まった発言を見に来る周期。メッセージ到着後の最初のチェック点
      （0時起点の格子）から、各チェック点ごとに決定論乱数（seed = session＋チェック点時刻）
      で reply_rate 判定し、成功した点が来ていれば配達する。
    - 判定は純関数（resolve_delivery_due）— 同じ入力なら常に同じ結果。失敗した点は
      何度評価しても失敗のままなので、マーカー等の状態を持たない。
    - offline（チェック間隔 ∞）は配達しない — 次の非 offline チェック点まで預かり。
      「見るか・返せる余裕があるか」は世界物理なので世界乱数、返す中身だけが本人の意志。

共通:
    - 判定は毎分（main.py の _escrow_delivery_scheduler）。LLM 呼び出しは配達時のみ。
    - 配達マーク（mark_messages_delivered）は LLM 呼び出しの**前**（1on1 経路と同順）。
      LLM が失敗しても再送ループにはならない（メッセージ自体は履歴に残っており、
      次のユーザターンで通常履歴としてキャラに渡る — 時間差注釈だけが失われる）。
    - 応答生成は 1on1 SSE 経路と同じ SceneLoop（OneOnOneRouter/Executor）を
      ヘッドレスで await 回収する（うつつの無人進行と同じパターン）。
    - **日次コストガードは掛からない**。配達はユーザ発話への返信＝ユーザ起点であり、
      cap（Spontaneous Initiative）の目的「ユーザが意図しないリクエストの暴走を防ぐ」の
      対象外だから（aliveness.md §5.1・2026-07-21 裁定）。
      cap を掛けていた頃は、キャラ発の接触で始まった会話をユーザが続けると1往復ごとに
      1消費し、上限到達日はそれ以降の配達が全部止まる（返事が来なくなる）不具合があった。
"""

import asyncio
import logging
import random
import uuid
from datetime import datetime, timedelta

from backend.lib.debug_logger import logger as debug_logger
from backend.lib.log_context import (
    current_log_feature,
    current_log_session_id,
    current_log_target,
    new_message_id,
)
from backend.services.chat.indexer import get_participant_char_ids, index_message_sync
from backend.services.chat.request_builder import wrap_turn_context
from backend.services.chat_flow.scene_loop import LoopState, SceneLoop
from backend.services.chat_flow.strategies import OneOnOneExecutor, OneOnOneRouter
from backend.services.gate.availability import (
    check_availability,
    format_escrow_annotation,
    is_usual_scene_running,
)

logger = logging.getLogger(__name__)

# 復帰観測から配達までの決定論ジッターの最大幅（分）— 従来経路のみ
_JITTER_MAX_MINUTES = 10
# チェック間隔格子の評価点数の上限（生活カレンダー経路）。
# 古い預かりに対して毎分すべてのチェック点を再評価すると計算が伸びるため、
# 直近 _MAX_CHECKPOINTS 点に絞る（reply_rate > 0 なら十分な点数で実質必ず成功する）。
_MAX_CHECKPOINTS = 500


def resolve_delivery_due(
    session_id: str,
    oldest_pending_at: datetime,
    reply_rate: float,
    check_interval: int | None,
    now: datetime,
) -> bool:
    """チェック間隔格子＋決定論 reply_rate 判定で「今配達すべきか」を返す純関数。

    schedule.md §5 の一般化配達。0時起点・check_interval 分刻みの格子のうち、
    最古の預かりメッセージ到着以降のチェック点を順に評価する。各点で
    決定論乱数（seed = session＋チェック点時刻）を振り、reply_rate を下回る点が
    now までに1つでもあれば配達する（「見た上で返信する気になった瞬間」が既に来ている）。

    同じ入力なら常に同じ結果を返すため、失敗したチェック点を記録するマーカーは不要
    （毎分再評価しても同じ点は同じ結果になる）。

    Args:
        session_id: 対象セッション ID（決定論乱数のシードの一部）。
        oldest_pending_at: 最古の未配達メッセージの到着時刻。これより前のチェック点は
            評価しない（届く前に「見て返信」は起きない）。
        reply_rate: 返信率 0.0–1.0（チェック点で実際に返信を生成する確率）。
        check_interval: チェック間隔 [分]。None は ∞（offline — 配達しない）、
            0 は即時（OnTime — 到着済みなら常に配達）。
        now: 基準時刻。

    Returns:
        配達すべきなら True。
    """
    if check_interval is None:
        return False  # offline: 次の非 offline チェック点まで預かり
    if check_interval <= 0:
        return True  # OnTime: 完全リアルタイム（溜まっていれば即配達）
    step = timedelta(minutes=check_interval)
    # メッセージ到着後の最初のチェック点（0時起点の格子に天井合わせ）
    midnight = oldest_pending_at.replace(hour=0, minute=0, second=0, microsecond=0)
    elapsed = oldest_pending_at - midnight
    slots = -(-int(elapsed.total_seconds()) // int(step.total_seconds()))  # ceil
    checkpoint = midnight + step * slots
    # 直近 _MAX_CHECKPOINTS 点だけ評価する（毎分の再評価コストの上限）
    floor_start = now - step * _MAX_CHECKPOINTS
    if checkpoint < floor_start:
        behind = floor_start - checkpoint
        jumps = -(-int(behind.total_seconds()) // int(step.total_seconds()))  # ceil
        checkpoint += step * jumps
    while checkpoint <= now:
        rng = random.Random(f"escrow-check:{session_id}:{checkpoint.isoformat()}")
        if rng.random() < reply_rate:
            return True
        checkpoint += step
    return False


def _delivery_jitter_seconds(session_id: str, ready_at: datetime) -> int:
    """配達ジッターを決定論導出する（乱数は世界に置く）。

    同じセッション・同じ復帰観測時刻なら常に同じ待ち時間。「いつ返すか」だけを
    揺らし、「返すかどうか」には関与しない（返すのは確定 — 預かりは必ず届く）。

    Args:
        session_id: 対象セッション ID（シードの一部）。
        ready_at: availability 復帰を最初に観測した時刻。

    Returns:
        0〜_JITTER_MAX_MINUTES 分の秒数。
    """
    rng = random.Random(f"escrow-delivery:{session_id}:{ready_at.isoformat()}")
    return rng.randint(0, _JITTER_MAX_MINUTES * 60)


async def run_pending_escrow_deliveries(state, now: datetime | None = None) -> None:
    """未配達メッセージを持つ全セッションを走査し、配達可能なものを能動配達する。

    スケジューラ（main.py の _escrow_delivery_scheduler）から毎分呼ばれる。
    1セッションの失敗が他セッションの配達を止めないよう、個別に握って記録する。

    Args:
        state: FastAPI の app.state（sqlite / chat_service / vector_store /
            uploads_dir を持つ）。
        now: 基準時刻（テスト注入用。省略時は現在時刻）。
    """
    now = now or datetime.now()
    rows = state.sqlite.list_sessions_with_undelivered()
    for session, _count, oldest_at in rows:
        try:
            await _maybe_deliver_session(state, session, now, oldest_at)
        except Exception:
            logger.exception("能動配達に失敗 session=%s", session.id)
            state.sqlite.record_scheduler_decision(
                "escrow_delivery", "error",
                reason="配達処理で例外", details={"session_id": session.id},
            )


async def _maybe_deliver_session(
    state, session, now: datetime, oldest_pending_at: datetime | None = None
) -> None:
    """1セッション分の配達判定 — 経路別ゲートを通す（日次 cap は掛けない）。

    従来経路は availability 復帰＋ジッター、生活カレンダー経路はチェック間隔格子＋
    決定論 reply_rate 判定（resolve_delivery_due）。
    通過したら _deliver_session で実際に配達する（LLM 呼び出しはここが唯一の入口）。

    Args:
        state: FastAPI の app.state。
        session: 未配達メッセージを持つ ChatSession ORM。
        now: 基準時刻。
        oldest_pending_at: 最古の未配達メッセージの到着時刻（生活カレンダー経路の
            チェック点起点）。None なら now 扱い（安全側 — 次のチェック点から数える）。
    """
    sqlite = state.sqlite
    model_id = getattr(session, "model_id", "") or ""
    char_name = model_id.rsplit("@", 1)[0] if "@" in model_id else model_id
    char = sqlite.get_character_by_name(char_name)
    if char is None:
        return  # キャラ未解決（削除済み等）— 配達先がいない
    if getattr(char, "relationship_status", "active") == "estranged":
        return  # 別れたキャラは恒久的に応答しない（1on1 経路と同じ扱い）
    exited = getattr(session, "exited_chars", None) or []
    if any(e.get("char_name") == char_name for e in exited):
        return  # このセッションからは退席済み — 戻って返信はしない

    availability = check_availability(
        char, now,
        usual_scene_running=is_usual_scene_running(sqlite, char.id, now),
        sqlite=sqlite,
    )

    if int(getattr(char, "living_schedule_enabled", 0) or 0):
        # --- 生活カレンダー経路（schedule.md §5）---
        # チェック間隔格子＋決定論 reply_rate 判定。busy 中もチェック点で配達しうる。
        # 状態を持たない純関数判定なので ready マーカーは使わない。
        if not resolve_delivery_due(
            session.id,
            oldest_pending_at or now,
            availability.reply_rate,
            availability.check_interval,
            now,
        ):
            return
    else:
        # --- 従来経路: availability 復帰＋ready マーカー＋決定論ジッター ---
        ready_key = f"escrow_ready_{session.id}"
        if not availability.available:
            # 配達前に窓が閉じた（再び unavailable）— 復帰観測を破棄して仕切り直す
            if sqlite.get_setting(ready_key, ""):
                sqlite.set_setting(ready_key, "")
            return

        # 復帰観測時刻（ready マーカー）: 初観測なら今を記録し、ジッター待ちに入る
        raw = sqlite.get_setting(ready_key, "")
        ready_at = None
        if raw and isinstance(raw, str):
            try:
                ready_at = datetime.fromisoformat(raw)
            except ValueError:
                ready_at = None
        if ready_at is None:
            ready_at = now
            sqlite.set_setting(ready_key, now.isoformat())
        due = ready_at + timedelta(seconds=_delivery_jitter_seconds(session.id, ready_at))
        if now < due:
            return  # ジッター待ち（復帰直後の機械的な即レスを避ける）

    # 配達確定 — 従来経路なら ready マーカーを消費してから配達する。
    # 日次 cap は掛けない（ユーザ発話への返信なので Spontaneous Initiative ではない）。
    if not int(getattr(char, "living_schedule_enabled", 0) or 0):
        sqlite.set_setting(f"escrow_ready_{session.id}", "")
    await _deliver_session(state, session, char)
    sqlite.record_scheduler_decision(
        "escrow_delivery", "fired", character_id=char.id,
        reason="能動配達を実行", details={"session_id": session.id},
    )


async def _deliver_session(
    state, session, char,
    *,
    extra_annotation: str | None = None,
    require_pending: bool = True,
    feature: str = "escrow_delivery",
    stamp_at_start: bool = False,
) -> None:
    """預かり分をキャラ本人へ配達し、返信を生成・保存する。

    1on1 SSE 経路（api/chat.py stream_message）の配達部と同じ手順:
    LLM に渡すコピーにだけ時間差注釈を付け（DB の本文は変更しない）、
    delivered_at と chat.message 封筒を確定させてから応答を生成する。
    生成した返信は通常のキャラクターメッセージとしてセッションに保存され、
    ユーザが次にセッションを開いたときに見える。

    発話予約（speak_later）の発火もこの関数を共用する（speech_reservation.py）:
    extra_annotation に合成注釈を渡すと、預かり分があればその末尾に添えて
    1ターンに併合し、無ければ（require_pending=False のとき）合成注釈だけを
    最終ユーザターン相当として LLM に渡す。合成注釈は DB に保存しない —
    時間差注釈と同じ「LLM 渡しのコピーのみ」思想で、画面にはキャラの発話だけが増える。

    Args:
        state: FastAPI の app.state。
        session: 配達対象の ChatSession ORM。
        char: 配達先の Character ORM。
        extra_annotation: 最終ユーザターン相当へ末尾追記する合成注釈
            （発話予約の発火時のみ渡される）。
        require_pending: True（既定）なら未配達メッセージが無いとき何もしない
            （escrow 経路のレース安全）。False は発話予約の単独発火用。
        feature: 計器 Tier 2（record_response_smells）へ渡す機構名。
        stamp_at_start: True なら返信の created_at を生成開始時刻にする（リアクション配達用）。
            生成中にユーザが送信して行き違っても、返信は「本人が見た時点」の位置に並び、
            以後の本人には新しい発言への返事に見えない（docs/spec/message_reactions.md）。

    未配達のユーザのリアクションがあれば、どの経路でも同じターンに併合して届ける。
    本文が空でも、本人がリアクション（react）を返していれば通知する。
    """
    # API 層と同等のログ文脈を張る（ログ UI でセッション・キャラに紐づくように）
    log_msg_id = new_message_id()
    current_log_session_id.set(session.id)
    current_log_target.set(char.name)

    sqlite = state.sqlite
    messages = sqlite.list_chat_messages(session.id)
    pending = [
        m for m in messages
        if getattr(m, "delivered_at", None) is None
        and not getattr(m, "is_system_message", None)
    ]
    pending_reactions = sqlite.list_undelivered_user_reactions(session.id)
    if not pending and (require_pending or not (extra_annotation or pending_reactions)):
        return  # 走査後にユーザターンが先に配達したケース（レース）— 何もしない

    started_at = datetime.now()
    if pending_reactions:
        from backend.services.chat.reactions import (
            build_reaction_delivery_annotation,
            resolve_user_label,
        )
        reaction_text = build_reaction_delivery_annotation(
            pending_reactions, {m.id: m for m in messages},
            resolve_user_label(char, sqlite),
            standalone=True,
        )
        # 配達マークは LLM 呼び出しの前（預かりメッセージと同じく再送ループを作らない）
        sqlite.mark_reactions_delivered([r.id for r in pending_reactions], started_at)
        if reaction_text:
            extra_annotation = (
                f"{extra_annotation}\n\n{reaction_text}" if extra_annotation else reaction_text
            )
        if not pending and not extra_annotation:
            return  # 対象の発言が消えていて伝えるものが無い

    if extra_annotation:
        # 合成注釈は Chotgor 由来の文脈であってユーザの発言ではない。<turn_context> で
        # 包み、claude_cli の会話整形がユーザ発言として <user_label> で包まないようにする。
        extra_annotation = wrap_turn_context(extra_annotation)

    # api 層のヘルパーは lazy import（api → services の逆流 import を起動時に作らない）
    from backend.api.chat import build_1on1_chat_request
    from backend.api.utils import (
        build_message_content,
        format_memories_for_sse,
    )
    from backend.services.memory.format import format_recalled_threads

    if pending:
        # 最後の預かりメッセージを「今回のユーザ発話」、それ以外を履歴として組む
        # （SSE 経路の history / user_content の分割と同じ形）
        last = pending[-1]
        history = [m for m in messages if m.id != last.id]
        for m in pending[:-1]:
            m.content = format_escrow_annotation(m)

        last_text = format_escrow_annotation(last)
        if extra_annotation:
            # 発話予約との合流: 未配達分の配達と合成注釈を1ターンに併合する
            last_text = f"{last_text}\n\n{extra_annotation}"
        user_content = build_message_content(
            last_text, last.attachments or [],
            sqlite, state.uploads_dir,
        )
        # pending[:-1] は上で注釈付き本文へ置換済み（再度 format すると二重注釈になる）
        log_user_message = "\n\n".join([*(m.content for m in pending[:-1]), last_text])

        # 配達マークは LLM 呼び出しの前（SSE 経路と同順・再送ループ防止）
        sqlite.mark_messages_delivered([m.id for m in pending])
        logger.info(
            "能動配達: %d 件を配達して返信を生成 char=%s session=%s",
            len(pending), char.name, session.id,
        )
    else:
        # 発話予約の単独発火: 配達すべきユーザメッセージは無い。全履歴を渡し、
        # 合成注釈だけを最終ユーザターン相当として渡す（DB には保存しない）。
        history = list(messages)
        user_content = build_message_content(
            extra_annotation, [], sqlite, state.uploads_dir,
        )
        log_user_message = extra_annotation
        logger.info(
            "発話予約: 合成注釈のみで発話を生成 char=%s session=%s",
            char.name, session.id,
        )

    # Chotgor 起点のリクエストもメイン行として残す（発話・応答・preset が logs 画面に載る）。
    # user_message にはキャラへ実際に渡した文面（時間差注釈・合成注釈込み）を記録する。
    # 以降 preparation が feature を "chat" に切り替えるが、行の source_type は INSERT 時の値のまま。
    current_log_feature.set(feature)
    debug_logger.log_front_input({
        "content": log_user_message,
        "session_id": session.id,
        "model_id": session.model_id,
        "delivered_message_ids": [m.id for m in pending],
    })

    chat_request = await build_1on1_chat_request(state, session, history, user_content)

    # 1on1 SSE 経路と同じ SceneLoop 最小構成をヘッドレスで回収する
    scene_loop = SceneLoop(
        router=OneOnOneRouter(),
        executor=OneOnOneExecutor(state.chat_service),
        max_iterations=1,
    )
    loop_state = LoopState(context={"pending_request": chat_request})
    full_text = ""
    accumulated_reasoning = ""
    anticipation_text = ""
    async for event in scene_loop.run(initial_state=loop_state):
        if not (isinstance(event, tuple) and len(event) == 2):
            continue
        chunk_type, content = event
        if chunk_type == "inscribed_memories":
            accumulated_reasoning += format_memories_for_sse(content) or ""
        elif chunk_type == "recall_error":
            accumulated_reasoning += (content or "") + "\n"
        elif chunk_type == "working_memory_threads":
            accumulated_reasoning += format_recalled_threads(content) or ""
        elif chunk_type == "thinking":
            accumulated_reasoning += content or ""
        elif chunk_type == "text":
            full_text += content or ""
        elif chunk_type == "anticipation":
            anticipation_text = content or ""

    if accumulated_reasoning:
        debug_logger.log_reasoning(accumulated_reasoning)
    from backend.services.chat.reactions import is_no_reply

    no_reply = is_no_reply(full_text)
    if no_reply or not full_text.strip():
        # 空応答・「言葉を返さない」（NO_REPLY_MARKER だけの本文）は保存しない（配達マークは済んでいるため、次のユーザターンで
        # 通常履歴としてキャラに渡る — 時間差注釈だけが失われる）。
        # リアクションだけを返した場合は、それも本人からの返事なので通知する。
        if sqlite.has_character_reaction_since(session.id, started_at):
            from backend.lib.notify import notify_character_spoke
            notify_character_spoke(char.name, source="1on1", session_id=session.id)
            logger.info(
                "能動配達: リアクションだけを返した char=%s session=%s",
                char.name, session.id,
            )
            return
        if no_reply:
            logger.info(
                "能動配達: 言葉を返さないことを選んだ char=%s session=%s",
                char.name, session.id,
            )
            return
        logger.warning(
            "能動配達: 応答が空のため返信を保存しない char=%s session=%s",
            char.name, session.id,
        )
        return

    used_char_name, used_preset_name = (
        session.model_id.rsplit("@", 1)
        if "@" in (session.model_id or "")
        else (session.model_id, None)
    )
    char_msg = sqlite.create_chat_message(
        message_id=str(uuid.uuid4()),
        session_id=session.id,
        role="character",
        content=full_text,
        reasoning=accumulated_reasoning or None,
        character_name=used_char_name,
        preset_name=used_preset_name,
        log_message_id=log_msg_id,
        anticipation=anticipation_text or None,
        face_to_face=int(getattr(char, "face_to_face_mode", 0) or 0),
        created_at=started_at if stamp_at_start else None,
    )

    # チャット履歴インデックス（SSE 経路と同じ。失敗しても本流は止めない）
    char_ids = get_participant_char_ids(session, sqlite)
    user_name = sqlite.get_setting("user_name", "ユーザ")
    await asyncio.to_thread(
        index_message_sync, char_msg, char_ids, state.vector_store, user_name,
    )

    # 計器 Tier 2: 応答の外形スキャン（誤検知許容の smell 記録）
    from backend.services.instruments.tier2 import record_response_smells
    record_response_smells(
        sqlite, full_text, character_name=used_char_name, feature=feature,
    )

    # キャラクター回答到着完了（遅延返信の配達）→ ntfy プッシュ通知（ベストエフォート）。
    # 預かり配達もユーザ宛メッセージなので 1on1 扱い（うつつのシーン内発話とは区別する）。
    from backend.lib.notify import notify_character_spoke
    notify_character_spoke(
        used_char_name, source="1on1", session_id=session.id, message_id=char_msg.id,
    )

    logger.info(
        "能動配達: 返信を保存 char=%s session=%s chars=%d",
        char.name, session.id, len(full_text),
    )
