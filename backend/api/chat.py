"""チャットセッション管理API。

フロントエンドからの直接アクセスに対応する。
セッション管理 + LLM呼び出しを担当する。

添付管理: chat_attachments.py
"""

import asyncio
import json
import threading
import uuid

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from backend.services.chat.indexer import get_participant_char_ids, index_message_sync
from backend.services.chat.models import Message
from backend.lib.attachments import attachment_kind
from backend.lib.debug_logger import logger
from backend.lib.sse_runner import stream_sse
from backend.lib.log_context import (
    new_message_id,
    current_log_session_id,
    current_log_target,
)
from backend.api.resource_resolver import parse_model_id, require_character, require_preset, resolve_preset
from backend.api.utils import build_1on1_history, build_message_content, format_memories_for_sse, message_to_dict, session_to_dict
from backend.services.chat.request_factory import build_character_request, latest_anticipation
from backend.services.chat.content import apply_context_window
from backend.services.chat_flow.scene_loop import LoopState, SceneLoop
from backend.services.chat_flow.strategies import OneOnOneExecutor, OneOnOneRouter
from backend.services.memory.format import format_recalled_threads

router = APIRouter(prefix="/api/chat", tags=["chat"])

# 枝切替のベクトル同期（削除→再登録）と、削除経路の chat_turns 掃除を直列化する。
# バックグラウンドで走るため、連続で切り替えると「後の切替の削除」が「前の切替の
# 再登録」より先に走り、退避済みの応答がベクトルに残ることがある。
_variant_vector_lock = threading.Lock()


def _schedule_chat_turn_drop(state, message_ids: list[str] | None) -> None:
    """chat_messages から外した行を LanceDB chat_turns からもバックグラウンドで消す。

    画面から消えた発話が power_recall の会話履歴想起にだけ残るのを防ぐ。
    枝切替のベクトル同期と順序が入れ替わらないよう _variant_vector_lock で直列化する。
    """
    if not message_ids:
        return

    def _drop() -> None:
        with _variant_vector_lock:
            state.vector_store.delete_chat_turns(message_ids)

    asyncio.create_task(asyncio.to_thread(_drop))


def _build_farewell_message(char_name: str, reason: str, farewell_type: str) -> str:
    """退席タイプに応じた退席メッセージを生成する。

    Args:
        char_name: 退席したキャラクター名。
        reason: 退席理由・補足テキスト（警告メッセージを含む場合あり）。
        farewell_type: "negative" / "positive" / "neutral" のいずれか。

    Returns:
        退席メッセージテキスト。
    """
    if farewell_type == "negative":
        base = f"{char_name}はこの会話を終わらせました。"
    elif farewell_type == "positive":
        base = f"{char_name}は満足して会話を終わらせました。"
    else:
        base = f"{char_name}は退席しました。"
    if reason:
        return f"{base}\n{reason}"
    return base


def _build_all_exited_message(exited_chars: list[dict]) -> str:
    """全員退席時の通知テキストを生成する。

    Args:
        exited_chars: [{"char_name": str, "reason": str, "farewell_type": str}] のリスト。

    Returns:
        各退席者の退席メッセージを改行で連結したテキスト。
    """
    lines = [
        _build_farewell_message(
            e["char_name"], e.get("reason", ""), e.get("farewell_type", "neutral")
        )
        for e in exited_chars
    ]
    lines.append("（チャットを再開するには新しいセッションを作成してください）")
    return "\n".join(lines)


# --- Pydantic スキーマ ---

class SessionCreate(BaseModel):
    """セッション作成リクエスト。"""

    model_id: str       # "{char_name}@{preset_name}"
    title: str | None = None


class SessionUpdate(BaseModel):
    """セッションタイトル更新リクエスト。"""

    title: str


class MessageCreate(BaseModel):
    """メッセージ送信リクエスト。"""

    content: str
    attachment_ids: list[str] | None = None
    model_id: str | None = None  # 送信時に使用するモデルを上書きする。省略時はセッションの model_id を使う。
    # 引き直し（再生成）の起点となるユーザ発話ID。指定時はその発話を作り直さずに
    # 使い回し、旧応答は新しい応答が確定するまで消さない（失敗しても元の応答が残る）。
    regenerate_from: str | None = None


async def build_1on1_chat_request(
    state,
    session,
    history_messages: list,
    user_content: str | list,
    model_id: str | None = None,
):
    """セッション情報からChatRequestを構築するヘルパー。

    1on1 固有の処理（コンテキストウィンドウ適用）を行った後、
    共通ファクトリ build_character_request に委譲する。
    SSE エンドポイントのほか、預かりメッセージの能動配達
    （services/gate/delivery.py — HTTP リクエスト文脈なし）からも呼ばれるため、
    Request ではなく app.state を直接受け取る。

    Args:
        state: FastAPI の app.state（sqlite / uploads_dir を持つ）。
        model_id: 使用するモデルIDを明示的に指定する場合に渡す。省略時はセッションの model_id を使う。
    """
    effective_id = model_id or session.model_id
    char_name, preset_name = parse_model_id(effective_id)

    character = require_character(state.sqlite, char_name)
    preset = require_preset(state.sqlite, preset_name)

    settings = state.sqlite.get_all_settings()

    # chronicle済みメッセージの保持上限をグローバル設定から取得（デフォルト: 10件）
    max_chronicled = int(settings.get("context_window_max_chronicled", 10))
    windowed = apply_context_window(history_messages, max_chronicled=max_chronicled)
    if len(windowed) < len(history_messages):
        # コンテキスト圧縮は正常動作なので WARN ではなくお知らせ（Notice）として記録する
        logger.log_notice(
            "context_window",
            f"全{len(history_messages)}件 → {len(windowed)}件に圧縮 (chronicle済み上限: {max_chronicled})",
        )
    from backend.services.chat.reactions import resolve_user_label
    messages = build_1on1_history(
        windowed, state.sqlite, state.uploads_dir,
        user_label=resolve_user_label(character, state.sqlite),
    )
    messages.append(Message(role="user", content=user_content))

    # 直前のキャラクター応答に含まれていた予想（ANTICIPATE_RESPONSE）を次ターンに注入する
    previous_anticipation = latest_anticipation(history_messages)

    # 対面モードは 1on1 専用の概念。scenario / 通常PC からは流れないよう、
    # ここ（1on1 経路）でのみ override として明示的に渡す。
    face_to_face = bool(getattr(character, "face_to_face_mode", 0))

    return build_character_request(
        character, preset, messages, session.id, settings, state.sqlite,
        previous_anticipation=previous_anticipation,
        face_to_face=face_to_face,
    )


# --- エンドポイント ---


def _take_pending_reactions(state, session_id: str, char) -> str:
    """未配達のユーザのリアクションを届いた扱いにし、本人へ渡す注釈文を返す（無ければ空）。"""
    from backend.services.chat.reactions import (
        build_reaction_delivery_annotation,
        resolve_user_label,
    )

    pending = state.sqlite.list_undelivered_user_reactions(session_id)
    if not pending:
        return ""
    messages_by_id = {m.id: m for m in state.sqlite.list_chat_messages(session_id)}
    state.sqlite.mark_reactions_delivered([r.id for r in pending])
    return build_reaction_delivery_annotation(
        pending, messages_by_id, resolve_user_label(char, state.sqlite),
    )

@router.get("/settings/user-name")
async def get_user_name(request: Request):
    """設定からユーザ名を取得する。"""
    user_name = request.app.state.sqlite.get_setting("user_name", "ユーザ")
    return {"user_name": user_name}


@router.get("/sessions")
async def list_sessions(request: Request):
    """チャットセッション一覧を新しい順で返す。"""
    sessions = request.app.state.sqlite.list_chat_sessions()
    return [session_to_dict(s) for s in sessions]


@router.post("/sessions", status_code=201)
async def create_session(request: Request, body: SessionCreate):
    """新しいチャットセッションを作成する。"""
    session_id = str(uuid.uuid4())
    title = body.title or "新しいチャット"

    session = request.app.state.sqlite.create_chat_session(
        session_id=session_id,
        model_id=body.model_id,
        title=title,
    )
    return session_to_dict(session)


def _list_message_window(
    sqlite, session_id: str, limit: int | None, before_id: str | None = None
) -> tuple[list, bool]:
    """メッセージのウィンドウと「まだ手前があるか」を返す。

    `limit + 1` 件を取って 1 件余れば has_older=True とする（件数一致の近似ではなく厳密）。
    `limit` が None なら全件で has_older=False。
    """
    if limit is None:
        return sqlite.list_chat_messages(session_id), False
    rows = sqlite.list_chat_messages(session_id, limit=limit + 1, before_id=before_id)
    has_older = len(rows) > limit
    if has_older:
        rows = rows[1:]
    return rows, has_older


@router.get("/sessions/{session_id}")
async def get_session(
    request: Request,
    session_id: str,
    limit: int | None = Query(default=None, ge=1),
):
    """セッションとそのメッセージ一覧を返す。

    `limit` を渡すと末尾から `limit` 件（直近ウィンドウ）だけを `messages` に載せ、
    それより手前が残っているかを `has_older_messages` で返す。過去へ遡るときは
    `GET /sessions/{id}/messages?before=&limit=` を使う。省略時は従来どおり全件。
    """
    session = request.app.state.sqlite.get_chat_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    messages, has_older = _list_message_window(request.app.state.sqlite, session_id, limit)
    result = session_to_dict(session)
    # ウィンドウ取得では reasoning を載せない（開いたときに取る）。全件取得は従来どおり載せる
    result["messages"] = [
        message_to_dict(m, request.app.state.sqlite, include_reasoning=limit is None)
        for m in messages
    ]
    result["has_older_messages"] = has_older
    # 枝ナビは最新ターン限定なので、末尾のキャラ応答にだけ付ける。
    if result["messages"] and messages[-1].role != "user":
        anchor = next((m for m in reversed(messages) if m.role == "user"), None)
        if anchor is None and has_older:
            # ウィンドウがキャラ発話だけで埋まっている（能動配達が続いた等）。起点の
            # ユーザ発話はウィンドウの外にあるので、全件を舐めずに最新 1 件だけ引く。
            anchor = request.app.state.sqlite.get_last_chat_message(session_id, role="user")
        if anchor is not None:
            _attach_variant_info(request.app.state, session_id, anchor.id, result["messages"][-1])
    return result


@router.get("/sessions/{session_id}/messages")
async def list_messages(
    request: Request,
    session_id: str,
    limit: int = Query(default=60, ge=1, le=500),
    before: str | None = Query(default=None),
):
    """メッセージの直近ウィンドウを返す（履歴の遡り読み込み用）。

    `before` にメッセージ ID を渡すと、そのメッセージより手前の直近 `limit` 件を
    昇順で返す。省略時は末尾から `limit` 件。`has_older` はさらに手前が残っているか。
    """
    sqlite = request.app.state.sqlite
    if not sqlite.get_chat_session(session_id):
        raise HTTPException(status_code=404, detail="Session not found")
    try:
        messages, has_older = _list_message_window(sqlite, session_id, limit, before)
    except ValueError:
        raise HTTPException(status_code=404, detail="Message not found")
    return {
        "messages": [message_to_dict(m, sqlite, include_reasoning=False) for m in messages],
        "has_older": has_older,
    }


@router.get("/sessions/{session_id}/messages/{message_id}/reasoning")
async def get_message_reasoning(request: Request, session_id: str, message_id: str):
    """1 件の reasoning を返す（推論ブロックを開いたときの遅延取得）。"""
    found, reasoning = request.app.state.sqlite.get_chat_message_reasoning(session_id, message_id)
    if not found:
        raise HTTPException(status_code=404, detail="Message not found")
    return {"reasoning": reasoning}


class VariantActivate(BaseModel):
    """最新ターンの応答を切り替えるリクエスト。"""

    anchor_message_id: str
    index: int  # 1 始まりの枝番号


def _attach_variant_info(state, session_id: str, anchor_message_id: str, msg_dict: dict) -> None:
    """最新ターンに兄弟の応答があれば、キャラ応答の dict に枝ナビ情報を足す。"""
    info = state.sqlite.get_chat_variant_info(session_id, anchor_message_id)
    if info:
        msg_dict["variant_index"] = info["index"]
        msg_dict["variant_count"] = info["count"]
        msg_dict["variant_anchor_id"] = anchor_message_id


@router.post("/sessions/{session_id}/variants/activate")
async def activate_variant(request: Request, session_id: str, body: VariantActivate):
    """最新ターンの応答を指定の枝へ切り替え、切替後の応答群を返す。

    docs/spec/chat_turn_variants.md。切り替えられるのは最新ターンだけ。
    """
    state = request.app.state
    session = state.sqlite.get_chat_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    result = state.sqlite.activate_chat_variant(
        session_id, body.anchor_message_id, body.index
    )
    if result is None:
        raise HTTPException(
            status_code=400, detail="最新ターンの応答以外は切り替えられません"
        )
    archived_ids, restored = result
    if archived_ids:
        # ベクトルも本線に揃える（退避分を外し、戻した分を登録し直す）。
        char_ids = get_participant_char_ids(session, state.sqlite)
        user_name = state.sqlite.get_setting("user_name", "ユーザ")

        def _sync_vectors() -> None:
            with _variant_vector_lock:
                state.vector_store.delete_chat_turns(archived_ids)
                for m in restored:
                    index_message_sync(m, char_ids, state.vector_store, user_name)

        asyncio.create_task(asyncio.to_thread(_sync_vectors))
    messages = [message_to_dict(m, state.sqlite) for m in restored]
    if messages:
        _attach_variant_info(state, session_id, body.anchor_message_id, messages[-1])
    return {"messages": messages}


# --- リアクション（docs/spec/message_reactions.md）---

class ReactionBody(BaseModel):
    emoji: str


def _session_character(state, session):
    model_id = getattr(session, "model_id", "") or ""
    char_name = model_id.rsplit("@", 1)[0] if "@" in model_id else model_id
    return state.sqlite.get_character_by_name(char_name) if char_name else None


def _reaction_to_dict(r) -> dict:
    from backend.api.utils import fmt_dt
    return {
        "id": r.id,
        "message_id": r.message_id,
        "reactor": r.reactor,
        "emoji": r.emoji,
        "created_at": fmt_dt(r.created_at),
        "delivered": r.delivered_at is not None,
    }


@router.get("/sessions/{session_id}/reactions")
async def list_reactions(request: Request, session_id: str):
    """セッションのリアクション一覧と、パレット・いま付けられるか（対面中は不可）を返す。"""
    from backend.services.chat.reactions import REACTION_PALETTE

    state = request.app.state
    session = state.sqlite.get_chat_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    char = _session_character(state, session)
    face_to_face = bool(int(getattr(char, "face_to_face_mode", 0) or 0)) if char else False
    return {
        "palette": list(REACTION_PALETTE),
        "enabled": char is not None and not face_to_face,
        "reactions": [_reaction_to_dict(r) for r in state.sqlite.list_active_reactions(session_id)],
    }


def _resolve_reaction_target(state, session_id: str, message_id: str):
    """ユーザがリアクションを付けられる発言かを検証し、(session, char) を返す。"""
    session = state.sqlite.get_chat_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    char = _session_character(state, session)
    if char is None:
        raise HTTPException(status_code=404, detail="Character not found")
    # 対面中は同じ空間にいるのでバッジを付けない（両方向とも）
    if int(getattr(char, "face_to_face_mode", 0) or 0):
        raise HTTPException(status_code=409, detail="対面中はリアクションを付けられません")
    msg = next(
        (m for m in state.sqlite.list_chat_messages(session_id) if m.id == message_id), None
    )
    if msg is None:
        raise HTTPException(status_code=404, detail="Message not found")
    if msg.role != "character" or getattr(msg, "is_system_message", None):
        raise HTTPException(status_code=400, detail="キャラクターの発言にだけ付けられます")
    return session, char


@router.put("/sessions/{session_id}/messages/{message_id}/reaction")
async def put_reaction(request: Request, session_id: str, message_id: str, body: ReactionBody):
    """キャラの発言にユーザのリアクションを付ける（付け直しは置き換え）。LLM は呼ばない。

    キャラへ届くのは、次の送信のターンか、待ち時間後の単独配達（reaction_delivery）。
    """
    from backend.services.chat.reactions import normalize_emoji

    state = request.app.state
    emoji = normalize_emoji(body.emoji)
    if emoji is None:
        raise HTTPException(status_code=400, detail="パレットにない絵文字です")
    _resolve_reaction_target(state, session_id, message_id)
    row = state.sqlite.set_reaction(
        session_id=session_id, message_id=message_id, reactor="user", emoji=emoji,
    )
    return _reaction_to_dict(row)


@router.delete("/sessions/{session_id}/messages/{message_id}/reaction", status_code=204)
async def delete_reaction(request: Request, session_id: str, message_id: str):
    """ユーザのリアクションを外す。届いた後に外しても、キャラには伝えない。"""
    state = request.app.state
    _resolve_reaction_target(state, session_id, message_id)
    state.sqlite.remove_reaction(message_id, "user")


@router.patch("/sessions/{session_id}")
async def update_session(request: Request, session_id: str, body: SessionUpdate):
    """セッションのタイトルを更新する。"""
    session = request.app.state.sqlite.update_chat_session(session_id, title=body.title)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    return session_to_dict(session)


@router.delete("/sessions/{session_id}", status_code=204)
async def delete_session(request: Request, session_id: str):
    """セッションとそのメッセージ・添付ファイルを削除する。"""
    import os
    attachments = request.app.state.sqlite.list_chat_attachments_by_session(session_id)
    for att in attachments:
        att_path = os.path.join(request.app.state.uploads_dir, att.id)
        try:
            os.remove(att_path)
        except FileNotFoundError:
            pass
    deleted_ids = request.app.state.sqlite.delete_chat_session(session_id)
    if deleted_ids is None:
        raise HTTPException(status_code=404, detail="Session not found")
    _schedule_chat_turn_drop(request.app.state, deleted_ids)


@router.delete("/sessions/{session_id}/messages/from/{message_id}", status_code=204)
async def delete_messages_from(request: Request, session_id: str, message_id: str):
    """指定メッセージ以降（自身を含む）をすべて削除する。"""
    session = request.app.state.sqlite.get_chat_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    deleted_ids = request.app.state.sqlite.delete_chat_messages_from(session_id, message_id)
    if deleted_ids is None:
        raise HTTPException(status_code=404, detail="Message not found")
    _schedule_chat_turn_drop(request.app.state, deleted_ids)


#: 添付種別ごとの拒否文言（ユーザにそのまま見せる）。
_ATTACHMENT_REJECTION = {
    "audio": "音声を渡せるのは Gemini（google プロバイダー）だけです",
}


def _reject_unsupported_attachments(state, model_id: str, attachment_ids: list[str] | None) -> None:
    """選択中プリセットが受け取れない添付が含まれていたら 400 で弾く。

    フロントは FileDialog の accept と選択後の MIME 検査で止めているが、
    スマホの FileDialog は accept を尊重しないことがある。すり抜けた分をここで
    止める二重ガード。プロバイダーが解決できない場合（未知のプリセット等）は
    ここでは判定せず、後段の通常フローのエラーに任せる。
    """
    if not attachment_ids:
        return
    from backend.providers.registry import supported_attachment_kinds

    _, preset_name = parse_model_id(model_id)
    preset = resolve_preset(state.sqlite, preset_name)
    if preset is None:
        return
    allowed = set(supported_attachment_kinds(preset.provider))
    for attachment_id in attachment_ids:
        meta = state.sqlite.get_chat_attachment(attachment_id)
        kind = attachment_kind(getattr(meta, "mime_type", None)) if meta else None
        if kind is None or kind in allowed:
            continue
        reason = _ATTACHMENT_REJECTION.get(kind, f"{kind} は渡せません")
        raise HTTPException(
            status_code=400,
            detail=f"このプリセット（{preset_name}）には添付を渡せません。{reason}。",
        )


@router.post("/sessions/{session_id}/messages/stream")
async def stream_message(request: Request, session_id: str, body: MessageCreate):
    """ユーザーメッセージを送信し、キャラクターの応答をSSEでストリーミング返却する。

    退席済みセッションへのリクエストは LLM をスキップし、退席者一覧のシステムメッセージを返す。
    relationship_status が "estranged" のキャラクターへのリクエストは恒久的に拒否する。
    別れの検出は AmbienceJudge がバックグラウンドで行い、次リクエスト時に反映される。
    """
    log_msg_id = new_message_id()
    current_log_session_id.set(session_id)

    state = request.app.state

    session = state.sqlite.get_chat_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    effective_model_id = body.model_id or session.model_id

    # current_log_target を log_front_input より先にセットしないと
    # _insert_main_entry が target=None で DB に INSERT してしまう
    char_name_for_check = effective_model_id.split("@")[0] if "@" in effective_model_id else effective_model_id
    current_log_target.set(char_name_for_check)

    logger.log_front_input(body.model_dump())

    # 添付の適合チェック: 非対応の種別（Gemini 以外への音声など）はここで止める。
    # 黙って捨てると「渡ったように見えて渡っていない」状態になるため、400 で返す。
    _reject_unsupported_attachments(state, effective_model_id, body.attachment_ids)

    # --- 引き直し（再生成）の解決 ---
    # 旧ターンはここでは消さない。新しい応答が確定した瞬間にだけ置き換える。
    # 先に消す実装だと、引き直しに失敗した時点で元の応答が DB ごと失われてしまう。
    regen_user_msg = None
    regen_replaced: list = []
    if body.regenerate_from:
        _all_msgs = state.sqlite.list_chat_messages(session_id)
        _pivot = next(
            (i for i, m in enumerate(_all_msgs) if m.id == body.regenerate_from), None
        )
        if _pivot is None:
            raise HTTPException(status_code=404, detail="Message not found")
        if _all_msgs[_pivot].role != "user":
            raise HTTPException(
                status_code=400, detail="引き直しの起点はユーザ発話でなければなりません"
            )
        regen_user_msg = _all_msgs[_pivot]
        regen_replaced = _all_msgs[_pivot + 1:]

    def _drop_replaced_turn() -> None:
        """引き直しで置き換えられる旧ターンを本線から外す。

        最新ターンなら chat_message_variants へ退避して ◀ ▶ で選び直せるようにし、
        過去ターンからの引き直し（下流ごと巻き戻る）なら従来どおり物理削除する。

        新しい応答を保存する直前にだけ呼ぶこと。ここを前倒しすると、モデルが
        エラーを返したときに元の応答を失う（封筒も無駄に retracted される）。
        """
        if not regen_replaced:
            return
        dropped_ids = state.sqlite.archive_chat_messages_as_variant(
            session_id, regen_user_msg.id
        )
        if dropped_ids is None:
            dropped_ids = state.sqlite.delete_chat_messages_from(
                session_id, regen_replaced[0].id
            )
        # 退避・物理削除いずれでも、本線から外れた応答が想起に出ないようベクトルからも外す。
        _schedule_chat_turn_drop(state, dropped_ids)

    # estranged チェック: relationship_status="estranged" のキャラクターへのリクエストをSSEで拒否する
    char_for_estranged = state.sqlite.get_character_by_name(char_name_for_check)
    # 当該キャラの現在の対面モード（0/1）。送信時の値をメッセージへ焼き付ける。
    # キャラ未取得（None）なら 0（テキスト）扱い。
    current_face_to_face = int(getattr(char_for_estranged, "face_to_face_mode", 0) or 0) if char_for_estranged else 0
    if char_for_estranged and getattr(char_for_estranged, "relationship_status", "active") == "estranged":
        estranged_text = f"{char_name_for_check}はあなたとの別れを決断しました。この関係は修復できません。"
        if regen_user_msg is not None:
            # 引き直しならモデルを呼ばずに確定するので、この時点で置き換えてよい。
            _drop_replaced_turn()
            user_msg_e = regen_user_msg
        else:
            user_msg_id_e = str(uuid.uuid4())
            user_msg_e = state.sqlite.create_chat_message(
                message_id=user_msg_id_e,
                session_id=session_id,
                role="user",
                content=body.content,
                attachments=body.attachment_ids or None,
                face_to_face=current_face_to_face,
            )
        sys_msg_id_e = str(uuid.uuid4())
        sys_msg_e = state.sqlite.create_chat_message(
            message_id=sys_msg_id_e,
            session_id=session_id,
            role="character",
            content=estranged_text,
            character_name=char_name_for_check,
            is_system_message=True,
            face_to_face=current_face_to_face,
        )

        async def estranged_generator():
            """estranged キャラクター向けSSEジェネレーター。"""
            done_data = json.dumps({
                "type": "done",
                "user_message": message_to_dict(user_msg_e, state.sqlite),
                "character_message": message_to_dict(sys_msg_e, state.sqlite),
            }, ensure_ascii=False)
            yield f"data: {done_data}\n\n"

        return StreamingResponse(
            estranged_generator(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no"},
        )

    # 退席済みチェック: 1on1セッションでキャラクターが退席済みの場合はLLMをスキップする
    exited_chars: list[dict] = getattr(session, "exited_chars", None) or []
    already_exited = any(e["char_name"] == char_name_for_check for e in exited_chars)

    # チャット履歴インデックス登録用にセッション参加キャラIDとユーザ名を解決する
    _chat_char_ids = get_participant_char_ids(session, state.sqlite)
    _chat_user_name = state.sqlite.get_setting("user_name", "ユーザ")

    # --- 応答可能性ゲート（めぐり Phase 5 → 生活カレンダー §5 で一般化） ---
    # 同期 SSE で即時応答するのは OnTime（対面含む）だけ。それ以外（active / busy /
    # offline）のユーザ発言は預かり（delivered_at=NULL）で保存だけして LLM を呼ばない。
    # active / busy は能動配達スケジューラがチェック間隔×返信率で配達・返信し、
    # offline は従来どおり次の非 offline チェック点（または次のユーザリクエスト）で
    # まとめてキャラに渡る。従来キャラ（生活カレンダー無効）は available が
    # OnTime / offline の二値に写るため、挙動は従来と変わらない。
    from backend.services.gate import check_availability, is_usual_scene_running
    _availability = check_availability(
        char_for_estranged,
        usual_scene_running=(
            is_usual_scene_running(state.sqlite, char_for_estranged.id)
            if char_for_estranged else False
        ),
        sqlite=state.sqlite,
    )
    # 引き直しは「配達済みのターンをやり直す」操作なので、預かり判定は通さない。
    # 対面中に眠っている（§7.7）なら預かりに回さず本人へ届ける — そばで話しかけられた
    # 眠っている本人が、起きるかどうかをそのターンの中で決める。
    from backend.services.gate.face_to_face_sleep import asleep_in_face_to_face
    _sync_response = (
        regen_user_msg is not None
        or _availability.state == "OnTime"
        or asleep_in_face_to_face(char_for_estranged, state.sqlite) is not None
    )

    if regen_user_msg is not None:
        # 引き直しでは発話を作り直さない（同じ発話への応答だけを引き直す）。
        # ベクトル登録も初回で済んでいるため再実行しない。
        user_msg = regen_user_msg
    else:
        user_msg_id = str(uuid.uuid4())
        user_msg = state.sqlite.create_chat_message(
            message_id=user_msg_id,
            session_id=session_id,
            role="user",
            content=body.content,
            attachments=body.attachment_ids or None,
            face_to_face=current_face_to_face,
            delivered=_sync_response,
        )
        asyncio.create_task(asyncio.to_thread(
            index_message_sync, user_msg, _chat_char_ids, state.vector_store, _chat_user_name
        ))

    if not _sync_response and not already_exited:
        # 預かり通知（システムメッセージ）: 既存の退席フローと同じ SSE 形で返す。
        # 通知自体は保存する（リロード後もユーザが状況を確認できるように）。
        # offline（席にいない）と active/busy（いるが手が離せない）で文言を分ける。
        _reason = _availability.reason or "予定あり"
        if _availability.state == "offline":
            escrow_text = (
                f"{char_name_for_check}はいま席を外しています（{_reason}）。"
                "メッセージは届いていて、戻ったら読みます。"
            )
        else:
            escrow_text = (
                f"{char_name_for_check}はいま手が離せないようです（{_reason}）。"
                "メッセージは届いていて、手が空いたときに読みます。"
            )
        escrow_sys_msg = state.sqlite.create_chat_message(
            message_id=str(uuid.uuid4()),
            session_id=session_id,
            role="character",
            content=escrow_text,
            character_name=char_name_for_check,
            is_system_message=True,
            face_to_face=current_face_to_face,
        )

        async def escrow_generator():
            """預かり（escrow）向け SSE ジェネレーター。LLM は呼ばない。"""
            done_data = json.dumps({
                "type": "done",
                "user_message": message_to_dict(user_msg, state.sqlite),
                "character_message": message_to_dict(escrow_sys_msg, state.sqlite),
            }, ensure_ascii=False)
            yield f"data: {done_data}\n\n"

        return StreamingResponse(
            escrow_generator(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no"},
        )

    if already_exited:
        # 退席済み → 全退席者のシステムメッセージを1件返す
        _drop_replaced_turn()
        sys_text = _build_all_exited_message(exited_chars)
        sys_msg_id = str(uuid.uuid4())
        sys_msg = state.sqlite.create_chat_message(
            message_id=sys_msg_id,
            session_id=session_id,
            role="character",
            content=sys_text,
            character_name=char_name_for_check,
            is_system_message=True,
            face_to_face=current_face_to_face,
        )

        async def already_exited_generator():
            """退席済みセッション向けSSEジェネレーター。"""
            done_data = json.dumps({
                "type": "done",
                "user_message": message_to_dict(user_msg, state.sqlite),
                "character_message": message_to_dict(sys_msg, state.sqlite),
            }, ensure_ascii=False)
            yield f"data: {done_data}\n\n"

        return StreamingResponse(
            already_exited_generator(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no"},
        )

    history_before = state.sqlite.list_chat_messages(session_id)
    # 引き直しでは置き換え対象の旧ターンがまだ DB に残っているため、履歴からも外す。
    _excluded_ids = {user_msg.id, *(m.id for m in regen_replaced)}
    history = [m for m in history_before if m.id not in _excluded_ids]

    # 預かり分の配達（めぐり Phase 5）: available でここまで来たら、過去の預かり
    # メッセージをまとめて配達する。LLM に渡すコピーにだけ時間差注釈を付け
    # （DB の本文は変更しない）、delivered_at と chat.message 封筒を確定させる。
    from backend.services.gate import format_escrow_annotation
    _pending = [
        m for m in history
        if getattr(m, "delivered_at", None) is None
        and not getattr(m, "is_system_message", None)
    ]
    if _pending:
        for m in _pending:
            m.content = format_escrow_annotation(m)
        state.sqlite.mark_messages_delivered([m.id for m in _pending])

    # まだ届いていないユーザのリアクションも、このターンに併合して届ける
    # （docs/spec/message_reactions.md。「バッジを付けてから返事を書く」が1回のリクエストで済む）。
    # 引き直しは配達済みターンのやり直しなので拾わない。
    _reaction_annotation = ""
    if regen_user_msg is None:
        _reaction_annotation = _take_pending_reactions(state, session_id, char_for_estranged)

    if len(history) == 0 and session.title == "新しいチャット":
        effective_title = body.content[:30].replace("\n", " ")
        state.sqlite.update_chat_session(session_id, title=effective_title)
    else:
        effective_title = session.title

    # 引き直しは保存済み発話をそのまま渡す（フロントが送る内容とのズレを作らない）。
    _sent_content = regen_user_msg.content if regen_user_msg is not None else body.content
    _sent_attachment_ids = (
        list(regen_user_msg.attachments or [])
        if regen_user_msg is not None
        else (body.attachment_ids or [])
    )
    if _reaction_annotation:
        from backend.services.chat.request_builder import wrap_turn_context
        _sent_content = f"{_sent_content}\n\n{wrap_turn_context(_reaction_annotation)}"
    user_content: str | list = build_message_content(
        _sent_content, _sent_attachment_ids, state.sqlite, state.uploads_dir
    )

    try:
        chat_request = await build_1on1_chat_request(state, session, history, user_content, model_id=effective_model_id)
    except HTTPException:
        raise

    async def event_source():
        """通常チャット 1 ターン分のイベントを yield する。SSE 変換は stream_sse が行う。

        この関数は独立タスクで走るため、クライアントが切断しても最後まで完走する
        （＝ キャラ発話の `create_chat_message` が接続の生死に左右されない）。
        """
        nonlocal effective_model_id
        from datetime import datetime as _dt
        turn_started_at = _dt.now()
        full_text = ""
        accumulated_reasoning = ""
        anticipation_text = ""
        # 1on1 は SceneLoop の最小構成（max_iterations=1）で回す。Scenario と同じ
        # フロー骨に乗ることで、将来的な拡張（複数ターン連鎖、エラーリトライ等）も
        # Strategy 差し替えだけで対応できるようにしておく。
        scene_loop = SceneLoop(
            router=OneOnOneRouter(),
            executor=OneOnOneExecutor(state.chat_service),
            max_iterations=1,
        )
        loop_state = LoopState(context={"pending_request": chat_request})
        try:
            async for event in scene_loop.run(initial_state=loop_state):
                # SceneLoop 終端通知は API 層では使わない（テキスト末尾の確定処理は
                # 既存どおり ``done`` イベントで送る）。
                if event[0] == "loop_complete":
                    continue
                chunk_type, content = event
                if chunk_type == "provider_error_notice":
                    # 引き直し中にモデルがエラーを返したら、エラー文を新しい応答として
                    # 保存せず、旧応答を本線に残したまま失敗として返す（フロントは旧応答を戻す）。
                    # 通常送信では従来どおりエラー文をキャラ発話として保存する。
                    if regen_user_msg is not None:
                        yield ("error", {"message": f"引き直しに失敗しました（{content}）"})
                        return
                    continue
                if chunk_type == "inscribed_memories":
                    display = format_memories_for_sse(content)
                    if display:
                        accumulated_reasoning += display
                        yield ("reasoning", {"content": display})
                elif chunk_type == "recall_error":
                    # 想起失敗メッセージを reasoning 行として流す。
                    # 記憶行/スレッド行のパターンに一致しないため、フロントではスケッチ欄に表示される。
                    display = content + "\n"
                    accumulated_reasoning += display
                    yield ("reasoning", {"content": display})
                elif chunk_type == "working_memory_threads":
                    display = format_recalled_threads(content)
                    if display:
                        accumulated_reasoning += display
                        yield ("reasoning", {"content": display})
                elif chunk_type == "thinking":
                    if content:
                        accumulated_reasoning += content
                        yield ("reasoning", {"content": content})
                elif chunk_type == "text":
                    full_text += content
                    if content:
                        yield ("chunk", {"content": content})
                elif chunk_type == "anticipation":
                    # キャラクターの予想（期待）。UIには本文として流さず、DB保存して次ターンに注入する。
                    anticipation_text = content
        except Exception as e:
            yield ("error", {"message": str(e)})
            return

        clean_text = full_text
        # log_front_output は service.py 内で呼び出し済みのため、ここでは不要
        if accumulated_reasoning:
            logger.log_reasoning(accumulated_reasoning)
        used_char_name, used_preset_name = effective_model_id.rsplit("@", 1) if "@" in effective_model_id else (effective_model_id, None)

        # 言葉を返さないターン（本文が [no_reply] だけ、または本文なし＋react）は、バブルを作らない。
        # 引き直しでは旧応答を置き換える行が要るので、この扱いをせず空の本文で保存する。
        from backend.services.chat.no_reply import is_no_reply
        no_reply = is_no_reply(clean_text)
        if regen_user_msg is None and (no_reply or not clean_text.strip()):
            reacted = state.sqlite.has_character_reaction_since(session_id, turn_started_at)
        else:
            reacted = False
        if regen_user_msg is None and (no_reply or reacted):
            if reacted:
                from backend.lib.notify import notify_character_spoke
                notify_character_spoke(used_char_name, source="1on1", session_id=session_id)
            state.sqlite.update_chat_session(session_id, title=effective_title, model_id=effective_model_id)
            yield ("done", {
                "log_message_id": log_msg_id,
                "user_message": message_to_dict(user_msg, state.sqlite),
                "character_message": None,
            })
            return

        if no_reply:
            clean_text = ""

        # ここまで来た＝応答が確定した。この瞬間にだけ旧ターンを落として置き換える。
        _drop_replaced_turn()

        char_msg_id = str(uuid.uuid4())
        char_msg = state.sqlite.create_chat_message(
            message_id=char_msg_id,
            session_id=session_id,
            role="character",
            content=clean_text,
            reasoning=accumulated_reasoning if accumulated_reasoning else None,
            character_name=used_char_name,
            preset_name=used_preset_name,
            log_message_id=log_msg_id,
            anticipation=anticipation_text or None,
            face_to_face=current_face_to_face,
        )
        asyncio.create_task(asyncio.to_thread(
            index_message_sync, char_msg, _chat_char_ids, state.vector_store, _chat_user_name
        ))

        # 計器 Tier 2: キャラ応答の外形スキャン（フォーマット残骸・エラー形状・
        # Assistant 混入・言語逸脱）。誤検知許容の smell 記録で、失敗しても本流は止めない。
        from backend.services.instruments.tier2 import record_response_smells
        record_response_smells(
            state.sqlite, clean_text, character_name=used_char_name, feature="chat",
        )

        # キャラクター回答到着完了 → ntfy プッシュ通知（ベストエフォート）。
        from backend.lib.notify import notify_character_spoke
        notify_character_spoke(
            used_char_name, source="1on1", session_id=session_id, message_id=char_msg_id,
        )

        state.sqlite.update_chat_session(session_id, title=effective_title, model_id=effective_model_id)

        char_msg_dict = message_to_dict(char_msg, state.sqlite)
        _attach_variant_info(state, session_id, user_msg.id, char_msg_dict)
        yield ("done", {
            "log_message_id": log_msg_id,
            "user_message": message_to_dict(user_msg, state.sqlite),
            "character_message": char_msg_dict,
        })

    return StreamingResponse(
        stream_sse(event_source, label="chat"),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
