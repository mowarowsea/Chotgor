"""メッセージへのリアクション CRUD — SQLiteStore Mixin。

chat_message_reactions テーブル（docs/spec/message_reactions.md）への
付ける・外す・読み出し・配達マークを担う層。

設計上の要点:
    - 付ける側（user / character）ごとに1メッセージ1つ。付け直しは旧行を removed にして
      新行を足す（外した記録も行として残る）。
    - ユーザのリアクションは「届いた（delivered_at）」時点でキャラの身に起きたことになり、
      その時刻で chat.reaction 封筒を積む。キャラのリアクションは付けた時刻で積む。
    - パレットの検証は呼び出し側（API・react ツール）の責務。ここは値を信じて書く。
"""

import uuid
from datetime import datetime


class ReactionStoreMixin:
    """chat_message_reactions テーブルへの CRUD を提供する Mixin。"""

    def set_reaction(
        self,
        *,
        session_id: str,
        message_id: str,
        reactor: str,
        emoji: str,
        now: datetime | None = None,
    ):
        """リアクションを付ける（同じ付け手の既存リアクションは置き換える）。

        同じ絵文字がすでに付いていれば何もせず既存行を返す。
        reactor="character" は作成時点で届いた扱い（delivered_at=now）にし、封筒も積む。
        """
        from backend.repositories.sqlite.store import ChatMessageReaction

        now = now or datetime.now()
        with self.get_session() as session:
            current = self._active_reaction(session, message_id, reactor)
            if current is not None and current.emoji == emoji:
                return current
            if current is not None:
                current.removed_at = now
            row = ChatMessageReaction(
                id=str(uuid.uuid4()),
                session_id=session_id,
                message_id=message_id,
                reactor=reactor,
                emoji=emoji,
                created_at=now,
                delivered_at=now if reactor == "character" else None,
            )
            session.add(row)
            if reactor == "character":
                self._append_reaction_envelope(session, row, now)
            session.commit()
            session.refresh(row)
            return row

    def remove_reaction(self, message_id: str, reactor: str) -> bool:
        """付け手のリアクションを外す。外すものが無ければ False。"""
        with self.get_session() as session:
            current = self._active_reaction(session, message_id, reactor)
            if current is None:
                return False
            current.removed_at = datetime.now()
            session.commit()
            return True

    def list_active_reactions(self, session_id: str) -> list:
        """セッションの外されていないリアクションを作成順に返す。"""
        from backend.repositories.sqlite.store import ChatMessageReaction

        with self.get_session() as session:
            return (
                session.query(ChatMessageReaction)
                .filter(
                    ChatMessageReaction.session_id == session_id,
                    ChatMessageReaction.removed_at.is_(None),
                )
                .order_by(ChatMessageReaction.created_at.asc())
                .all()
            )

    def list_visible_reactions_for_character(self, session_ids: list[str]) -> list:
        """キャラ本人から見えるリアクション（外されておらず、届いているもの）を返す。

        まだ届いていないユーザのリアクションは、本人の会話履歴にも Chronicle にも出さない。
        """
        from backend.repositories.sqlite.store import ChatMessageReaction

        if not session_ids:
            return []
        with self.get_session() as session:
            return (
                session.query(ChatMessageReaction)
                .filter(
                    ChatMessageReaction.session_id.in_(session_ids),
                    ChatMessageReaction.removed_at.is_(None),
                    ChatMessageReaction.delivered_at.isnot(None),
                )
                .order_by(ChatMessageReaction.created_at.asc())
                .all()
            )

    def list_undelivered_user_reactions(self, session_id: str) -> list:
        """セッションのまだ届いていないユーザのリアクションを作成順に返す。"""
        from backend.repositories.sqlite.store import ChatMessageReaction

        with self.get_session() as session:
            return (
                session.query(ChatMessageReaction)
                .filter(
                    ChatMessageReaction.session_id == session_id,
                    ChatMessageReaction.reactor == "user",
                    ChatMessageReaction.delivered_at.is_(None),
                    ChatMessageReaction.removed_at.is_(None),
                )
                .order_by(ChatMessageReaction.created_at.asc())
                .all()
            )

    def list_sessions_with_undelivered_reactions(self) -> list[tuple]:
        """未配達のユーザのリアクションを持つセッションを返す。

        Returns:
            `(ChatSession, 最古の作成時刻, 最新の作成時刻)` のリスト。
        """
        from sqlalchemy import func

        from backend.repositories.sqlite.store import ChatMessageReaction, ChatSession

        with self.get_session() as session:
            return (
                session.query(
                    ChatSession,
                    func.min(ChatMessageReaction.created_at),
                    func.max(ChatMessageReaction.created_at),
                )
                .join(ChatMessageReaction, ChatMessageReaction.session_id == ChatSession.id)
                .filter(
                    ChatMessageReaction.reactor == "user",
                    ChatMessageReaction.delivered_at.is_(None),
                    ChatMessageReaction.removed_at.is_(None),
                )
                .group_by(ChatSession.id)
                .all()
            )

    def mark_reactions_delivered(self, reaction_ids: list[str], now: datetime | None = None) -> None:
        """ユーザのリアクションを届いた扱いにし、chat.reaction 封筒を届いた時刻で積む。"""
        from backend.repositories.sqlite.store import ChatMessageReaction

        if not reaction_ids:
            return
        now = now or datetime.now()
        with self.get_session() as session:
            rows = (
                session.query(ChatMessageReaction)
                .filter(
                    ChatMessageReaction.id.in_(reaction_ids),
                    ChatMessageReaction.delivered_at.is_(None),
                )
                .all()
            )
            for row in rows:
                row.delivered_at = now
                self._append_reaction_envelope(session, row, now)
            session.commit()

    def has_character_reaction_since(self, session_id: str, since: datetime) -> bool:
        """since 以降にキャラがこのセッションで付けたリアクションがあるか。"""
        from backend.repositories.sqlite.store import ChatMessageReaction

        with self.get_session() as session:
            return (
                session.query(ChatMessageReaction.id)
                .filter(
                    ChatMessageReaction.session_id == session_id,
                    ChatMessageReaction.reactor == "character",
                    ChatMessageReaction.created_at >= since,
                )
                .first()
                is not None
            )

    # --- 内部ヘルパー（開いている Session 内で使う） ---

    @staticmethod
    def _active_reaction(session, message_id: str, reactor: str):
        from backend.repositories.sqlite.store import ChatMessageReaction

        return (
            session.query(ChatMessageReaction)
            .filter(
                ChatMessageReaction.message_id == message_id,
                ChatMessageReaction.reactor == reactor,
                ChatMessageReaction.removed_at.is_(None),
            )
            .first()
        )

    @staticmethod
    def _delete_reactions_for_messages_in_session(session, message_ids: list[str]) -> None:
        """メッセージに付いたリアクションを物理削除する（メッセージ削除・退避の追従用）。"""
        from backend.repositories.sqlite.store import ChatMessageReaction

        if not message_ids:
            return
        session.query(ChatMessageReaction).filter(
            ChatMessageReaction.message_id.in_(message_ids)
        ).delete(synchronize_session=False)

    def _append_reaction_envelope(self, session, row, occurred_at: datetime) -> None:
        """chat.reaction 封筒を1件積む（同一トランザクション内で呼ぶこと）。"""
        from backend.repositories.sqlite.store import ChatSession

        chat_session = session.get(ChatSession, row.session_id)
        if chat_session is None or not chat_session.model_id:
            return
        char_name = chat_session.model_id.rsplit("@", 1)[0]
        char_id = self._resolve_character_id_by_name_in_session(session, char_name)
        if not char_id:
            return
        self._append_timeline_event(
            session,
            character_id=char_id,
            event_type="chat.reaction",
            occurred_at=occurred_at,
            actor=row.reactor,
            counterpart="user",
            origin="real",
            modality="text",
            session_id=row.session_id,
            source_table="chat_message_reactions",
            source_id=row.id,
            payload={"emoji": row.emoji, "message_id": row.message_id},
        )
