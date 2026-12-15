"""チャットセッション・メッセージ・画像 CRUD — SQLiteStore Mixin。"""

import uuid
from datetime import datetime

from sqlalchemy import Integer, false, literal_column, or_

# SQLite の暗黙 rowid（挿入順に単調増加）。`chat_messages` には turn_index 相当の列が無いので、
# 同一 created_at の並びと履歴ウィンドウのカーソルの第 2 キーに使う。
_ROWID = literal_column("rowid", Integer)


def _message_order(ChatMessage, desc: bool = False):
    """メッセージの正本順 `(created_at, rowid)` の order_by 句を返す。

    created_at は `datetime.now()` 既定で、user 発話と預かり通知のように続けて insert される
    行は環境（Windows ＋ Python 3.12 以前の約 15ms 分解能）によっては同時刻になる。
    第 2 キーを id（乱数 UUID）にすると挿入順が崩れるので rowid で挿入順に固定する。
    ウィンドウ・全件・最新ターン判定・以降削除のすべてがこの順を使い、境界が食い違わないようにする。
    """
    if desc:
        return (ChatMessage.created_at.desc(), _ROWID.desc())
    return (ChatMessage.created_at.asc(), _ROWID.asc())


class ChatStoreMixin:
    """チャットセッション・メッセージ・添付画像の作成・取得・更新・削除を担う Mixin。"""

    # --- Chat Sessions ---

    def create_chat_session(
        self,
        session_id: str,
        model_id: str,
        title: str = "新しいチャット",
        session_type: str = "1on1",
    ):
        """チャットセッションを作成する。"""
        with self.get_session() as session:
            from backend.repositories.sqlite.store import ChatSession
            obj = ChatSession(
                id=session_id,
                model_id=model_id,
                title=title,
                session_type=session_type,
            )
            session.add(obj)
            session.commit()
            session.refresh(obj)
            return obj

    def get_chat_session(self, session_id: str):
        """IDでチャットセッションを取得する。"""
        with self.get_session() as session:
            from backend.repositories.sqlite.store import ChatSession
            return session.get(ChatSession, session_id)

    def list_chat_sessions(self, limit: int = 100) -> list:
        """チャットセッション一覧を新しい順で返す。"""
        with self.get_session() as session:
            from backend.repositories.sqlite.store import ChatSession
            return (
                session.query(ChatSession)
                .order_by(ChatSession.updated_at.desc())
                .limit(limit)
                .all()
            )

    def update_chat_session(self, session_id: str, **kwargs):
        """チャットセッションを更新する。"""
        with self.get_session() as session:
            from backend.repositories.sqlite.store import ChatSession
            obj = session.get(ChatSession, session_id)
            if not obj:
                return None
            for k, v in kwargs.items():
                if hasattr(obj, k):
                    setattr(obj, k, v)
            obj.updated_at = datetime.now()
            session.commit()
            session.refresh(obj)
            return obj

    def delete_chat_session(self, session_id: str) -> list[str] | None:
        """チャットセッションとそのメッセージ・添付レコードを削除する。

        Returns:
            削除した chat_messages.id のリスト（メッセージ0件なら空リスト）。
            セッションが存在しなければ None。呼び出し側は LanceDB chat_turns の
            掃除にこのリストを使う。
        """
        with self.get_session() as session:
            from backend.repositories.sqlite.store import (
                ChatAttachment, ChatMessage, ChatMessageVariant, ChatSession,
            )
            # 封筒は削除せず retracted マーク（セッションごと消してもタイムラインの
            # 存在記録は残す。retracted は全観測者から hidden）
            message_ids = [
                row[0]
                for row in session.query(ChatMessage.id)
                .filter(ChatMessage.session_id == session_id)
                .all()
            ]
            self._retract_timeline_events_in_session(
                session, "chat_messages", message_ids
            )
            session.query(ChatMessage).filter(ChatMessage.session_id == session_id).delete()
            session.query(ChatMessageVariant).filter(
                ChatMessageVariant.session_id == session_id
            ).delete()
            session.query(ChatAttachment).filter(ChatAttachment.session_id == session_id).delete()
            from backend.repositories.sqlite.store import ChatMessageReaction
            session.query(ChatMessageReaction).filter(
                ChatMessageReaction.session_id == session_id
            ).delete()
            obj = session.get(ChatSession, session_id)
            if not obj:
                session.commit()
                return None
            session.delete(obj)
            session.commit()
            return message_ids

    # --- Chat Messages ---

    def create_chat_message(
        self,
        message_id: str,
        session_id: str,
        role: str,
        content: str,
        reasoning: str | None = None,
        attachments: list | None = None,
        character_name: str | None = None,
        preset_name: str | None = None,
        is_system_message: bool = False,
        log_message_id: str | None = None,
        anticipation: str | None = None,
        face_to_face: int = 0,
        delivered: bool = True,
        created_at: datetime | None = None,
    ):
        """チャットメッセージを作成する。

        Args:
            is_system_message: True の場合、退席通知などのシステムメッセージとしてフラグを立てる。
            log_message_id: デバッグログフォルダ名（8桁hex）。CHOTGOR_DEBUG=1 時のみ設定される。
            anticipation: キャラクターが本文末尾に書いた予想（期待）。次ターンのシステムプロンプトに注入される。
            face_to_face: 当該メッセージが交わされた時点のチャットモード（0=テキスト / 1=対面）。
                キャラクタースコープの face_to_face_mode を送信時に焼き付ける。
            delivered: False なら「預かり（escrow）」として delivered_at=NULL で保存する
                （キャラ未読・LLM 未到達。availability が戻ったら配達される）。
                既定 True（即配達＝従来挙動）。
            created_at: 並び順の基準時刻。None なら現在時刻。リアクション配達の返信は
                生成開始時刻を入れる（行き違っても「見た時点」の位置に並べるため）。
        """
        with self.get_session() as session:
            from backend.repositories.sqlite.store import ChatMessage
            msg = ChatMessage(
                id=message_id,
                session_id=session_id,
                role=role,
                content=content,
                reasoning=reasoning,
                attachments=attachments or None,
                character_name=character_name,
                preset_name=preset_name,
                is_system_message=1 if is_system_message else None,
                log_message_id=log_message_id or None,
                anticipation=anticipation or None,
                face_to_face=1 if face_to_face else 0,
                delivered_at=datetime.now() if delivered else None,
            )
            if created_at is not None:
                msg.created_at = created_at
            session.add(msg)
            # タイムライン封筒 dual-write（chat.message）— 同一トランザクション。
            # システムメッセージ（退席通知等）は「キャラの身に起きたこと」ではない
            # 表示上の掲示なので封筒に載せない（退席自体は chat.farewell が載る）。
            # 預かり（delivered=False）のメッセージもまだキャラの身に起きていないため
            # ここでは載せず、配達時（mark_messages_delivered）に封筒を作る。
            if not is_system_message and delivered:
                self._append_chat_message_envelope(session, msg, occurred_at=created_at)
            session.commit()
            session.refresh(msg)
            return msg

    def list_chat_messages(
        self,
        session_id: str,
        limit: int | None = None,
        before_id: str | None = None,
    ) -> list:
        """セッション内のメッセージを時系列順（古い順）で返す。

        `limit` を渡すと末尾からその件数だけ（直近ウィンドウ）、`before_id` を併せて渡すと
        そのメッセージより手前の直近 `limit` 件（遡り読み込み）を返す。どちらも昇順の配列。
        省略時は全件（LLM へ渡す履歴・エクスポートなど履歴全体が要る用途向け）。

        カーソルと並び順は `(created_at, rowid)` の複合（`_message_order`）。`chat_messages` には
        `scenario_turns.turn_index` のような単調増加列が無く、`created_at` だけでは同時刻の
        衝突で境界が曖昧になるため。rowid なら同時刻でも挿入順が保たれる
        （枝の復元で再 INSERT された行は created_at を元の値で戻すので、同時刻の行が
        他に無い限り位置は変わらない）。

        Raises:
            ValueError: `before_id` がこのセッションに存在しない。
        """
        with self.get_session() as session:
            from backend.repositories.sqlite.store import ChatMessage
            q = session.query(ChatMessage).filter(ChatMessage.session_id == session_id)
            if before_id is not None:
                anchor = (
                    session.query(ChatMessage.created_at, _ROWID)
                    .filter(ChatMessage.session_id == session_id, ChatMessage.id == before_id)
                    .first()
                )
                if anchor is None:
                    raise ValueError(f"message not found: {before_id}")
                q = q.filter(
                    (ChatMessage.created_at < anchor[0])
                    | ((ChatMessage.created_at == anchor[0]) & (_ROWID < anchor[1]))
                )
            if limit is None:
                return q.order_by(*_message_order(ChatMessage)).all()
            # 末尾（新しい側）から limit 件を取り、昇順へ戻す
            rows = (
                q.order_by(*_message_order(ChatMessage, desc=True))
                .limit(limit)
                .all()
            )
            rows.reverse()
            return rows

    def get_chat_message_reasoning(self, session_id: str, message_id: str) -> tuple[bool, str | None]:
        """1 件の reasoning を返す（推論ブロックの遅延取得用）。(見つかったか, reasoning)。"""
        with self.get_session() as session:
            from backend.repositories.sqlite.store import ChatMessage
            row = (
                session.query(ChatMessage.reasoning)
                .filter(ChatMessage.session_id == session_id, ChatMessage.id == message_id)
                .first()
            )
            return (row is not None, row[0] if row else None)

    def get_last_chat_message(self, session_id: str, role: str | None = None):
        """セッション内で最新のメッセージを返す（`role` 指定でその役割に絞る）。無ければ None。

        並びは `list_chat_messages` と同じ正本順。履歴ウィンドウに user 発話が 1 件も
        載らなかったときに、枝ナビの起点（最新のユーザ発話）をウィンドウ外から引くために使う。
        """
        with self.get_session() as session:
            from backend.repositories.sqlite.store import ChatMessage
            q = session.query(ChatMessage).filter(ChatMessage.session_id == session_id)
            if role is not None:
                q = q.filter(ChatMessage.role == role)
            return q.order_by(*_message_order(ChatMessage, desc=True)).first()

    def get_face_to_face_run_start(
        self, session_id: str, before: datetime | None = None
    ) -> datetime | None:
        """セッション末尾（before 以前）から連続する対面メッセージ列の、最初の時刻を返す。

        最後の非対面メッセージより後にある最初の対面メッセージの created_at。
        システムメッセージ（退席通知等）はモードの区切りに数えない。
        末尾が非対面なら None（before に末尾の対面発話時刻を渡せば、終わった直後の列も引ける）。
        """
        with self.get_session() as session:
            from backend.repositories.sqlite.store import ChatMessage
            not_system = (ChatMessage.is_system_message == None) | (ChatMessage.is_system_message == 0)  # noqa: E711
            q = session.query(ChatMessage.created_at).filter(
                ChatMessage.session_id == session_id, not_system,
            )
            if before is not None:
                q = q.filter(ChatMessage.created_at <= before)
            last_text = (
                q.filter(ChatMessage.face_to_face == 0)
                .order_by(ChatMessage.created_at.desc())
                .first()
            )
            run = q.filter(ChatMessage.face_to_face == 1)
            if last_text is not None:
                run = run.filter(ChatMessage.created_at > last_text[0])
            first = run.order_by(ChatMessage.created_at.asc()).first()
            return first[0] if first else None

    def get_last_character_message(self, session_id: str):
        """セッション内で最新のキャラ発話（システムメッセージ除く）を返す。無ければ None。"""
        with self.get_session() as session:
            from backend.repositories.sqlite.store import ChatMessage
            return (
                session.query(ChatMessage)
                .filter(
                    ChatMessage.session_id == session_id,
                    ChatMessage.role == "character",
                    (ChatMessage.is_system_message == None) | (ChatMessage.is_system_message == 0),  # noqa: E711
                )
                .order_by(ChatMessage.created_at.desc())
                .first()
            )

    def count_character_messages_since(self, session_id: str, since: datetime) -> int:
        """セッション内で since 以降のキャラ発話（システムメッセージ除く）の件数を返す。"""
        with self.get_session() as session:
            from backend.repositories.sqlite.store import ChatMessage
            return (
                session.query(ChatMessage)
                .filter(
                    ChatMessage.session_id == session_id,
                    ChatMessage.role == "character",
                    (ChatMessage.is_system_message == None) | (ChatMessage.is_system_message == 0),  # noqa: E711
                    ChatMessage.created_at >= since,
                )
                .count()
            )

    def get_messages_for_character_on_date(
        self, character_name: str, date_start: datetime, date_end: datetime
    ) -> list:
        """chronicle 用: 指定日に対象キャラクターが参加したセッションのメッセージを時系列で返す。

        character_name が model_id の前半（`{char}@{preset}` の `{char}`）に含まれるセッションを対象とする。

        Args:
            character_name: キャラクター名。
            date_start: 対象日の開始 datetime（inclusive）。
            date_end: 対象日の終了 datetime（exclusive）。

        Returns:
            当日のメッセージ一覧（時系列昇順）。is_system_message=1 は除外。
        """
        with self.get_session() as session:
            from backend.repositories.sqlite.store import ChatMessage, ChatSession
            return (
                session.query(ChatMessage)
                .join(ChatSession, ChatMessage.session_id == ChatSession.id)
                .filter(
                    ChatSession.model_id.like(f"{character_name}@%"),
                    ChatMessage.created_at >= date_start,
                    ChatMessage.created_at < date_end,
                    (ChatMessage.is_system_message == None) | (ChatMessage.is_system_message == 0),  # noqa: E711
                )
                .order_by(ChatMessage.created_at.asc())
                .all()
            )

    def search_chat_messages_by_phrase(
        self, character_name: str, phrase: str, limit: int, newest: bool = False
    ) -> tuple[list, int]:
        """power_recall の言葉どおり検索: 本人の 1on1 で phrase を含むメッセージを返す。

        LIKE のワイルドカード（% _）は autoescape でリテラル扱いにする。
        newest=True なら最新側の limit 件を取る（返す並びはどちらも古い順）。

        Returns:
            (limit 件, 総ヒット件数)。is_system_message=1 は除外。
        """
        with self.get_session() as session:
            from backend.repositories.sqlite.store import ChatMessage, ChatSession
            q = (
                session.query(ChatMessage)
                .join(ChatSession, ChatMessage.session_id == ChatSession.id)
                .filter(
                    ChatSession.model_id.like(f"{character_name}@%"),
                    ChatMessage.content.contains(phrase, autoescape=True),
                    (ChatMessage.is_system_message == None) | (ChatMessage.is_system_message == 0),  # noqa: E711
                )
            )
            total = q.count()
            # JOIN 時は素の rowid が解決できないため、テーブル名で修飾した rowid を第2キーにする
            rowid = literal_column("chat_messages.rowid", Integer)
            order = (
                (ChatMessage.created_at.desc(), rowid.desc()) if newest
                else (ChatMessage.created_at.asc(), rowid.asc())
            )
            rows = q.order_by(*order).limit(limit).all()
            if newest:
                rows.reverse()
            return rows, total

    @staticmethod
    def unchronicled_message_filters(character_names: list[str] | None = None) -> list:
        """「未蒸留の 1on1 メッセージ」を選ぶ WHERE 条件を返す — 唯一の定義。

        Chronicle 実処理（``get_unchronicled_messages_for_character``）と計器
        ``chronicle_backlog``（``count_chronicle_backlog``）が同じ条件を共有するための
        共通部品。両者の条件がズレると「実処理が一生触らないレコードを滞留として
        数え続ける」永久誤検知になるため、条件を足すときは必ずここへ足すこと。

        呼び出し側は ``ChatMessage`` に ``ChatSession`` を JOIN 済みであること
        （キャラの紐付けが ``ChatSession.model_id`` にしか無いため）。

        Args:
            character_names: 対象キャラ名のリスト。None なら全キャラ（呼び出し側で
                対象を絞る前提）。空リストは「対象キャラなし」として常に偽を返す。

        Returns:
            SQLAlchemy 式のリスト（``.filter(*ret)`` で使う）。
        """
        from backend.repositories.sqlite.store import ChatMessage, ChatSession
        filters = [
            ChatMessage.chronicled_at == None,  # noqa: E711
            (ChatMessage.is_system_message == None) | (ChatMessage.is_system_message == 0),  # noqa: E711
        ]
        if character_names is None:
            return filters
        if not character_names:
            return [false()]
        filters.append(
            or_(*[ChatSession.model_id.like(f"{n}@%") for n in character_names])
        )
        return filters

    def get_unchronicled_messages_for_character(self, character_name: str) -> list:
        """chronicle 用: chronicled_at が NULL のメッセージを時系列で返す（スケジューラー用）。

        Args:
            character_name: キャラクター名。

        Returns:
            未処理メッセージ一覧（時系列昇順）。is_system_message=1 は除外。
        """
        with self.get_session() as session:
            from backend.repositories.sqlite.store import ChatMessage, ChatSession
            return (
                session.query(ChatMessage)
                .join(ChatSession, ChatMessage.session_id == ChatSession.id)
                .filter(*self.unchronicled_message_filters([character_name]))
                .order_by(ChatMessage.created_at.asc())
                .all()
            )

    def mark_messages_as_chronicled(self, message_ids: list[str]) -> None:
        """指定IDのメッセージの chronicled_at を現在日時にセットする。

        Args:
            message_ids: 処理済みにするメッセージ ID のリスト。
        """
        if not message_ids:
            return
        from datetime import datetime as dt
        now = dt.utcnow()
        with self.get_session() as session:
            from backend.repositories.sqlite.store import ChatMessage
            session.query(ChatMessage).filter(
                ChatMessage.id.in_(message_ids)
            ).update({"chronicled_at": now}, synchronize_session=False)
            session.commit()

    def list_undelivered_messages(self, session_id: str) -> list:
        """セッション内の預かり中（delivered_at IS NULL）メッセージを時系列で返す。

        availability が戻った際の配達（時間差注釈付きのまとめ渡し）に使う。
        """
        with self.get_session() as session:
            from backend.repositories.sqlite.store import ChatMessage
            return (
                session.query(ChatMessage)
                .filter(
                    ChatMessage.session_id == session_id,
                    ChatMessage.delivered_at.is_(None),
                )
                .order_by(ChatMessage.created_at.asc())
                .all()
            )

    def mark_messages_delivered(self, message_ids: list[str]) -> None:
        """預かり中メッセージを配達済みにし、chat.message 封筒を同時に作る。

        封筒の occurred_at は配達時刻（キャラの身に起きた瞬間）。送信時刻は
        中身（chat_messages.created_at）が持っているので封筒には複製しない。

        Args:
            message_ids: 配達するメッセージ ID のリスト。
        """
        if not message_ids:
            return
        with self.get_session() as session:
            from backend.repositories.sqlite.store import ChatMessage
            now = datetime.now()
            msgs = (
                session.query(ChatMessage)
                .filter(
                    ChatMessage.id.in_(message_ids),
                    ChatMessage.delivered_at.is_(None),
                )
                .all()
            )
            for msg in msgs:
                msg.delivered_at = now
                self._append_chat_message_envelope(session, msg, occurred_at=now)
            session.commit()

    def list_sessions_with_undelivered(self) -> list:
        """預かり中メッセージを持つセッション一覧を返す（配達スケジューラ用）。

        Returns:
            (ChatSession, 預かり件数, 最古の未配達 created_at) のタプルのリスト。
            最古時刻は生活カレンダー経路のチェック間隔格子（schedule.md §5）が
            「メッセージ到着後の最初のチェック点」を求めるのに使う。
        """
        with self.get_session() as session:
            from sqlalchemy import func
            from backend.repositories.sqlite.store import ChatMessage, ChatSession
            rows = (
                session.query(
                    ChatSession,
                    func.count(ChatMessage.id),
                    func.min(ChatMessage.created_at),
                )
                .join(ChatMessage, ChatMessage.session_id == ChatSession.id)
                .filter(ChatMessage.delivered_at.is_(None))
                .group_by(ChatSession.id)
                .all()
            )
            return rows

    def delete_chat_messages_from(
        self, session_id: str, message_id: str
    ) -> list[str] | None:
        """指定メッセージ以降（自身を含む）をすべて削除する。

        消えるユーザ発話を起点とする退避応答（chat_message_variants）も一緒に消す。
        発話が変わる／なくなる以上、それに対して引いた応答は無効なため。

        Returns:
            削除した chat_messages.id のリスト。指定メッセージがセッション内に
            なければ None。呼び出し側は LanceDB chat_turns の掃除にこのリストを使う。
        """
        with self.get_session() as session:
            from backend.repositories.sqlite.store import ChatMessage, ChatMessageVariant
            all_ids: list[str] = [
                row[0]
                for row in (
                    session.query(ChatMessage.id)
                    .filter(ChatMessage.session_id == session_id)
                    .order_by(*_message_order(ChatMessage))
                    .all()
                )
            ]
            if message_id not in all_ids:
                return None
            pivot_idx = all_ids.index(message_id)
            ids_to_delete = all_ids[pivot_idx:]
            session.query(ChatMessage).filter(
                ChatMessage.id.in_(ids_to_delete)
            ).delete(synchronize_session=False)
            session.query(ChatMessageVariant).filter(
                ChatMessageVariant.anchor_message_id.in_(ids_to_delete)
            ).delete(synchronize_session=False)
            self._delete_reactions_for_messages_in_session(session, ids_to_delete)
            # 封筒は削除せず retracted マーク（不可逆性の担保。データは残す）
            self._retract_timeline_events_in_session(
                session, "chat_messages", ids_to_delete
            )
            session.commit()
            return ids_to_delete

    # --- Chat Message Variants（1on1 レスポンスガチャ）---
    # docs/spec/chat_turn_variants.md。選ばれなかった応答は chat_messages から
    # 別テーブルへ行ごと移すので、chat_messages を読む既存経路からは一切見えない。

    def _append_chat_message_envelope(self, session, msg, occurred_at=None) -> None:
        """chat.message 封筒を1件積む（同一トランザクション内で呼ぶこと）。"""
        from backend.repositories.sqlite.store import ChatSession
        chat_session = session.get(ChatSession, msg.session_id)
        char_name = None
        if chat_session and chat_session.model_id:
            # model_id = "{char_name}@{preset_name}" からキャラ名を取り出す
            char_name = chat_session.model_id.rsplit("@", 1)[0]
        char_id = self._resolve_character_id_by_name_in_session(session, char_name or "")
        if not char_id:
            return
        self._append_timeline_event(
            session,
            character_id=char_id,
            event_type="chat.message",
            occurred_at=occurred_at,
            actor="user" if msg.role == "user" else "character",
            counterpart="user",
            origin="real",
            modality="face" if msg.face_to_face else "text",
            session_id=msg.session_id,
            source_table="chat_messages",
            source_id=msg.id,
        )

    @staticmethod
    def _copy_chat_message_columns(src, dst_cls):
        """src の列のうち dst_cls にもある列を名前で写した dst_cls インスタンスを返す。"""
        dst_cols = {c.name for c in dst_cls.__table__.columns}
        return dst_cls(**{
            c.name: getattr(src, c.name)
            for c in src.__table__.columns
            if c.name in dst_cols
        })

    def _archive_messages_in_session(self, session, anchor_message_id: str, msgs: list) -> None:
        """msgs を1つの退避グループとして chat_message_variants へ移す。封筒は retract。"""
        from backend.repositories.sqlite.store import ChatMessageVariant
        if not msgs:
            return
        group_id = str(uuid.uuid4())
        now = datetime.now()
        for m in msgs:
            v = self._copy_chat_message_columns(m, ChatMessageVariant)
            v.anchor_message_id = anchor_message_id
            v.variant_group_id = group_id
            v.archived_at = now
            session.add(v)
            session.delete(m)
        self._retract_timeline_events_in_session(
            session, "chat_messages", [m.id for m in msgs]
        )
        # リアクションは退避候補に持たせない（◀ ▶ で戻しても復活させない）。
        # 起点のユーザ発話にキャラが付けたリアクションも、退避する応答と同じターンの行為なので消す
        # （react の対象は最新のユーザ発話＝起点。退避は最新ターン限定）。
        self._delete_reactions_for_messages_in_session(session, [m.id for m in msgs])
        from backend.repositories.sqlite.store import ChatMessageReaction
        session.query(ChatMessageReaction).filter(
            ChatMessageReaction.message_id == anchor_message_id,
            ChatMessageReaction.reactor == "character",
        ).delete(synchronize_session=False)

    def _tail_after_anchor(self, session, session_id: str, anchor_message_id: str) -> list | None:
        """起点ユーザ発話より後の本線メッセージを返す。

        起点が本線の最新ユーザ発話でない（＝後ろにユーザ発話がある）なら None。
        レスポンスガチャは最新ターン限定のため。
        """
        from backend.repositories.sqlite.store import ChatMessage
        msgs = (
            session.query(ChatMessage)
            .filter(ChatMessage.session_id == session_id)
            .order_by(*_message_order(ChatMessage))
            .all()
        )
        idx = next((i for i, m in enumerate(msgs) if m.id == anchor_message_id), None)
        if idx is None or msgs[idx].role != "user":
            return None
        tail = msgs[idx + 1:]
        if any(m.role == "user" for m in tail):
            return None
        return tail

    def archive_chat_messages_as_variant(
        self, session_id: str, anchor_message_id: str
    ) -> list[str] | None:
        """最新ターンの応答（起点ユーザ発話より後の行）を退避グループとして移す。

        Returns:
            退避したメッセージ ID のリスト（LanceDB からの削除に使う）。
            起点が最新ユーザ発話でないなど退避できないときは None（呼び出し側は
            従来どおり物理削除に切り替える）。
        """
        with self.get_session() as session:
            tail = self._tail_after_anchor(session, session_id, anchor_message_id)
            if tail is None:
                return None
            archived_ids = [m.id for m in tail]
            self._archive_messages_in_session(session, anchor_message_id, tail)
            session.commit()
            return archived_ids

    def _variant_groups_in_session(
        self, session, session_id: str, anchor_message_id: str, tail: list
    ) -> list[tuple[str | None, list]]:
        """兄弟の応答グループを枝番号順に返す。本線にいるグループの group_id は None。

        並びは各グループ先頭行の created_at 昇順。復元しても created_at は元の値の
        ままなので、往復しても番号は変わらない。
        """
        from backend.repositories.sqlite.store import ChatMessageVariant
        rows = (
            session.query(ChatMessageVariant)
            .filter(
                ChatMessageVariant.session_id == session_id,
                ChatMessageVariant.anchor_message_id == anchor_message_id,
            )
            .order_by(ChatMessageVariant.created_at.asc())
            .all()
        )
        groups: dict[str | None, list] = {}
        for r in rows:
            groups.setdefault(r.variant_group_id, []).append(r)
        if tail:
            groups[None] = tail
        return sorted(
            groups.items(),
            key=lambda kv: kv[1][0].created_at or datetime.min,
        )

    def get_chat_variant_info(self, session_id: str, anchor_message_id: str) -> dict | None:
        """最新ターンの枝ナビ情報 `{"index": n, "count": m}` を返す（1 始まり）。

        起点が最新ユーザ発話でない・退避グループがないときは None。
        """
        with self.get_session() as session:
            tail = self._tail_after_anchor(session, session_id, anchor_message_id)
            if not tail:
                return None
            groups = self._variant_groups_in_session(
                session, session_id, anchor_message_id, tail
            )
            if len(groups) < 2:
                return None
            index = next(i for i, (gid, _) in enumerate(groups) if gid is None) + 1
            return {"index": index, "count": len(groups)}

    def activate_chat_variant(
        self, session_id: str, anchor_message_id: str, index: int
    ) -> tuple[list[str], list] | None:
        """最新ターンの応答を index 番目（1 始まり）の枝へ切り替える。

        本線にいる応答を退避し、選んだグループを同じ ID のまま chat_messages へ戻す。
        戻した行には新しい chat.message 封筒を積む（retract の取り消しはしない。
        「もう一度本線に戻った」という新しい事実として扱う — めぐりの不可逆性）。

        Returns:
            `(退避したID群, 復元した ChatMessage 群)`。起点が不正・index 範囲外なら None。
            すでに本線の枝を指定したときは `([], 現在の本線)`。
        """
        from backend.repositories.sqlite.store import ChatMessage
        with self.get_session() as session:
            tail = self._tail_after_anchor(session, session_id, anchor_message_id)
            if tail is None:
                return None
            groups = self._variant_groups_in_session(
                session, session_id, anchor_message_id, tail
            )
            if not 1 <= index <= len(groups):
                return None
            target_gid, target_rows = groups[index - 1]
            if target_gid is None:
                return [], tail
            archived_ids = [m.id for m in tail]
            self._archive_messages_in_session(session, anchor_message_id, tail)
            restored = []
            for v in target_rows:
                m = self._copy_chat_message_columns(v, ChatMessage)
                session.delete(v)
                session.add(m)
                if not m.is_system_message and m.delivered_at is not None:
                    self._append_chat_message_envelope(session, m)
                restored.append(m)
            session.commit()
            for m in restored:
                session.refresh(m)
            return archived_ids, restored

    # --- Chat Attachments ---

    def create_chat_attachment(
        self,
        attachment_id: str,
        session_id: str,
        mime_type: str,
        message_id: str | None = None,
        filename: str | None = None,
    ):
        """添付レコード（画像・音声・テキスト）を作成する。"""
        with self.get_session() as session:
            from backend.repositories.sqlite.store import ChatAttachment
            att = ChatAttachment(
                id=attachment_id,
                session_id=session_id,
                message_id=message_id,
                mime_type=mime_type,
                filename=filename,
            )
            session.add(att)
            session.commit()
            session.refresh(att)
            return att

    def get_chat_attachment(self, attachment_id: str):
        """添付IDでレコードを取得する。"""
        with self.get_session() as session:
            from backend.repositories.sqlite.store import ChatAttachment
            return session.get(ChatAttachment, attachment_id)

    def list_chat_attachments_by_session(self, session_id: str) -> list:
        """セッションに紐づく全添付レコードを返す。"""
        with self.get_session() as session:
            from backend.repositories.sqlite.store import ChatAttachment
            return (
                session.query(ChatAttachment)
                .filter(ChatAttachment.session_id == session_id)
                .all()
            )
