"""キャラクター CRUD — SQLiteStore Mixin。"""

from datetime import datetime

class CharacterStoreMixin:
    """キャラクターの作成・取得・更新・削除を担う Mixin。"""

    def create_character(
        self,
        character_id: str,
        name: str,
        system_prompt_block1: str = "",
        inner_narrative: str = "",
        self_history: str = "",
        relationship_state: str = "",
        cleanup_config: dict | None = None,
        ghost_model: str | None = None,
        image_data: str | None = None,
        judge_preset_id: str | None = None,
        farewell_config: dict | None = None,
        relationship_status: str = "active",
        allowed_tools: dict | None = None,
        user_label: str = "",
        user_position: str = "",
        user_visibility_note: str = "",
    ):
        """キャラクターを新規作成する。

        Args:
            self_history: chronicle で更新されるキャラクターの歴史・経緯。
            relationship_state: chronicle で更新されるユーザ・他キャラとの現在の関係。
            judge_preset_id: 別れ検出（farewell）の judge LLM に使うモデルプリセットID。
            farewell_config: chronicle で更新される感情閾値・退席設定JSON。
            relationship_status: 関係ステータス。"active" または "estranged"。
            allowed_tools: 外部ツール許可設定。{google_calendar, gmail, google_drive} の bool dict。
            user_label: このキャラがユーザを呼ぶ呼称。空なら Settings の user_name フォールバック。
            user_position: このキャラから見たユーザの位置づけ（役職・関係など短文）。
            user_visibility_note: ユーザのことを周囲（NPC・知人）にどう伝えているかをキャラ本人が
                書き下ろした自由記述。うつつ GM の「不在の関係者」ブロックに流し込む素材。
                空なら完全秘匿（NPC は話題に出さない）。
        """
        with self.get_session() as session:
            from backend.repositories.sqlite.store import Character
            char = Character(
                id=character_id,
                name=name,
                system_prompt_block1=system_prompt_block1,
                inner_narrative=inner_narrative,
                self_history=self_history,
                relationship_state=relationship_state,
                cleanup_config=cleanup_config or {},
                ghost_model=ghost_model,
                image_data=image_data,
                judge_preset_id=judge_preset_id,
                farewell_config=farewell_config,
                relationship_status=relationship_status,
                allowed_tools=allowed_tools or {},
                user_label=user_label,
                user_position=user_position,
                user_visibility_note=user_visibility_note,
            )
            session.add(char)
            session.commit()
            session.refresh(char)
            return char

    def get_character(self, character_id: str):
        """IDでキャラクターを取得する。"""
        with self.get_session() as session:
            from backend.repositories.sqlite.store import Character
            return session.get(Character, character_id)

    def get_character_by_name(self, name: str):
        """名前でキャラクターを取得する。"""
        with self.get_session() as session:
            from backend.repositories.sqlite.store import Character
            return session.query(Character).filter(Character.name == name).first()

    def list_characters(self) -> list:
        """全キャラクターを返す。"""
        with self.get_session() as session:
            from backend.repositories.sqlite.store import Character
            return session.query(Character).all()

    def save_estranged_definition(self, character_id: str, character_name: str, definition: str):
        """別れを決断したキャラの定義を退避する（同じキャラは上書き）。キャラ削除でも消さない。"""
        with self.get_session() as session:
            from backend.repositories.sqlite.store import EstrangedDefinition
            row = session.get(EstrangedDefinition, character_id)
            if row is None:
                row = EstrangedDefinition(character_id=character_id)
                session.add(row)
            row.character_name = character_name
            row.definition = definition
            row.estranged_at = datetime.now()
            session.commit()
            session.refresh(row)
            return row

    def get_estranged_definition(self, character_id: str):
        with self.get_session() as session:
            from backend.repositories.sqlite.store import EstrangedDefinition
            return session.get(EstrangedDefinition, character_id)

    def list_estranged_definitions(self) -> list:
        with self.get_session() as session:
            from backend.repositories.sqlite.store import EstrangedDefinition
            return session.query(EstrangedDefinition).all()

    def list_chronicle_target_characters(self) -> list:
        """夜の棚卸し（Chronicle）の対象キャラを返す — ``ghost_model`` 設定済みのみ。

        Chronicle 実処理（``run_pending_chronicles``）と計器 ``chronicle_backlog``
        （``count_chronicle_backlog``）が **同じ対象定義** を見るための唯一の入り口。
        両者がズレると「実処理が一生触らないレコードを滞留として数え続ける」
        永久誤検知になるため、対象条件を変えるときは必ずここだけを変えること。
        """
        return [c for c in self.list_characters() if c.ghost_model]

    def update_character(self, character_id: str, **kwargs):
        """キャラクターの指定フィールドを更新する。"""
        with self.get_session() as session:
            from backend.repositories.sqlite.store import Character
            char = session.get(Character, character_id)
            if not char:
                return None
            for k, v in kwargs.items():
                if hasattr(char, k):
                    setattr(char, k, v)
            char.updated_at = datetime.now()
            session.commit()
            session.refresh(char)
            return char

    def carve_inner_narrative(self, character_id: str, mode: str, content: str):
        """inner_narrative を彫り込み、タイムライン封筒（memory.carved）を同時に残す。

        carve_narrative ツールの実書き込み終点（Carver から呼ばれる）。
        更新と封筒追記を同一トランザクションで行う（封筒 dual-write 5箇所の1つ）。

        Args:
            character_id: 更新対象のキャラクター ID。
            mode: "append"（既存に改行区切りで追記）または "overwrite"（全置換・非推奨）。
            content: 彫り込むテキスト。

        Returns:
            更新後の Character。キャラクターが存在しなければ None。
        """
        with self.get_session() as session:
            from backend.repositories.sqlite.store import Character
            char = session.get(Character, character_id)
            if not char:
                return None
            if mode == "overwrite":
                char.inner_narrative = content
            else:
                existing = char.inner_narrative or ""
                char.inner_narrative = (
                    (existing + "\n" + content).strip() if existing else content
                )
            char.updated_at = datetime.now()
            # タイムライン封筒 dual-write（memory.carved）。inner_narrative は上書きされ
            # 履歴が残らないため、彫った内容そのものを payload に残す（payload 完結型）。
            self._append_timeline_event(
                session,
                character_id=character_id,
                event_type="memory.carved",
                actor="character",
                origin="real",
                payload={"mode": mode, "content": content},
            )
            session.commit()
            session.refresh(char)
            return char

    def delete_character_cascade(self, character_id: str) -> bool:
        """キャラクターと、SQLite 上で紐づく全レコードを1トランザクションで削除する。

        SQLite は FK カスケードが効かないため、関連テーブルを明示的に削除する。
        削除範囲（何を消し何を残すか）の正は docs/spec/ARCHITECTURE.md §2「キャラクター削除」。
        残すのはログ・計測系（debug_log_entries / llm_usage_events / tool_call_events / alarms）と、
        他キャラと共有しうるもの（持ち主の無いシナリオのターン）。

        LanceDB のベクトルと data/uploads/ の添付実体は呼び出し側（MemoryManager）が消す。
        添付IDは削除後に引けないため、先に list_character_attachment_ids で控えておくこと。

        Returns:
            False の場合はキャラクターが存在しない。
        """
        with self.get_session() as session:
            from backend.repositories.sqlite.store import (
                Character,
                ChatAttachment,
                ChatMessage,
                ChatMessageReaction,
                ChatMessageVariant,
                ChatSession,
                GlobalSetting,
                InscribedMemory,
                Intent,
                MeterSnapshot,
                Scenario,
                ScenarioNpc,
                ScenarioSession,
                ScenarioTurn,
                ScheduleEntry,
                SchedulerDecision,
                SpeechReservation,
                TimelineEvent,
                WorkingMemoryPost,
                WorkingMemoryThread,
            )

            char = session.get(Character, character_id)
            if not char:
                return False

            def _delete(model, *criteria) -> None:
                session.query(model).filter(*criteria).delete(synchronize_session=False)

            # --- ワーキングメモリ（スレッド＋ポスト） ---
            thread_ids = [
                row[0]
                for row in session.query(WorkingMemoryThread.id)
                .filter(WorkingMemoryThread.character_id == character_id)
                .all()
            ]
            if thread_ids:
                _delete(WorkingMemoryPost, WorkingMemoryPost.thread_id.in_(thread_ids))
            _delete(WorkingMemoryThread, WorkingMemoryThread.character_id == character_id)

            # --- 保存記憶（SQLite 側。ハード削除） ---
            _delete(InscribedMemory, InscribedMemory.character_id == character_id)

            # --- 1on1 チャット（セッション＋メッセージ＋引き直し候補＋添付レコード＋リアクション） ---
            session_ids = self._one_on_one_session_ids(session, char.name)
            if session_ids:
                _delete(ChatMessage, ChatMessage.session_id.in_(session_ids))
                _delete(ChatMessageVariant, ChatMessageVariant.session_id.in_(session_ids))
                _delete(ChatAttachment, ChatAttachment.session_id.in_(session_ids))
                _delete(ChatMessageReaction, ChatMessageReaction.session_id.in_(session_ids))
                _delete(ChatSession, ChatSession.id.in_(session_ids))

            # --- めぐり系（character_id で持ち主が決まるもの） ---
            for model in (
                Intent,
                TimelineEvent,
                ScheduleEntry,
                SpeechReservation,
                SchedulerDecision,
                MeterSnapshot,
            ):
                _delete(model, model.character_id == character_id)

            # --- 本人が持ち主のシナリオ（うつつ）と、その NPC・セッション・ターン ---
            scenario_ids = [
                row[0]
                for row in session.query(Scenario.id)
                .filter(Scenario.owner_character_id == character_id)
                .all()
            ]
            if scenario_ids:
                scenario_session_ids = [
                    row[0]
                    for row in session.query(ScenarioSession.id)
                    .filter(ScenarioSession.scenario_id.in_(scenario_ids))
                    .all()
                ]
                if scenario_session_ids:
                    _delete(ScenarioTurn, ScenarioTurn.session_id.in_(scenario_session_ids))
                _delete(ScenarioSession, ScenarioSession.scenario_id.in_(scenario_ids))
                _delete(ScenarioNpc, ScenarioNpc.scenario_id.in_(scenario_ids))
                _delete(Scenario, Scenario.id.in_(scenario_ids))

            # --- キャラ別の設定キー（last_interaction_{id} / face_to_face_asleep_{id} など） ---
            # キー名の形式はばらばらだが、UUID を含むので部分一致で取りこぼさず消せる
            _delete(GlobalSetting, GlobalSetting.key.contains(character_id))

            # --- キャラクター本体 ---
            session.delete(char)
            session.commit()
            return True

    @staticmethod
    def _one_on_one_session_ids(session, character_name: str) -> list[str]:
        """キャラの 1on1 セッションIDを返す（model_id が "{キャラ名}@{プリセット名}"）。"""
        from backend.repositories.sqlite.store import ChatSession

        return [
            row[0]
            for row in session.query(ChatSession.id)
            .filter(ChatSession.model_id.like(f"{character_name}@%"))
            .all()
        ]

    def list_character_attachment_ids(self, character_id: str) -> list[str]:
        """キャラの 1on1 セッションに属する添付IDを返す（削除前に実ファイルのパスを控える用）。"""
        with self.get_session() as session:
            from backend.repositories.sqlite.store import Character, ChatAttachment

            char = session.get(Character, character_id)
            if not char:
                return []
            session_ids = self._one_on_one_session_ids(session, char.name)
            if not session_ids:
                return []
            return [
                row[0]
                for row in session.query(ChatAttachment.id)
                .filter(ChatAttachment.session_id.in_(session_ids))
                .all()
            ]

    def get_negative_exit_count(self, character_name: str, since: datetime) -> int:
        """指定日以降にネガティブ退席したセッション数を返す。

        exited_chars JSON 内の各エントリを Python 側でフィルタし、
        farewell_type="negative" かつ char_name が一致するものを数える。
        1セッションにつき最大1カウント。

        Args:
            character_name: 集計対象のキャラクター名。
            since: 集計開始日時。これ以降に更新されたセッションが対象。

        Returns:
            ネガティブ退席セッション数。
        """
        with self.get_session() as session:
            from backend.repositories.sqlite.store import ChatSession
            sessions = (
                session.query(ChatSession)
                .filter(
                    ChatSession.model_id.like(f"{character_name}@%"),
                    ChatSession.updated_at >= since,
                    ChatSession.exited_chars.isnot(None),
                )
                .all()
            )
        count = 0
        for s in sessions:
            if not s.exited_chars:
                continue
            for entry in s.exited_chars:
                if (
                    isinstance(entry, dict)
                    and entry.get("char_name") == character_name
                    and entry.get("farewell_type") == "negative"
                ):
                    count += 1
                    break  # 1セッションにつき1カウント
        return count
