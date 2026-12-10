"""Scenario Chat の CRUD — SQLiteStore Mixin。

`scenario_chat` 機能で使う以下 4 テーブルへの永続化を担う:
  - scenarios         : シナリオテンプレート（タイトル・GM・世界観・NPCの定義先）
  - scenario_npcs     : テンプレートに紐づく NPC（軽量 Character）
  - scenario_sessions : テンプレから起動されたプレイインスタンス
  - scenario_turns    : 発話履歴（session_id に紐づく）

設計方針:
  - シナリオは何度でも遊べる「テンプレート」。
  - セッションはプレイ毎に起動される薄いインスタンスで、テンプレを参照する。
  - シナリオを「編集」してもプレイ中のセッションは影響を受けず、
    シナリオを「削除」するときは紐づくセッション・ターンも一括削除する。
  - NPC はシナリオ側で管理する。プレイ画面では追加・編集しない。
"""

import uuid
from datetime import datetime

from sqlalchemy import false


class ScenarioChatStoreMixin:
    """シナリオテンプレ・セッション・NPC・ターンの作成・取得・更新・削除を担う Mixin。"""

    # ────────────────────────────────────────────────────────────────────────
    #   Scenario Templates
    # ────────────────────────────────────────────────────────────────────────

    def create_scenario(
        self,
        scenario_id: str,
        title: str,
        scenario: str | None = None,
        intro: str | None = None,
        history_max_turns: int | None = None,
        custom_system_prompt: str | None = None,
        dice_pool_spec: dict | None = None,
        pc_slots: list[dict] | None = None,
        banner_data: str | None = None,
        owner_character_id: str | None = None,
        usual_config: dict | None = None,
    ):
        """シナリオテンプレートを新規作成する。

        場所・空気・語り口・テンポなどはすべて `scenario` テキストにまとめて記述する。
        intro はセッション開始時に固定ターンとして挿入される導入部（@キャラ: 記法）。
        custom_system_prompt はGMシステムプロンプトの完全カスタマイズ。
                         空かつ汎用シナリオなら、デフォルトテンプレートが自動設定される
                         （うつつには焼き込まない。理由は下の実装コメント）。
        dice_pool_spec は ensemble_pc エンジン時に毎ターン乱数生成する種別と本数の dict。
                         例: {"d6": 10, "d100": 5}。NULL なら engine 側既定値 {"d6": 10}。
        pc_slots は ensemble_pc エンジン時の PC枠定義。
                         [{"slot_id":"pc1","name":"アリス","description":"剣士。商家の出。...","image_data":"data:image/..."}]。
                         シナリオ側で人物像・知っていることを含めて記述する。
                         セッション開始時に各枠を「ユーザが演じる/AIキャラが演じる」と割り振る。
        banner_data はシナリオのバナー画像（base64 data URI）。一覧・編集画面の見栄え用。
        owner_character_id はうつつ（Usual Days）所有者キャラ ID。値ありなら、そのキャラの
                         「生活世界」専用シナリオとして汎用一覧から除外される。NULL=汎用シナリオ。
        usual_config はうつつ運用設定（有効化トグル・スロット時刻・時間グリッド等）の dict。
                         owner_character_id が NULL のときは未使用。

        旧 user_alias は廃止。ユーザPCも pc_slots の 1 枠として定義する
        （セッション開始時に player_type="user" を割り当てる）。

        GM の LLM プリセットはテンプレートには持たない（セッション単位で選択する）。
        """
        # custom_system_prompt が空なら、汎用シナリオにはデフォルトテンプレートのスナップショットを
        # 焼き込む（シナリオ編集画面の csp 欄に編集の起点を用意するため）。
        #
        # うつつ（owner_character_id 付き）には焼き込まない。うつつはキャラ編集画面から作られ、
        # csp の編集欄をどこにも持たないため、焼き込むと「UI から見えないのに作成時点のテンプレで
        # 凍結された GM プロンプト」が residue として残り、以後 DEFAULT_GM_SYSTEM_PROMPT_TEMPLATE を
        # どう改善してもうつつには永久に届かなくなる（2026-08-01 に はる・柊なお の両うつつが
        # 6/15 時点のテンプレで凍結していたのを発見）。NULL なら prompt_builder が実行時に
        # 最新のデフォルトを使う。
        if not custom_system_prompt and not owner_character_id:
            from backend.services.scenario_chat.prompt_builder import DEFAULT_GM_SYSTEM_PROMPT_TEMPLATE
            custom_system_prompt = DEFAULT_GM_SYSTEM_PROMPT_TEMPLATE

        with self.get_session() as session:
            from backend.repositories.sqlite.store import Scenario
            obj = Scenario(
                id=scenario_id,
                title=title,
                scenario=scenario,
                intro=intro,
                history_max_turns=history_max_turns,
                custom_system_prompt=custom_system_prompt,
                dice_pool_spec=dice_pool_spec,
                pc_slots=pc_slots,
                banner_data=banner_data,
                owner_character_id=owner_character_id,
                usual_config=usual_config,
            )
            session.add(obj)
            session.commit()
            session.refresh(obj)
            return obj

    def get_scenario(self, scenario_id: str):
        """ID でシナリオテンプレートを取得する。"""
        with self.get_session() as session:
            from backend.repositories.sqlite.store import Scenario
            return session.get(Scenario, scenario_id)

    def list_scenarios(self, limit: int = 100, include_usual: bool = False) -> list:
        """シナリオテンプレート一覧を更新日時の新しい順で返す。

        既定では汎用シナリオのみ（``owner_character_id IS NULL``）を返し、
        うつつ（Usual Days）専用シナリオは除外する。うつつ世界は「キャラ固有の生活世界」で
        汎用シナリオ一覧には並べない方針（1 キャラ 1 世界）。
        ``include_usual=True`` のときだけ、うつつ専用シナリオも含めて返す。
        """
        with self.get_session() as session:
            from backend.repositories.sqlite.store import Scenario
            query = session.query(Scenario)
            if not include_usual:
                query = query.filter(Scenario.owner_character_id.is_(None))
            return (
                query
                .order_by(Scenario.updated_at.desc())
                .limit(limit)
                .all()
            )

    def get_usual_scenario(self, owner_character_id: str):
        """指定キャラのうつつ（生活世界）シナリオを返す（無ければ None）。

        1 キャラ 1 世界の前提で、``owner_character_id`` 一致の最初の 1 件を返す。
        """
        with self.get_session() as session:
            from backend.repositories.sqlite.store import Scenario
            return (
                session.query(Scenario)
                .filter(Scenario.owner_character_id == owner_character_id)
                .order_by(Scenario.updated_at.desc())
                .first()
            )

    def list_usual_scenarios(self) -> list:
        """全うつつ（生活世界）シナリオを返す（``owner_character_id IS NOT NULL``）。

        スケジューラ（_usual_days_scheduler）が有効なうつつ世界を走査するために使う。
        """
        with self.get_session() as session:
            from backend.repositories.sqlite.store import Scenario
            return (
                session.query(Scenario)
                .filter(Scenario.owner_character_id.isnot(None))
                .order_by(Scenario.updated_at.desc())
                .all()
            )

    def update_scenario(self, scenario_id: str, **kwargs):
        """シナリオテンプレートを部分更新する。

        プレイ中のセッションは影響を受けない（セッションはテンプレを実行時 lookup するため、
        次の発話から新しいテンプレ内容が反映される）。
        """
        with self.get_session() as session:
            from backend.repositories.sqlite.store import Scenario
            obj = session.get(Scenario, scenario_id)
            if not obj:
                return None
            for k, v in kwargs.items():
                if hasattr(obj, k):
                    setattr(obj, k, v)
            obj.updated_at = datetime.now()
            session.commit()
            session.refresh(obj)
            return obj

    def duplicate_scenario(self, source_id: str, new_id: str, title: str):
        """シナリオテンプレートを NPC ごと複製する（1 トランザクション）。

        モデルごとにプロンプトを微調整した派生版を作る用途。複製するのはテンプレ定義
        （本文・GM プロンプト・PC 枠・ダイス・バナー）と NPC だけで、プレイセッション・
        ターンは複製しない。custom_system_prompt は元の値をそのまま写す
        （空なら空のまま。デフォルトテンプレの焼き込み直しはしない）。
        うつつ専用シナリオは「1 キャラ 1 世界」のため複製対象外（None を返す）。

        Returns:
            新しい Scenario。元が存在しない・うつつ専用なら None。
        """
        with self.get_session() as session:
            from backend.repositories.sqlite.store import Scenario, ScenarioNpc
            src = session.get(Scenario, source_id)
            if src is None or src.owner_character_id:
                return None
            obj = Scenario(
                id=new_id,
                title=title,
                scenario=src.scenario,
                intro=src.intro,
                history_max_turns=src.history_max_turns,
                custom_system_prompt=src.custom_system_prompt,
                dice_pool_spec=src.dice_pool_spec,
                pc_slots=src.pc_slots,
                banner_data=src.banner_data,
            )
            session.add(obj)
            npcs = (
                session.query(ScenarioNpc)
                .filter(ScenarioNpc.scenario_id == source_id)
                .order_by(ScenarioNpc.created_at.asc())
                .all()
            )
            for npc in npcs:
                session.add(ScenarioNpc(
                    id=str(uuid.uuid4()),
                    scenario_id=new_id,
                    name=npc.name,
                    description=npc.description,
                    image_data=npc.image_data,
                    bubble_color=npc.bubble_color,
                    # 作成順（＝一覧の並び）を元と揃える
                    created_at=npc.created_at,
                ))
            session.commit()
            session.refresh(obj)
            return obj

    def delete_scenario(self, scenario_id: str) -> bool:
        """シナリオテンプレートを削除する。紐づく NPC・セッション・ターンも全て削除する。

        Returns:
            削除成功なら True、テンプレートが存在しなければ False。
        """
        with self.get_session() as session:
            from backend.repositories.sqlite.store import (
                Scenario,
                ScenarioNpc,
                ScenarioSession,
                ScenarioTurn,
            )
            # 紐づくセッションのターンを一括削除
            session_ids = [
                row[0]
                for row in session.query(ScenarioSession.id)
                .filter(ScenarioSession.scenario_id == scenario_id)
                .all()
            ]
            if session_ids:
                session.query(ScenarioTurn).filter(
                    ScenarioTurn.session_id.in_(session_ids)
                ).delete(synchronize_session=False)
                session.query(ScenarioSession).filter(
                    ScenarioSession.scenario_id == scenario_id
                ).delete(synchronize_session=False)
            # NPC を削除
            session.query(ScenarioNpc).filter(
                ScenarioNpc.scenario_id == scenario_id
            ).delete(synchronize_session=False)
            obj = session.get(Scenario, scenario_id)
            if not obj:
                session.commit()
                return False
            session.delete(obj)
            session.commit()
            return True

    # ────────────────────────────────────────────────────────────────────────
    #   Scenario NPCs（テンプレートに紐づく）
    # ────────────────────────────────────────────────────────────────────────

    def create_scenario_npc(
        self,
        npc_id: str,
        scenario_id: str,
        name: str,
        description: str | None = None,
        image_data: str | None = None,
        bubble_color: int | None = None,
    ):
        """シナリオテンプレート内 NPC を作成する。

        Args:
            description: 人物像・口調・話し方を自由テキストで記述。
            image_data: アバター画像（base64 data URI 形式）。
            bubble_color: チャットバブルの配色スロット（0〜9）。None は自動配色。
        """
        with self.get_session() as session:
            from backend.repositories.sqlite.store import ScenarioNpc
            obj = ScenarioNpc(
                id=npc_id,
                scenario_id=scenario_id,
                name=name,
                description=description,
                image_data=image_data,
                bubble_color=bubble_color,
            )
            session.add(obj)
            session.commit()
            session.refresh(obj)
            return obj

    def get_scenario_npc(self, npc_id: str):
        """ID で NPC を取得する。"""
        with self.get_session() as session:
            from backend.repositories.sqlite.store import ScenarioNpc
            return session.get(ScenarioNpc, npc_id)

    def list_scenario_npcs(self, scenario_id: str) -> list:
        """シナリオテンプレートに紐づく NPC を作成順で返す。"""
        with self.get_session() as session:
            from backend.repositories.sqlite.store import ScenarioNpc
            return (
                session.query(ScenarioNpc)
                .filter(ScenarioNpc.scenario_id == scenario_id)
                .order_by(ScenarioNpc.created_at.asc())
                .all()
            )

    def update_scenario_npc(self, npc_id: str, **kwargs):
        """NPC のフィールドを更新する。"""
        with self.get_session() as session:
            from backend.repositories.sqlite.store import ScenarioNpc
            obj = session.get(ScenarioNpc, npc_id)
            if not obj:
                return None
            for k, v in kwargs.items():
                if hasattr(obj, k):
                    setattr(obj, k, v)
            session.commit()
            session.refresh(obj)
            return obj

    def delete_scenario_npc(self, npc_id: str) -> bool:
        """NPC を削除する。過去の発話履歴（scenario_turns.speaker_id）は残るが参照不能になる。"""
        with self.get_session() as session:
            from backend.repositories.sqlite.store import ScenarioNpc
            obj = session.get(ScenarioNpc, npc_id)
            if not obj:
                return False
            session.delete(obj)
            session.commit()
            return True

    # ────────────────────────────────────────────────────────────────────────
    #   Scenario Sessions（プレイインスタンス）
    # ────────────────────────────────────────────────────────────────────────

    def create_scenario_session(
        self,
        session_id: str,
        scenario_id: str,
        title: str,
        gm_preset_id: str,
        synopsis_preset_id: str,
        engine_type: str = "ensemble",
        pc_assignments: list[dict] | None = None,
    ):
        """シナリオから新しいプレイセッションを起動する。

        Args:
            session_id: セッション UUID。
            scenario_id: 紐づくシナリオテンプレート ID。
            title: 起動時のセッションタイトル（通常はテンプレ title をコピー）。
            gm_preset_id: このセッションで使う GM の LLM プリセット ID。
                          後から `update_scenario_session(gm_preset_id=...)` で変更可。
            synopsis_preset_id: あらすじ蒸留専用の LLM プリセット ID。
                                レートリミット節約用に GM とは別モデルを選べる。
                                通常 GM と同じプリセットを指定すれば従来挙動と同じ。
            engine_type: "ensemble"（GMのみ）または "ensemble_pc"（GM+PC配役）。
            pc_assignments: ensemble_pc 専用。スロット割当てリスト。
                            [{"slot_id":"pc1","player_type":"user"|"character",
                              "character_id":"...","preset_id":"..."}]。
                            player_type="user" はそのスロットをユーザが演じる（character_id/preset_id 不要）。
                            player_type="character" は Chotgor キャラが演じる（character_id 必須）。
                            ensemble エンジン時は NULL/省略。
        """
        with self.get_session() as session:
            from backend.repositories.sqlite.store import ScenarioSession
            obj = ScenarioSession(
                id=session_id,
                scenario_id=scenario_id,
                title=title,
                gm_preset_id=gm_preset_id,
                synopsis_preset_id=synopsis_preset_id,
                engine_type=engine_type,
                status="active",
                pc_assignments=pc_assignments,
            )
            session.add(obj)
            session.commit()
            session.refresh(obj)
            return obj

    def get_scenario_session(self, session_id: str):
        """ID でプレイセッションを取得する。"""
        with self.get_session() as session:
            from backend.repositories.sqlite.store import ScenarioSession
            return session.get(ScenarioSession, session_id)

    def list_scenario_sessions(self, limit: int = 100, include_usual: bool = False) -> list:
        """プレイセッション一覧を更新日時の新しい順で返す。

        既定では うつつ（engine_type="usual_days"）の無人セッションを除外する。
        うつつは「キャラ固有の生活世界」で通常のシナリオ一覧には並べない方針
        （生ログは /ui/logs でのみ覗ける）。``include_usual=True`` で含める。
        """
        with self.get_session() as session:
            from backend.repositories.sqlite.store import ScenarioSession
            query = session.query(ScenarioSession)
            if not include_usual:
                query = query.filter(ScenarioSession.engine_type != "usual_days")
            return (
                query
                .order_by(ScenarioSession.updated_at.desc())
                .limit(limit)
                .all()
            )

    def update_scenario_turn(self, turn_id: str, **kwargs):
        """発話ターンのフィールド（content / raw_response 等）を部分更新する。

        うつつの [SCENE_CLOSE] マーカーを表示用 content から取り除くなど、保存後の
        ターン本文を整える用途で使う。存在しなければ None を返す。
        """
        with self.get_session() as session:
            from backend.repositories.sqlite.store import ScenarioTurn
            obj = session.get(ScenarioTurn, turn_id)
            if not obj:
                return None
            for k, v in kwargs.items():
                if hasattr(obj, k):
                    setattr(obj, k, v)
            session.commit()
            session.refresh(obj)
            return obj

    def list_scenario_sessions_by_scenario(self, scenario_id: str) -> list:
        """指定シナリオから起動された全プレイセッションを返す。"""
        with self.get_session() as session:
            from backend.repositories.sqlite.store import ScenarioSession
            return (
                session.query(ScenarioSession)
                .filter(ScenarioSession.scenario_id == scenario_id)
                .order_by(ScenarioSession.updated_at.desc())
                .all()
            )

    def get_scenario_session_titles_by_ids(
        self, session_ids: list[str]
    ) -> dict[str, str]:
        """複数の session_id に対応するタイトルを IN 句で一括取得して返す。

        ログ一覧の見出し統一（セッション名+プリセット表示）で利用する。
        該当が無い ID はキー自体を返さない。

        Args:
            session_ids: scenario_sessions.id のリスト。

        Returns:
            {session_id: title} の辞書。
        """
        if not session_ids:
            return {}
        with self.get_session() as session:
            from backend.repositories.sqlite.store import ScenarioSession
            rows = (
                session.query(ScenarioSession.id, ScenarioSession.title)
                .filter(ScenarioSession.id.in_(session_ids))
                .all()
            )
            return {sid: title for sid, title in rows}

    def update_scenario_session(self, session_id: str, **kwargs):
        """プレイセッションのフィールド（title / status 等）を更新する。"""
        with self.get_session() as session:
            from backend.repositories.sqlite.store import ScenarioSession
            obj = session.get(ScenarioSession, session_id)
            if not obj:
                return None
            for k, v in kwargs.items():
                if hasattr(obj, k):
                    setattr(obj, k, v)
            obj.updated_at = datetime.now()
            session.commit()
            session.refresh(obj)
            return obj

    def get_scenario_session_synopsis(self, session_id: str) -> dict | None:
        """セッションのあらすじ（auto / manual / last_turn_index）を取得する。

        Returns:
            セッションが存在すれば dict、存在しなければ None。
            dict は {"auto": str, "manual": str, "last_turn_index": int} の形。
        """
        with self.get_session() as session:
            from backend.repositories.sqlite.store import ScenarioSession
            obj = session.get(ScenarioSession, session_id)
            if not obj:
                return None
            return {
                "auto": obj.synopsis_auto or "",
                "manual": obj.synopsis_manual or "",
                "last_turn_index": int(obj.synopsis_last_turn_index)
                if obj.synopsis_last_turn_index is not None
                else -1,
            }

    def update_scenario_session_synopsis(
        self,
        session_id: str,
        *,
        auto: str | None = None,
        manual: str | None = None,
        last_turn_index: int | None = None,
    ) -> dict | None:
        """セッションのあらすじを部分更新する。

        引数で None を渡したフィールドは触らない。auto を None にすれば
        ユーザが手編集した auto を保護できる（自動追記フローでは last_turn_index 更新と同時に
        auto に新規要約を「追記済みの結果」として渡すこと）。

        Returns:
            更新後のあらすじ dict（get と同じ形）。セッション未存在は None。
        """
        with self.get_session() as session:
            from backend.repositories.sqlite.store import ScenarioSession
            obj = session.get(ScenarioSession, session_id)
            if not obj:
                return None
            if auto is not None:
                obj.synopsis_auto = auto
            if manual is not None:
                obj.synopsis_manual = manual
            if last_turn_index is not None:
                obj.synopsis_last_turn_index = int(last_turn_index)
            obj.updated_at = datetime.now()
            session.commit()
            session.refresh(obj)
            return {
                "auto": obj.synopsis_auto or "",
                "manual": obj.synopsis_manual or "",
                "last_turn_index": int(obj.synopsis_last_turn_index)
                if obj.synopsis_last_turn_index is not None
                else -1,
            }

    def delete_scenario_session(self, session_id: str) -> bool:
        """プレイセッションを削除する。ターンも一括削除する。

        テンプレ（scenarios）には影響しない。
        """
        with self.get_session() as session:
            from backend.repositories.sqlite.store import ScenarioSession, ScenarioTurn
            # 封筒は削除せず retracted マーク（セッションごと消しても存在記録は残す）
            turn_ids = [
                row[0]
                for row in session.query(ScenarioTurn.id)
                .filter(ScenarioTurn.session_id == session_id)
                .all()
            ]
            self._retract_timeline_events_in_session(
                session, "scenario_turns", turn_ids
            )
            session.query(ScenarioTurn).filter(ScenarioTurn.session_id == session_id).delete()
            obj = session.get(ScenarioSession, session_id)
            if not obj:
                session.commit()
                return False
            session.delete(obj)
            session.commit()
            return True

    # ────────────────────────────────────────────────────────────────────────
    #   Scenario Turns（プレイインスタンスに紐づく発話履歴）
    # ────────────────────────────────────────────────────────────────────────

    def create_scenario_turn(
        self,
        turn_id: str,
        session_id: str,
        turn_index: int,
        speaker_type: str,
        speaker_name: str,
        content: str,
        speaker_id: str | None = None,
        raw_response: str | None = None,
        log_request_id: str | None = None,
        anticipation: str | None = None,
        reasoning: str | None = None,
    ):
        """発話ターンを作成する。

        Args:
            turn_id: ターン UUID。
            session_id: 所属プレイセッション ID。
            turn_index: セッション内の連番（0 始まり）。
            speaker_type: "user" | "narrator" | "npc" | "character"。
            speaker_name: 表示・履歴整形用のスナップショット名。
            content: 発話本文。
            speaker_id: npc 種別なら scenario_npcs.id、character 種別なら characters.id。
                        user / narrator / 未知 NPC は NULL。
            raw_response: GM の単一呼出で得たターン全体の生出力（デバッグ用）。
            log_request_id: debug_log_entries.request_id との紐付け。再生成時に引き継ぐ。
            reasoning: 想起記憶・WM スレッド・思考（スケッチ）の連結テキスト。
                GM レスポンスでは先頭ターンにだけ渡す（バブル列の頭に 1 つ出すため）。
        """
        from backend.lib.log_context import (
            current_branch_point_index,
            current_generation_id,
        )

        with self.get_session() as session:
            from backend.repositories.sqlite.store import ScenarioTurn
            # 枝情報は scenario stream のエントリポイントが ContextVar へ積む。
            # 1 リクエストで保存した全ターン（ユーザ発話含む）が 1 つの枝になる。
            # ユーザ発話を枝から外すと、枝を戻したときにユーザ発話だけが
            # 非活性のまま取り残されるため、同じ generation に入れる。
            # intro（stream 外）は ContextVar 未設定なので None のまま＝枝を持たない。
            gen_id = current_generation_id.get()
            obj = ScenarioTurn(
                id=turn_id,
                session_id=session_id,
                turn_index=turn_index,
                speaker_type=speaker_type,
                speaker_id=speaker_id,
                speaker_name=speaker_name,
                content=content,
                raw_response=raw_response,
                log_request_id=log_request_id,
                anticipation=anticipation or None,
                reasoning=reasoning or None,
                is_active=1,
                generation_id=gen_id,
                branch_point_index=(
                    current_branch_point_index.get() if gen_id else -1
                ),
            )
            session.add(obj)
            self._append_scene_turn_envelopes(session, obj)
            session.commit()
            session.refresh(obj)
            return obj

    def _append_scene_turn_envelopes(self, session, turn) -> None:
        """`scene.turn` 封筒を dual-write する（同一トランザクション）。

        「誰のタイムラインか」はシーンに参加しているキャラクター:
          - うつつ（usual_days）: 世界の所有者キャラ（origin="usual"）
          - 通常シナリオ: pc_assignments の character 配役全員（origin="interlude"）
        参加キャラが1人もいないシーン（ユーザとNPCだけ）は封筒を作らない。

        ターン生成時と、枝の再活性化時（`activate_scenario_generation`）の双方から呼ぶ。
        封筒は追記型なので、再活性化では retracted を戻さず新しい封筒を積む
        （「なかったことが再びあったことになる」不可逆性の破れを避けるため）。

        Args:
            session: 呼び出し元が開いている SQLAlchemy Session。
            turn: 対象の ScenarioTurn（未 flush でも属性が埋まっていればよい）。
        """
        from backend.repositories.sqlite.store import Scenario, ScenarioSession

        sess = session.get(ScenarioSession, turn.session_id)
        if sess is None:
            return
        is_usual = sess.engine_type == "usual_days"
        origin = "usual" if is_usual else "interlude"
        participant_ids: list[str] = []
        if is_usual:
            scenario = session.get(Scenario, sess.scenario_id)
            if scenario is not None and scenario.owner_character_id:
                participant_ids = [scenario.owner_character_id]
        else:
            for a in (sess.pc_assignments or []):
                if (
                    isinstance(a, dict)
                    and a.get("player_type") == "character"
                    and a.get("character_id")
                ):
                    participant_ids.append(str(a["character_id"]))
        for char_id in participant_ids:
            # actor はタイムライン所有者から見た話者。自分の発話は "character"、
            # 他キャラPCはこの世界では場の登場人物なので npc:<名前> に丸める。
            if turn.speaker_type == "character" and turn.speaker_id == char_id:
                actor = "character"
            elif turn.speaker_type == "user":
                actor = "user"
            elif turn.speaker_type == "narrator":
                actor = "narrator"
            else:
                actor = f"npc:{turn.speaker_name}"
            self._append_timeline_event(
                session,
                character_id=char_id,
                event_type="scene.turn",
                actor=actor,
                origin=origin,
                session_id=turn.session_id,
                source_table="scenario_turns",
                source_id=turn.id,
            )

    def list_scenario_turns(
        self,
        session_id: str,
        limit: int | None = None,
        before_index: int | None = None,
    ) -> list:
        """セッション内の本線ターンを turn_index 昇順で返す。

        選ばれなかった枝（`is_active=0`）は除外する。履歴を読む経路は
        ほぼ全てこのメソッド経由なので、ここのフィルタ 1 つで
        prompt_builder / synopsis / chronicle / usual_days から枝が見えなくなる。

        `turn_index` は非活性行も含めた max+1 で採番されるため、枝の増減で
        番号は飛ぶ。ただし親は必ず子より先に採番されるので、活性行を
        turn_index 昇順に並べれば常に正しい会話順になる。

        Args:
            session_id: 対象セッション ID。
            limit: 指定すると**末尾から**この件数だけ返す（UI の直近ウィンドウ用）。
                省略時は全件。プロンプト構築・蒸留など履歴の意味を扱う経路は
                独自に上限を持つので、常に省略して全件を受け取ること。
            before_index: 指定すると `turn_index` がこの値より小さい行だけを対象にする
                （遡り読み込み用）。`limit` と併用して「その手前の直近 N 件」を取る。

        Returns:
            turn_index 昇順の ScenarioTurn リスト（ウィンドウ指定時もその中で昇順）。
        """
        with self.get_session() as session:
            from backend.repositories.sqlite.store import ScenarioTurn
            query = session.query(ScenarioTurn).filter(
                ScenarioTurn.session_id == session_id,
                ScenarioTurn.is_active == 1,
            )
            if before_index is not None:
                query = query.filter(ScenarioTurn.turn_index < before_index)
            if limit is None:
                return query.order_by(
                    ScenarioTurn.turn_index.asc(), ScenarioTurn.created_at.asc()
                ).all()
            # 末尾 limit 件を取るため降順で切り出し、呼び出し側へ返す前に昇順へ戻す。
            rows = (
                query.order_by(
                    ScenarioTurn.turn_index.desc(), ScenarioTurn.created_at.desc()
                )
                .limit(limit)
                .all()
            )
            rows.reverse()
            return rows

    def list_scenario_generation_variants(self, session_id: str) -> dict:
        """セッション内の枝（generation）の兄弟関係を返す。

        兄弟枝 = 同一 `branch_point_index` を持つ generation 群。
        フロントの枝ナビ（◀ 2/3 ▶）が追加リクエストなしで描けるよう、
        ターン一覧のシリアライズ時に埋め込む用途で使う。

        Returns:
            {generation_id: {"index": 1始まりの枝番号, "count": 兄弟数,
                             "siblings": 枝番号順の generation_id リスト}} の辞書。
            兄弟が1つしかない generation も含む（count=1）。
            `siblings` はフロントの ◀ ▶ が「どの枝へ切り替えるか」を引くために返す。
        """
        with self.get_session() as session:
            from backend.repositories.sqlite.store import ScenarioTurn
            rows = (
                session.query(
                    ScenarioTurn.generation_id,
                    ScenarioTurn.branch_point_index,
                    ScenarioTurn.turn_index,
                )
                .filter(
                    ScenarioTurn.session_id == session_id,
                    ScenarioTurn.generation_id.isnot(None),
                )
                .order_by(ScenarioTurn.turn_index.asc())
                .all()
            )
            # generation ごとに「分岐点」と「先頭 turn_index（枝の生成順）」を畳む
            gen_info: dict[str, tuple[int, int]] = {}
            for gen_id, branch_idx, turn_idx in rows:
                if gen_id not in gen_info:
                    gen_info[gen_id] = (int(branch_idx), int(turn_idx))
            # 分岐点ごとにグループ化し、生成順（先頭 turn_index 昇順）で採番する
            by_branch: dict[int, list[tuple[int, str]]] = {}
            for gen_id, (branch_idx, first_turn_idx) in gen_info.items():
                by_branch.setdefault(branch_idx, []).append((first_turn_idx, gen_id))
            result: dict[str, dict] = {}
            for siblings in by_branch.values():
                siblings.sort()
                ordered = [gen_id for _, gen_id in siblings]
                for i, gen_id in enumerate(ordered):
                    result[gen_id] = {
                        "index": i + 1,
                        "count": len(ordered),
                        "siblings": ordered,
                    }
            return result

    @staticmethod
    def unchronicled_usual_turn_filters(character_ids: list[str] | None = None) -> list:
        """「未蒸留のうつつターン」を選ぶ WHERE 条件を返す — 唯一の定義。

        Chronicle 実処理（``get_unchronicled_usual_turns_for_character``）と計器
        ``chronicle_backlog``（``count_chronicle_backlog``）が同じ条件を共有するための
        共通部品。ChatMessage 側の ``unchronicled_message_filters`` のうつつ版。
        ``is_active=0``（再生成で落ちた枝）は実処理が読まないので滞留にも数えない
        — この非対称が誤検知の温床なので、条件を足すときは必ずここへ足すこと。

        呼び出し側は ``ScenarioTurn`` に ``ScenarioSession`` と ``Scenario`` を
        JOIN 済みであること。

        Args:
            character_ids: 対象キャラの UUID リスト（うつつシナリオの
                ``owner_character_id``）。None なら全キャラ、空リストは常に偽。

        Returns:
            SQLAlchemy 式のリスト（``.filter(*ret)`` で使う）。
        """
        from backend.repositories.sqlite.store import (
            Scenario, ScenarioSession, ScenarioTurn,
        )
        filters = [
            ScenarioSession.engine_type == "usual_days",
            ScenarioTurn.chronicled_at == None,  # noqa: E711
            ScenarioTurn.is_active == 1,
        ]
        if character_ids is None:
            return filters
        if not character_ids:
            return [false()]
        filters.append(Scenario.owner_character_id.in_(character_ids))
        return filters

    def get_unchronicled_usual_turns_for_character(self, character_id: str) -> list:
        """chronicle 用: 対象キャラのうつつ世界の未処理ターンを時系列で返す（スケジューラ用）。

        ``owner_character_id`` 一致のうつつシナリオ → ``engine_type="usual_days"`` セッション群の
        ScenarioTurn のうち ``chronicled_at IS NULL`` を ``created_at`` 昇順で返す。
        ChatMessage 側の ``get_unchronicled_messages_for_character`` のうつつ版に相当する。
        うつつ世界を持たないキャラは空リストになる。

        Args:
            character_id: キャラクターの UUID（うつつシナリオの owner_character_id）。

        Returns:
            未処理ターン一覧（時系列昇順）。
        """
        with self.get_session() as session:
            from backend.repositories.sqlite.store import (
                Scenario, ScenarioSession, ScenarioTurn,
            )
            return (
                session.query(ScenarioTurn)
                .join(ScenarioSession, ScenarioTurn.session_id == ScenarioSession.id)
                .join(Scenario, ScenarioSession.scenario_id == Scenario.id)
                .filter(*self.unchronicled_usual_turn_filters([character_id]))
                .order_by(ScenarioTurn.created_at.asc())
                .all()
            )

    def get_usual_turns_for_character_on_date(
        self, character_id: str, date_start: datetime, date_end: datetime
    ) -> list:
        """chronicle 用（target_date 経路）: 指定日のうつつターンを時系列で返す。

        ``get_messages_for_character_on_date`` のうつつ版。``chronicled_at`` の有無に
        関わらず ``created_at`` が指定日の範囲内のターンを返す（再蒸留を許す）。
        選ばれなかった枝（``is_active=0``）は含めない。

        Args:
            character_id: キャラクターの UUID（うつつシナリオの owner_character_id）。
            date_start: 対象日の開始 datetime（inclusive）。
            date_end: 対象日の終了 datetime（exclusive）。

        Returns:
            当日のうつつターン一覧（時系列昇順）。
        """
        with self.get_session() as session:
            from backend.repositories.sqlite.store import (
                Scenario, ScenarioSession, ScenarioTurn,
            )
            return (
                session.query(ScenarioTurn)
                .join(ScenarioSession, ScenarioTurn.session_id == ScenarioSession.id)
                .join(Scenario, ScenarioSession.scenario_id == Scenario.id)
                .filter(
                    Scenario.owner_character_id == character_id,
                    ScenarioSession.engine_type == "usual_days",
                    ScenarioTurn.is_active == 1,
                    ScenarioTurn.created_at >= date_start,
                    ScenarioTurn.created_at < date_end,
                )
                .order_by(ScenarioTurn.created_at.asc())
                .all()
            )

    def list_trpg_session_ids_by_character(self) -> dict[str, list[str]]:
        """全 ensemble_pc セッションを 1 回だけスキャンして
        ``{character_id: [session_id, ...]}`` の辞書を返す（バッチ用）。

        ``run_pending_chronicles`` のように全キャラに対して順に
        ``get_unchronicled_trpg_turns_for_character`` を呼ぶ経路では、その都度
        全 ensemble_pc セッションを Python 側で走査することになりキャラ数 ×
        セッション数の二次オーダーで重くなる（findings #13）。バッチ頭でこの
        メソッドを 1 回呼べば 1 スキャンで済み、結果を ``prefetched_session_ids``
        引数として各キャラ呼び出しに渡すことでネスト走査を回避できる。

        Returns:
            ``{character_id: [session_id, ...]}``。値リストの順序はクエリ返却順。
            該当しないキャラはキーが存在しない（呼び出し側は ``.get(char_id, [])`` で扱う）。
        """
        from backend.repositories.sqlite.store import ScenarioSession
        with self.get_session() as session:
            sessions = (
                session.query(ScenarioSession)
                .filter(ScenarioSession.engine_type == "ensemble_pc")
                .all()
            )
            result: dict[str, list[str]] = {}
            for s in sessions:
                seen_in_session: set[str] = set()
                for a in (s.pc_assignments or []):
                    if not (isinstance(a, dict) and a.get("player_type") == "character"):
                        continue
                    cid = a.get("character_id")
                    if not cid or cid in seen_in_session:
                        continue
                    seen_in_session.add(cid)
                    result.setdefault(cid, []).append(s.id)
            return result

    def _matching_ensemble_pc_session_ids(self, session, character_id: str) -> list[str]:
        """対象キャラが PC として参加している ``ensemble_pc`` セッションの ID 集合を返す。

        ``pc_assignments`` は JSON 列のため SQL では中身を直接フィルタできない。
        該当 engine_type のセッションを全件ロードして Python 側で
        ``player_type == "character"`` かつ ``character_id`` 一致のスロットを持つ
        セッションだけ拾う。``get_unchronicled_trpg_turns_for_character`` と
        ``get_trpg_turns_for_character_on_date`` の共通前処理。

        Args:
            session: 現在の SQLAlchemy セッション（呼び出し側の context 内で使う）。
            character_id: キャラクターの UUID。

        Returns:
            条件にマッチしたセッション ID のリスト。順序は session.query の返却順。
        """
        from backend.repositories.sqlite.store import ScenarioSession
        sessions = (
            session.query(ScenarioSession)
            .filter(ScenarioSession.engine_type == "ensemble_pc")
            .all()
        )
        matching: list[str] = []
        for s in sessions:
            for a in (s.pc_assignments or []):
                if (
                    isinstance(a, dict)
                    and a.get("player_type") == "character"
                    and a.get("character_id") == character_id
                ):
                    matching.append(s.id)
                    break
        return matching

    def _fetch_trpg_turns_with_title(
        self, session, session_ids: list[str], extra_filters: list
    ) -> list:
        """指定セッション ID 群の ScenarioTurn を Scenario.title と JOIN して取得し、
        ターン ORM に ``scenario_title`` 動的属性を貼り付けて返す共通処理。

        ``get_unchronicled_trpg_turns_for_character`` / ``get_trpg_turns_for_character_on_date``
        の共通取得部。呼び出し側は ``extra_filters`` でターン側の追加 WHERE 条件
        （chronicled_at IS NULL や created_at 範囲）を渡す。

        Args:
            session: 現在の SQLAlchemy セッション。
            session_ids: 取得対象の ScenarioSession ID 群。
            extra_filters: ScenarioTurn 側に AND 結合する SQLAlchemy 式のリスト。

        Returns:
            時系列昇順の活性ターン（``is_active=1``）のリスト。各要素は ``scenario_title``
            動的属性付きで、session から expunge 済み。
        """
        from backend.repositories.sqlite.store import (
            Scenario, ScenarioSession, ScenarioTurn,
        )
        rows = (
            session.query(ScenarioTurn, Scenario.title)
            .join(ScenarioSession, ScenarioTurn.session_id == ScenarioSession.id)
            .join(Scenario, ScenarioSession.scenario_id == Scenario.id)
            .filter(
                ScenarioTurn.session_id.in_(session_ids),
                # 選ばれなかった枝（ガチャの落選・巻き戻し）は本人の体験ではない。
                # list_scenario_turns と同じく、棚卸し経路にも流さない。
                ScenarioTurn.is_active == 1,
                *extra_filters,
            )
            .order_by(ScenarioTurn.created_at.asc())
            .all()
        )
        result: list = []
        for turn, title in rows:
            turn.scenario_title = title or ""
            result.append(turn)
        session.expunge_all()
        return result

    def get_unchronicled_trpg_turns_for_character(
        self,
        character_id: str,
        prefetched_session_ids: list[str] | None = None,
    ) -> list:
        """chronicle 用: 対象キャラが TRPG (engine_type="ensemble_pc") の PC として参加した
        セッションの未処理ターンを、シナリオタイトル付きで時系列に返す。

        対象セッションの抽出条件:
          - ``engine_type == "ensemble_pc"``
          - ``pc_assignments`` に ``player_type == "character"`` かつ ``character_id`` 一致の
            スロットが含まれる

        セッション抽出と turn 取得は共通ヘルパ
        ``_matching_ensemble_pc_session_ids`` / ``_fetch_trpg_turns_with_title``
        に集約している。本メソッドは「未処理 (chronicled_at IS NULL)」の filter だけ提供する。

        Args:
            character_id: キャラクターの UUID。
            prefetched_session_ids: バッチ呼び出し時の最適化用。あらかじめ
                ``list_trpg_session_ids_by_character`` で取得した該当キャラの
                session_id リストを渡すと、内部の全 ensemble_pc セッションスキャンを
                スキップする（findings #13）。

        Returns:
            未処理 TRPG ターンのリスト（時系列昇順）。各要素には ``scenario_title``
            属性が付いている。
        """
        from backend.repositories.sqlite.store import ScenarioTurn
        with self.get_session() as session:
            if prefetched_session_ids is None:
                matching_session_ids = self._matching_ensemble_pc_session_ids(session, character_id)
            else:
                matching_session_ids = prefetched_session_ids
            if not matching_session_ids:
                return []
            return self._fetch_trpg_turns_with_title(
                session,
                matching_session_ids,
                [ScenarioTurn.chronicled_at == None],  # noqa: E711
            )

    def get_trpg_turns_for_character_on_date(
        self,
        character_id: str,
        date_start: datetime,
        date_end: datetime,
        prefetched_session_ids: list[str] | None = None,
    ) -> list:
        """chronicle 用 (target_date 経路): 対象キャラが PC 参加した TRPG セッションの
        指定日ターンをシナリオタイトル付きで時系列に返す。

        ``get_unchronicled_trpg_turns_for_character`` の target_date 版。
        ``chronicled_at`` の有無に関わらず ``created_at`` が指定日範囲のターンを返す
        （再蒸留を許す）。

        Args:
            character_id: キャラクターの UUID。
            date_start: 対象日の開始 datetime (inclusive)。
            date_end: 対象日の終了 datetime (exclusive)。
            prefetched_session_ids: バッチ呼び出し時の最適化用。事前計算済みの
                該当 session_id 群を渡すと、内部の全 ensemble_pc セッションスキャンを
                スキップする（findings #13）。

        Returns:
            当日の TRPG ターン一覧（時系列昇順）。各要素には ``scenario_title``
            属性が付いている。
        """
        from backend.repositories.sqlite.store import ScenarioTurn
        with self.get_session() as session:
            if prefetched_session_ids is None:
                matching_session_ids = self._matching_ensemble_pc_session_ids(session, character_id)
            else:
                matching_session_ids = prefetched_session_ids
            if not matching_session_ids:
                return []
            return self._fetch_trpg_turns_with_title(
                session,
                matching_session_ids,
                [
                    ScenarioTurn.created_at >= date_start,
                    ScenarioTurn.created_at < date_end,
                ],
            )

    def mark_scenario_turns_as_chronicled(self, turn_ids: list[str]) -> None:
        """指定 ScenarioTurn の chronicled_at を現在日時にセットする。

        ChatMessage 側の ``mark_messages_as_chronicled`` のうつつ版。Chronicle で
        当日会話へ合流させたうつつターンを「処理済み」にして二重処理を防ぐ。

        Args:
            turn_ids: 処理済みにする ScenarioTurn ID のリスト。
        """
        if not turn_ids:
            return
        from datetime import datetime as dt
        now = dt.utcnow()
        with self.get_session() as session:
            from backend.repositories.sqlite.store import ScenarioTurn
            session.query(ScenarioTurn).filter(
                ScenarioTurn.id.in_(turn_ids)
            ).update({"chronicled_at": now}, synchronize_session=False)
            session.commit()

    def delete_scenario_turns_from(self, session_id: str, turn_id: str) -> bool:
        """指定 turn_id 以降（自身を含む）を、非活性な枝も含めて物理削除する。

        ユーザ発話の編集で使う。発言そのものを書き換える以上、その発言に対して
        引いた過去のガチャ（兄弟枝）はすべて無効なので、枝ごと一掃する。
        枝を残したまま巻き戻す再生成・破棄は `deactivate_scenario_turns_from` を使う。

        副作用: 封筒は削除せず retracted マーク（不可逆性の担保。データは残す）。
        `synopsis_last_turn_index` のクランプも行う（理由は deactivate 側と同じ）。

        Returns:
            削除を実行した場合は True、turn_id が見つからなければ False。
        """
        with self.get_session() as session:
            from backend.repositories.sqlite.store import ScenarioTurn
            pivot = session.get(ScenarioTurn, turn_id)
            if pivot is None or pivot.session_id != session_id:
                return False
            pivot_index = int(pivot.turn_index)
            ids_to_delete = [
                row[0]
                for row in session.query(ScenarioTurn.id)
                .filter(
                    ScenarioTurn.session_id == session_id,
                    ScenarioTurn.turn_index >= pivot_index,
                )
                .all()
            ]
            self._retract_timeline_events_in_session(
                session, "scenario_turns", ids_to_delete
            )
            session.query(ScenarioTurn).filter(
                ScenarioTurn.id.in_(ids_to_delete)
            ).delete(synchronize_session=False)
            self._clamp_synopsis_boundary(session, session_id, pivot_index)
            session.commit()
            return True

    def deactivate_scenario_turns_from(self, session_id: str, turn_id: str) -> bool:
        """指定 turn_id 以降（自身を含む）の本線ターンをまとめて非活性化する。

        ユーザ発話の編集・GM ターンの再生成・破棄で使う「区切り点以降を巻き戻す」操作。
        物理削除ではなく `is_active=0` にするため、巻き戻した内容は枝として DB に残り、
        `activate_scenario_generation` で選び直せる。UI 上は削除と同じく履歴から消える。

        副作用1: 巻き戻した行の封筒に retracted をマークする（不可逆性の担保。データは残す）。
        副作用2: 巻き戻し域に `synopsis_last_turn_index` が含まれる場合、その値を
        `pivot.turn_index - 1` までクランプする。クランプを怠ると、ロールバック後の
        セッションで「すでに巻き戻したターンまで蒸留済み」という誤認識が残り、
        以降の `maybe_update_auto_synopsis` が `new_dropped` 空判定で永久に
        skip される（あらすじが二度と再生成されない）バグになる。

        Args:
            session_id: 対象セッション ID。
            turn_id: この turn と、これより後（turn_index が大きいもの）を全て巻き戻す。

        Returns:
            巻き戻しを実行した場合は True、turn_id が見つからなければ False。
        """
        with self.get_session() as session:
            from backend.repositories.sqlite.store import ScenarioTurn
            pivot = session.get(ScenarioTurn, turn_id)
            if pivot is None or pivot.session_id != session_id:
                return False
            self._deactivate_from_index(session, session_id, int(pivot.turn_index))
            session.commit()
            return True

    def _deactivate_from_index(
        self, session, session_id: str, pivot_index: int
    ) -> list[str]:
        """開いている Session 内で、指定 turn_index 以降の活性行を非活性化する。

        封筒の retract と `synopsis_last_turn_index` のクランプまで行う。
        commit は呼び出し側の責務（巻き戻しと枝の活性化を1トランザクションに
        まとめられるようにするため）。

        Returns:
            非活性化した turn id のリスト。
        """
        from backend.repositories.sqlite.store import ScenarioSession, ScenarioTurn

        ids_to_deactivate = [
            row[0]
            for row in session.query(ScenarioTurn.id)
            .filter(
                ScenarioTurn.session_id == session_id,
                ScenarioTurn.turn_index >= pivot_index,
                ScenarioTurn.is_active == 1,
            )
            .all()
        ]
        if not ids_to_deactivate:
            return []
        self._retract_timeline_events_in_session(
            session, "scenario_turns", ids_to_deactivate
        )
        session.query(ScenarioTurn).filter(
            ScenarioTurn.id.in_(ids_to_deactivate)
        ).update({"is_active": 0}, synchronize_session=False)
        self._clamp_synopsis_boundary(session, session_id, pivot_index)
        return ids_to_deactivate

    def _clamp_synopsis_boundary(
        self, session, session_id: str, pivot_index: int
    ) -> None:
        """巻き戻し域に蒸留境界が含まれる場合、`pivot_index - 1` までクランプする。

        クランプを怠ると「すでに巻き戻したターンまで蒸留済み」という誤認識が残り、
        以降の `maybe_update_auto_synopsis` が `new_dropped` 空判定で永久に skip される
        （あらすじが二度と再生成されない）バグになる。
        """
        from backend.repositories.sqlite.store import ScenarioSession

        sess_obj = session.get(ScenarioSession, session_id)
        if (
            sess_obj is not None
            and sess_obj.synopsis_last_turn_index is not None
            and int(sess_obj.synopsis_last_turn_index) >= pivot_index
        ):
            sess_obj.synopsis_last_turn_index = pivot_index - 1
            sess_obj.updated_at = datetime.now()

    def activate_scenario_generation(self, session_id: str, generation_id: str) -> bool:
        """指定の枝（generation）を本線に切り替える。

        切替は常に「活性パスの末尾」に対して行う。過去の枝を指定した場合は、
        その分岐点より後の活性行をすべて巻き戻してから対象を活性化する
        （＝下流は捨てられる。部分木の復元はしない）。

        封筒は追記型なので、再活性化では retracted を戻さず**新しい封筒を積む**。
        retract の取り消しは「なかったことが再びあったことになる」不可逆性の破れになる。

        Args:
            session_id: 対象セッション ID。
            generation_id: 本線にしたい枝のキー。

        Returns:
            切替を実行した場合は True。generation が見つからない・既に活性の場合は False。
        """
        with self.get_session() as session:
            from backend.repositories.sqlite.store import ScenarioTurn
            target = (
                session.query(ScenarioTurn)
                .filter(
                    ScenarioTurn.session_id == session_id,
                    ScenarioTurn.generation_id == generation_id,
                )
                .order_by(ScenarioTurn.turn_index.asc())
                .all()
            )
            if not target:
                return False
            if all(int(t.is_active) == 1 for t in target):
                return False  # 既に本線（切り替える先が今と同じ）
            # 分岐点より後の活性行を巻き戻してから、対象枝を本線に戻す
            self._deactivate_from_index(
                session, session_id, int(target[0].branch_point_index) + 1
            )
            for turn in target:
                turn.is_active = 1
                self._append_scene_turn_envelopes(session, turn)
            session.commit()
            return True

    def _find_response_group(self, session, session_id: str, turn_id: str) -> list:
        """`turn_id` が属する 1 レスポンス（活性行）を turn_index 昇順で返す。

        フロントのグルーピングと同じ規則: 活性行の並びで、user 以外かつ
        `raw_response` が起点と等しい連続区間。起点が無い・非活性・user なら空。
        """
        from backend.repositories.sqlite.store import ScenarioTurn

        pivot = session.get(ScenarioTurn, turn_id)
        if (
            pivot is None
            or pivot.session_id != session_id
            or int(pivot.is_active) != 1
            or pivot.speaker_type == "user"
        ):
            return []
        active = (
            session.query(ScenarioTurn)
            .filter(
                ScenarioTurn.session_id == session_id,
                ScenarioTurn.is_active == 1,
            )
            .order_by(ScenarioTurn.turn_index.asc())
            .all()
        )
        pos = next(i for i, t in enumerate(active) if t.id == turn_id)

        def same(t) -> bool:
            return t.speaker_type != "user" and t.raw_response == pivot.raw_response

        start = pos
        while start > 0 and same(active[start - 1]):
            start -= 1
        end = pos
        while end + 1 < len(active) and same(active[end + 1]):
            end += 1
        return active[start : end + 1]

    def get_scenario_response_group(self, session_id: str, turn_id: str) -> list:
        """`turn_id` が属する 1 レスポンスの活性行を返す（書き換え前の話者解決用）。"""
        with self.get_session() as session:
            group = self._find_response_group(session, session_id, turn_id)
            for t in group:
                session.expunge(t)
            return group

    def rewrite_scenario_response(
        self, session_id: str, turn_id: str, blocks: list[dict]
    ) -> dict | None:
        """`turn_id` が属する 1 レスポンス全体をユーザの手で書き換える（枝は生やさない）。

        設計: docs/spec/scenario_turn_variants.md「レスポンス単位の書き換え」。
        既存行へ先頭から割り当て、余りは物理削除、不足分は新規行を末尾行の直後へ足す。
        増えた分だけ後続の `turn_index` / `branch_point_index` / 蒸留境界を繰り下げる
        （`turn_index` は非活性枝も含む連番なので、隙間に差し込めないため）。
        `raw_response` は触らない（モデルの生出力記録を手編集で汚さない）。

        Args:
            blocks: `[{speaker_type, speaker_id, speaker_name, content}, ...]`（1 個以上）。
                話者解決は呼び出し側（API 層）の責務。

        Returns:
            `{"turns": [新しいレスポンス行], "index_shift": int,
            "synopsis_last_turn_index": int}`。対象が見つからなければ None。
        """
        if not blocks:
            raise ValueError("blocks は 1 個以上必要")
        with self.get_session() as session:
            from backend.repositories.sqlite.store import ScenarioSession, ScenarioTurn

            group = self._find_response_group(session, session_id, turn_id)
            if not group:
                return None
            tail = group[-1]
            tail_index = int(tail.turn_index)
            shift = max(0, len(blocks) - len(group))
            sess_obj = session.get(ScenarioSession, session_id)

            if shift:
                session.query(ScenarioTurn).filter(
                    ScenarioTurn.session_id == session_id,
                    ScenarioTurn.turn_index > tail_index,
                ).update(
                    {ScenarioTurn.turn_index: ScenarioTurn.turn_index + shift},
                    synchronize_session=False,
                )
                session.query(ScenarioTurn).filter(
                    ScenarioTurn.session_id == session_id,
                    ScenarioTurn.branch_point_index >= tail_index,
                ).update(
                    {ScenarioTurn.branch_point_index: ScenarioTurn.branch_point_index + shift},
                    synchronize_session=False,
                )
                if (
                    sess_obj is not None
                    and sess_obj.synopsis_last_turn_index is not None
                    and int(sess_obj.synopsis_last_turn_index) >= tail_index
                ):
                    sess_obj.synopsis_last_turn_index = (
                        int(sess_obj.synopsis_last_turn_index) + shift
                    )
                    sess_obj.updated_at = datetime.now()

            head_reasoning = group[0].reasoning
            tail_anticipation = tail.anticipation
            last = len(blocks) - 1
            rows = []
            for i, b in enumerate(blocks):
                if i < len(group):
                    row = group[i]
                    speaker_changed = (
                        row.speaker_type != b["speaker_type"]
                        or row.speaker_id != b.get("speaker_id")
                        or row.speaker_name != b["speaker_name"]
                    )
                    row.speaker_type = b["speaker_type"]
                    row.speaker_id = b.get("speaker_id")
                    row.speaker_name = b["speaker_name"]
                    row.content = b["content"]
                    if speaker_changed:
                        # 封筒の actor は話者で決まるため、話者が変わった行だけ積み直す
                        self._retract_timeline_events_in_session(
                            session, "scenario_turns", [row.id]
                        )
                        self._append_scene_turn_envelopes(session, row)
                else:
                    row = ScenarioTurn(
                        id=str(uuid.uuid4()),
                        session_id=session_id,
                        turn_index=tail_index + (i - len(group) + 1),
                        speaker_type=b["speaker_type"],
                        speaker_id=b.get("speaker_id"),
                        speaker_name=b["speaker_name"],
                        content=b["content"],
                        raw_response=tail.raw_response,
                        log_request_id=tail.log_request_id,
                        is_active=1,
                        generation_id=tail.generation_id,
                        branch_point_index=tail.branch_point_index,
                        created_at=tail.created_at,
                    )
                    session.add(row)
                    self._append_scene_turn_envelopes(session, row)
                row.reasoning = head_reasoning if i == 0 else None
                row.anticipation = tail_anticipation if i == last else None
                rows.append(row)

            removed = group[len(blocks):]
            if removed:
                removed_ids = [t.id for t in removed]
                self._retract_timeline_events_in_session(
                    session, "scenario_turns", removed_ids
                )
                session.query(ScenarioTurn).filter(
                    ScenarioTurn.id.in_(removed_ids)
                ).delete(synchronize_session=False)

            session.commit()
            for row in rows:
                session.refresh(row)
                session.expunge(row)
            boundary = (
                int(sess_obj.synopsis_last_turn_index)
                if sess_obj is not None and sess_obj.synopsis_last_turn_index is not None
                else -1
            )
            return {
                "turns": rows,
                "index_shift": shift,
                "synopsis_last_turn_index": boundary,
            }

    def get_next_scenario_turn_index(self, session_id: str) -> int:
        """次に使うべき turn_index を返す（既存最大値+1、なければ 0）。

        非活性な枝も含めた最大値を見るため、セッション内で番号が重複しない。
        枝の増減で番号は飛ぶが、親が必ず子より先に採番される性質は保たれる。
        """
        with self.get_session() as session:
            from backend.repositories.sqlite.store import ScenarioTurn
            row = (
                session.query(ScenarioTurn.turn_index)
                .filter(ScenarioTurn.session_id == session_id)
                .order_by(ScenarioTurn.turn_index.desc())
                .first()
            )
            if row is None:
                return 0
            return int(row[0]) + 1
