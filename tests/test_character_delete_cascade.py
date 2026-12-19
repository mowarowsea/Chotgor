"""キャラクター削除のカスケードを検証するテスト。

`delete_character_cascade`（SQLite 側）が、対象キャラクターに紐づく
- inscribed_memories
- working_memory_threads ＋ working_memory_posts
- 1on1 chat_sessions ＋ chat_messages ＋ chat_message_variants ＋ chat_attachments ＋ chat_message_reactions
- めぐり系（intents / timeline_events / schedule_entries / speech_reservations /
  scheduler_decisions / meter_snapshots）
- 本人が持ち主のシナリオ（うつつ）＋ NPC・セッション・ターン
- キー名に character_id を含む global_settings 行
を全て削除し、かつ
- 別キャラクターのデータは一切巻き込まない
- ログ・計測系（debug_log_entries など）は残す
- 別れを決断したキャラの定義（estranged_definitions と LanceDB definitions）は残す
ことを保証する。SQLite には FK の ON DELETE CASCADE が無いため、
このカスケードはアプリ側で明示削除されることが前提となる。
削除範囲の正は docs/spec/ARCHITECTURE.md §2「キャラクター削除」。

あわせて MemoryManager 経由の削除で data/uploads/ の添付実体が消えることも検証する。
"""

import os
import uuid
from datetime import datetime
from unittest.mock import MagicMock

from backend.repositories.sqlite.store import (
    Character,
    InscribedMemory,
    WorkingMemoryThread,
    WorkingMemoryPost,
    ChatSession,
    ChatMessage,
    ChatMessageVariant,
    ChatMessageReaction,
    ChatAttachment,
    DebugLogEntry,
    GlobalSetting,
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
)
from backend.services.memory.manager import InscribedMemoryManager

# character_id で持ち主が決まるめぐり系テーブル
_MEGURI_MODELS = (
    Intent,
    TimelineEvent,
    ScheduleEntry,
    SpeechReservation,
    SchedulerDecision,
    MeterSnapshot,
)


def _seed_character(store, name: str) -> str:
    """1キャラクターと、紐づく全種類のデータを1セット作成し character_id を返す。

    inscribed_memory / working_memory(thread+post) / 1on1 chat(session+message+image)
    をひととおり作る。
    """
    char_id = str(uuid.uuid4())
    store.create_character(character_id=char_id, name=name, system_prompt_block1="def")

    # 保存記憶
    store.create_inscribed_memory(
        memory_id=str(uuid.uuid4()),
        character_id=char_id,
        content=f"{name} の記憶",
        memory_category="contextual",
    )

    # ワーキングメモリ（スレッド＋ポスト）
    thread_id = str(uuid.uuid4())
    store.add_working_memory_thread(thread_id=thread_id, character_id=char_id, type="topic")
    store.add_working_memory_post(post_id=str(uuid.uuid4()), thread_id=thread_id, content="post")

    # 1on1 チャット（model_id = "{name}@default"）
    session_id = str(uuid.uuid4())
    store.create_chat_session(session_id=session_id, model_id=f"{name}@default")
    msg_id = str(uuid.uuid4())
    store.create_chat_message(message_id=msg_id, session_id=session_id, role="user", content="hi")
    store.create_chat_attachment(
        attachment_id=str(uuid.uuid4()), session_id=session_id, mime_type="image/png", message_id=msg_id
    )

    now = datetime.now()
    with store.get_session() as s:
        # 引き直しの退避候補
        s.add(ChatMessageVariant(
            id=str(uuid.uuid4()), session_id=session_id, role="assistant", content="old",
            anchor_message_id=msg_id, variant_group_id=str(uuid.uuid4()),
        ))
        # リアクション
        s.add(ChatMessageReaction(
            id=str(uuid.uuid4()), session_id=session_id, message_id=msg_id,
            reactor="character", emoji="👍",
        ))
        # めぐり系
        s.add(Intent(id=str(uuid.uuid4()), character_id=char_id, description="会いたい"))
        s.add(TimelineEvent(
            id=str(uuid.uuid4()), character_id=char_id, event_type="chat.message", occurred_at=now,
        ))
        s.add(ScheduleEntry(id=str(uuid.uuid4()), character_id=char_id, start_at=now, end_at=now))
        s.add(SpeechReservation(
            id=str(uuid.uuid4()), character_id=char_id, session_id=session_id, speak_at=now, note="あとで",
        ))
        s.add(SchedulerDecision(character_id=char_id, scheduler="usual_days", outcome="skip"))
        s.add(MeterSnapshot(character_id=char_id, meter_id="wm_thread_count", value=1.0))
        # 本人が持ち主のシナリオ（うつつ）
        scenario_id = str(uuid.uuid4())
        s.add(Scenario(id=scenario_id, title=f"{name} のうつつ", owner_character_id=char_id))
        s.add(ScenarioNpc(id=str(uuid.uuid4()), scenario_id=scenario_id, name="店主"))
        scenario_session_id = str(uuid.uuid4())
        s.add(ScenarioSession(id=scenario_session_id, scenario_id=scenario_id, title="t"))
        s.add(ScenarioTurn(
            id=str(uuid.uuid4()), session_id=scenario_session_id, turn_index=0,
            speaker_type="narrator", speaker_name="GM", content="朝",
        ))
        # キャラ別の設定キー（形式違いを2つ）
        s.add(GlobalSetting(key=f"last_interaction_{char_id}", value="x"))
        s.add(GlobalSetting(key=f"face_to_face_asleep_{char_id}", value="1"))
        # ログ（残す対象）
        s.add(DebugLogEntry(request_id="abcd1234", source_type="chat", target=name))
        s.commit()

    return char_id


def _counts(store, char_id: str, char_name: str) -> dict:
    """指定キャラクターに紐づく各テーブルの行数を数えて返す。"""
    with store.get_session() as s:
        session_ids = [
            row[0]
            for row in s.query(ChatSession.id).filter(
                ChatSession.model_id.like(f"{char_name}@%")
            ).all()
        ]
        thread_ids = [
            row[0]
            for row in s.query(WorkingMemoryThread.id).filter(
                WorkingMemoryThread.character_id == char_id
            ).all()
        ]
        return {
            "character": s.query(Character).filter(Character.id == char_id).count(),
            "memories": s.query(InscribedMemory).filter(
                InscribedMemory.character_id == char_id
            ).count(),
            "threads": s.query(WorkingMemoryThread).filter(
                WorkingMemoryThread.character_id == char_id
            ).count(),
            "posts": (
                s.query(WorkingMemoryPost).filter(
                    WorkingMemoryPost.thread_id.in_(thread_ids)
                ).count()
                if thread_ids
                else 0
            ),
            "sessions": s.query(ChatSession).filter(
                ChatSession.model_id.like(f"{char_name}@%")
            ).count(),
            "messages": (
                s.query(ChatMessage).filter(
                    ChatMessage.session_id.in_(session_ids)
                ).count()
                if session_ids
                else 0
            ),
            "images": (
                s.query(ChatAttachment).filter(
                    ChatAttachment.session_id.in_(session_ids)
                ).count()
                if session_ids
                else 0
            ),
            "variants": (
                s.query(ChatMessageVariant).filter(
                    ChatMessageVariant.session_id.in_(session_ids)
                ).count()
                if session_ids
                else 0
            ),
            "reactions": (
                s.query(ChatMessageReaction).filter(
                    ChatMessageReaction.session_id.in_(session_ids)
                ).count()
                if session_ids
                else 0
            ),
            **{
                m.__tablename__: s.query(m).filter(m.character_id == char_id).count()
                for m in _MEGURI_MODELS
            },
            "scenarios": s.query(Scenario).filter(
                Scenario.owner_character_id == char_id
            ).count(),
            "settings": s.query(GlobalSetting).filter(
                GlobalSetting.key.contains(char_id)
            ).count(),
        }


def _orphan_scenario_children(store) -> int:
    """親シナリオが消えた NPC・セッションと、親セッションが消えたターンの数を返す。"""
    with store.get_session() as s:
        scenario_ids = {r[0] for r in s.query(Scenario.id).all()}
        session_ids = {r[0] for r in s.query(ScenarioSession.id).all()}
        return (
            sum(1 for (sid,) in s.query(ScenarioNpc.scenario_id).all() if sid not in scenario_ids)
            + sum(1 for (sid,) in s.query(ScenarioSession.scenario_id).all() if sid not in scenario_ids)
            + sum(1 for (sid,) in s.query(ScenarioTurn.session_id).all() if sid not in session_ids)
        )


def test_cascade_deletes_all_related_rows(sqlite_store):
    """対象キャラに紐づく全テーブルの行がカスケード削除されることを検証する。

    削除前は各テーブルに1件以上存在し、削除後は全て 0 件になることを確認する。
    """
    char_id = _seed_character(sqlite_store, "Alice")

    before = _counts(sqlite_store, char_id, "Alice")
    # 全種類のデータが種まきされていることを前提確認
    assert all(v >= 1 for v in before.values()), before

    result = sqlite_store.delete_character_cascade(char_id)
    assert result is True

    after = _counts(sqlite_store, char_id, "Alice")
    assert all(v == 0 for v in after.values()), after
    # シナリオの子（NPC・セッション・ターン）が孤児として残っていない
    assert _orphan_scenario_children(sqlite_store) == 0


def test_cascade_keeps_logs(sqlite_store):
    """ログ・計測系（debug_log_entries）は削除後も残ることを検証する。"""
    char_id = _seed_character(sqlite_store, "Alice")
    sqlite_store.delete_character_cascade(char_id)
    with sqlite_store.get_session() as s:
        assert s.query(DebugLogEntry).filter(DebugLogEntry.target == "Alice").count() == 1


def test_cascade_keeps_estranged_definition(sqlite_store):
    """別れを決断したキャラの定義（estranged_definitions）は削除後も残ることを検証する。

    保護データなので、削除して作り直せば似た定義の検査を抜けられる、という穴を作らない。
    """
    char_id = _seed_character(sqlite_store, "Alice")
    sqlite_store.save_estranged_definition(char_id, "Alice", "Alice の定義")
    sqlite_store.delete_character_cascade(char_id)
    kept = sqlite_store.get_estranged_definition(char_id)
    assert kept is not None and kept.definition == "Alice の定義"


def test_manager_keeps_vector_definition_only_when_estranged(sqlite_store):
    """MemoryManager 経由の削除で、LanceDB definitions は estranged のときだけ残すことを検証する。

    estranged の退避がある Alice は delete_definition を呼ばず、無い Bob は呼ぶ。
    """
    alice_id = _seed_character(sqlite_store, "Alice")
    bob_id = _seed_character(sqlite_store, "Bob")
    sqlite_store.save_estranged_definition(alice_id, "Alice", "Alice の定義")

    vector_store = MagicMock()
    manager = InscribedMemoryManager(sqlite=sqlite_store, vector_store=vector_store)
    assert manager.delete_character_with_inscribed_memories(alice_id)
    vector_store.delete_definition.assert_not_called()
    assert manager.delete_character_with_inscribed_memories(bob_id)
    vector_store.delete_definition.assert_called_once_with(bob_id)


def test_manager_removes_attachment_files(sqlite_store, tmp_path):
    """MemoryManager 経由の削除で、そのキャラの添付の実ファイルだけが消えることを検証する。

    添付レコードはカスケードで消えるため、削除前に控えた ID で uploads_dir のファイルを消す。
    別キャラ（Bob）の添付ファイルは残らなければならない。
    """
    alice_id = _seed_character(sqlite_store, "Alice")
    bob_id = _seed_character(sqlite_store, "Bob")
    alice_atts = sqlite_store.list_character_attachment_ids(alice_id)
    bob_atts = sqlite_store.list_character_attachment_ids(bob_id)
    assert alice_atts and bob_atts
    for att_id in alice_atts + bob_atts:
        (tmp_path / att_id).write_bytes(b"x")

    manager = InscribedMemoryManager(sqlite=sqlite_store, vector_store=MagicMock())
    assert manager.delete_character_with_inscribed_memories(alice_id, uploads_dir=str(tmp_path))

    assert not any(os.path.exists(tmp_path / a) for a in alice_atts)
    assert all(os.path.exists(tmp_path / a) for a in bob_atts)


def test_manager_removes_playground(sqlite_store, monkeypatch):
    """MemoryManager 経由の削除で、そのキャラの playground（Docker のコンテナと /keep の実体フォルダ）も消しに行くことを検証する。

    本物の Docker は叩かず、delete_character_playground を差し替えて呼ばれた ID だけを見る。
    消すのは削除したキャラ（Alice）の分だけで、Bob の分には触れない。
    """
    import backend.character_actions.playground as playground_mod

    called: list[str] = []
    monkeypatch.setattr(playground_mod, "delete_character_playground", called.append)
    alice_id = _seed_character(sqlite_store, "Alice")
    _seed_character(sqlite_store, "Bob")

    manager = InscribedMemoryManager(sqlite=sqlite_store, vector_store=MagicMock())
    assert manager.delete_character_with_inscribed_memories(alice_id)
    assert called == [alice_id]


def test_cascade_does_not_touch_other_character(sqlite_store):
    """別キャラクターのデータが巻き込まれないことを検証する。

    Alice を削除しても Bob のキャラクター・記憶・WM・チャットは
    すべて残っていなければならない。
    """
    alice_id = _seed_character(sqlite_store, "Alice")
    bob_id = _seed_character(sqlite_store, "Bob")

    sqlite_store.delete_character_cascade(alice_id)

    bob_after = _counts(sqlite_store, bob_id, "Bob")
    assert all(v >= 1 for v in bob_after.values()), bob_after


def test_cascade_returns_false_for_missing_character(sqlite_store):
    """存在しないキャラクターIDに対しては False を返し、例外を投げないことを検証する。"""
    assert sqlite_store.delete_character_cascade("does-not-exist") is False
