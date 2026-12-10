"""backend.batch.forget_job モジュールのユニットテスト。

忘却バッチ処理（run_forget_process）の動作を検証する。

対象関数:
    run_forget_process()        — キャラクターの忘れかけた記憶を特定し、キャラクター自身に
                                  手放すか判断させてソフトデリートする
    calculate_decayed_score()   — InscribedMemoryManager の減衰スコア計算ロジック
    get_forgotten_candidates()  — 候補記憶の抽出ロジック

テスト方針:
    - LLMコールは backend.batch.forget_job.ask_character を AsyncMock でパッチする
    - キャラクターとプリセットは SQLiteStore の実DBに作成して run_forget_process() に渡す
    - [DELETE: ID] 形式のパース・ソフトデリート・last_accessed_at 更新を検証する
    - LLM が何も消さないと判断した場合、削除が行われないことを確認する
"""

import pytest
from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock, AsyncMock, patch

from backend.repositories.sqlite.store import InscribedMemory
from backend.services.memory.manager import InscribedMemoryManager
from backend.batch.forget_job import build_distill_prompt, run_forget_process


@pytest.fixture
def memory_manager(sqlite_store):
    """LanceDB を MagicMock に差し替えた InscribedMemoryManager を返すフィクスチャ。"""
    vector_store = MagicMock()
    return InscribedMemoryManager(sqlite_store, vector_store)


def test_calculate_decayed_score(memory_manager):
    """減衰スコアが経過日数に応じて正しく計算されること。

    14日経過後の各軸スコア（importance=1.0）:
        contextual: exp(-ln2/4 * 14) * 1.0 ≈ 0.088
        user:       exp(-ln2/10 * 14) * 0.8 ≈ 0.303
        semantic:   exp(-ln2/20 * 14) * 0.6 ≈ 0.370
        identity:   exp(-ln2/90 * 14) * 0.3 ≈ 0.269
        合計 ≈ 1.030
    """
    manager = memory_manager

    now = datetime.now()
    old_time = now - timedelta(days=14)

    m = InscribedMemory(
        id="test-mem",
        character_id="char1",
        content="test",
        contextual_importance=1.0,
        user_importance=1.0,
        semantic_importance=1.0,
        identity_importance=1.0,
        created_at=old_time,
        last_accessed_at=old_time,
    )

    score = manager.calculate_decayed_score(m, now)
    assert score > 1.0
    assert score < 1.1

    # 直後の想起はほぼ最大スコア（weights合計: 1.0+0.8+0.6+0.3 = 2.7）
    m2 = InscribedMemory(
        id="test-mem2",
        character_id="char1",
        content="test",
        contextual_importance=1.0,
        user_importance=1.0,
        semantic_importance=1.0,
        identity_importance=1.0,
        created_at=now,
        last_accessed_at=now,
    )
    score2 = manager.calculate_decayed_score(m2, now)
    assert score2 > 2.6


def test_get_forgotten_candidates(memory_manager):
    """閾値以下の decayed_score を持つ古い記憶のみが候補として抽出されること。"""
    manager = memory_manager
    char_id = "test-char"
    manager.sqlite.create_character(char_id, "Test")

    # 記憶1: 古くて重要度低
    manager.sqlite.create_inscribed_memory(
        memory_id="mem1",
        character_id=char_id,
        content="old stuff",
        contextual_importance=0.1,
        user_importance=0.1,
        semantic_importance=0.1,
        identity_importance=0.1,
    )

    # 記憶2: 新しくて重要度高
    manager.sqlite.create_inscribed_memory(
        memory_id="mem2",
        character_id=char_id,
        content="new stuff",
        contextual_importance=1.0,
        user_importance=1.0,
        semantic_importance=1.0,
        identity_importance=1.0,
    )

    # 記憶1を60日前に更新
    now = datetime.now()
    old_time = now - timedelta(days=60)
    with manager.sqlite.get_session() as session:
        m1 = session.query(InscribedMemory).filter_by(id="mem1").first()
        m1.created_at = old_time
        m1.last_accessed_at = old_time
        session.commit()

    candidates = manager.get_forgotten_candidates(char_id, threshold=1.0)
    ids = [c.id for c in candidates]

    assert "mem1" in ids
    assert "mem2" not in ids


# ─── run_forget_process テスト用ヘルパー ─────────────────────────────────────


def _make_manager_with_candidates(sqlite_store, char_id, memory_ids):
    """テスト用キャラクター・記憶・InscribedMemoryManager を作成して返すヘルパー。

    get_forgotten_candidates() が memory_ids の記憶を返すよう、
    作成日時・最終アクセス日を60日前に設定する。

    Args:
        sqlite_store: テスト用 SQLiteStore。
        char_id: 作成するキャラクターID。
        memory_ids: 作成する記憶IDのリスト。

    Returns:
        作成した InscribedMemoryManager インスタンス。
    """
    vector_store = MagicMock()
    manager = InscribedMemoryManager(sqlite_store, vector_store)
    sqlite_store.create_character(char_id, "TestChar")

    now = datetime.now()
    old_time = now - timedelta(days=60)

    for mid in memory_ids:
        sqlite_store.create_inscribed_memory(
            memory_id=mid,
            character_id=char_id,
            content=f"content of {mid}",
            contextual_importance=0.1,
            user_importance=0.1,
            semantic_importance=0.1,
            identity_importance=0.1,
        )
        with sqlite_store.get_session() as session:
            m = session.query(InscribedMemory).filter_by(id=mid).first()
            m.created_at = old_time
            m.last_accessed_at = old_time
            session.commit()

    return manager


def _make_preset(sqlite_store, preset_id="test-ghost-preset"):
    """テスト用 ghost_model プリセットをSQLiteに作成するヘルパー。

    Args:
        sqlite_store: テスト用 SQLiteStore。
        preset_id: 作成するプリセットID。

    Returns:
        作成したプリセットID文字列。
    """
    sqlite_store.create_model_preset(
        preset_id=preset_id,
        name="Test-Ghost",
        provider="anthropic",
        model_id="claude-3-haiku-20240307",
    )
    return preset_id


# ─── run_forget_process — LLM 応答パターン ───────────────────────────────────


@pytest.mark.asyncio
async def test_forget_default_keeps_all_when_no_delete(sqlite_store):
    """LLMが [DELETE: ...] を返さない場合、全候補が削除されないこと。"""
    char_id = "char-keep-all"
    preset_id = _make_preset(sqlite_store)
    manager = _make_manager_with_candidates(sqlite_store, char_id, ["m1", "m2", "m3"])

    with patch("backend.batch.forget_job.ask_character_with_tools", new=AsyncMock(return_value=False)), \
         patch("backend.batch.forget_job.ask_character", new=AsyncMock(return_value="何も手放しません。")):
        result = await run_forget_process(
            character_id=char_id,
            character_name="TestChar",
            memory_manager=manager,
            sqlite=sqlite_store,
            settings={},
            threshold=1.0,
            ghost_model=preset_id,
        )

    assert result["status"] == "success"
    assert result["deleted_count"] == 0
    assert result["kept_count"] == 3

    active = sqlite_store.get_all_active_inscribed_memories(char_id)
    ids = [m.id for m in active]
    assert "m1" in ids
    assert "m2" in ids
    assert "m3" in ids


@pytest.mark.asyncio
async def test_forget_deletes_only_explicitly_listed(sqlite_store):
    """[DELETE: ID] で明示されたIDのみが削除され、他は残ること。"""
    char_id = "char-partial-delete"
    preset_id = _make_preset(sqlite_store)
    manager = _make_manager_with_candidates(sqlite_store, char_id, ["m1", "m2", "m3"])

    with patch("backend.batch.forget_job.ask_character_with_tools", new=AsyncMock(return_value=False)), \
         patch("backend.batch.forget_job.ask_character", new=AsyncMock(return_value="[DELETE: m2]")):
        result = await run_forget_process(
            character_id=char_id,
            character_name="TestChar",
            memory_manager=manager,
            sqlite=sqlite_store,
            settings={},
            threshold=1.0,
            ghost_model=preset_id,
        )

    assert result["status"] == "success"
    assert result["deleted_count"] == 1
    assert result["kept_count"] == 2

    active = sqlite_store.get_all_active_inscribed_memories(char_id)
    ids = [m.id for m in active]
    assert "m1" in ids
    assert "m2" not in ids
    assert "m3" in ids


@pytest.mark.asyncio
async def test_forget_delete_none_keeps_all(sqlite_store):
    """[DELETE: NONE] を返した場合、全候補が削除されないこと。"""
    char_id = "char-delete-none"
    preset_id = _make_preset(sqlite_store)
    manager = _make_manager_with_candidates(sqlite_store, char_id, ["m1", "m2"])

    with patch("backend.batch.forget_job.ask_character_with_tools", new=AsyncMock(return_value=False)), \
         patch("backend.batch.forget_job.ask_character", new=AsyncMock(return_value="[DELETE: NONE]")):
        result = await run_forget_process(
            character_id=char_id,
            character_name="TestChar",
            memory_manager=manager,
            sqlite=sqlite_store,
            settings={},
            threshold=1.0,
            ghost_model=preset_id,
        )

    assert result["deleted_count"] == 0
    assert result["kept_count"] == 2


@pytest.mark.asyncio
async def test_forget_parse_failure_keeps_all(sqlite_store):
    """LLMが解釈不能な応答を返した場合（[DELETE:] なし）、何も削除されないこと。"""
    char_id = "char-garbled"
    preset_id = _make_preset(sqlite_store)
    manager = _make_manager_with_candidates(sqlite_store, char_id, ["m1", "m2"])

    garbled = "うーん、どれも大切かな... KEEP m1 DELETE maybe m2??"
    with patch("backend.batch.forget_job.ask_character_with_tools", new=AsyncMock(return_value=False)), \
         patch("backend.batch.forget_job.ask_character", new=AsyncMock(return_value=garbled)):
        result = await run_forget_process(
            character_id=char_id,
            character_name="TestChar",
            memory_manager=manager,
            sqlite=sqlite_store,
            settings={},
            threshold=1.0,
            ghost_model=preset_id,
        )

    assert result["deleted_count"] == 0
    assert result["kept_count"] == 2


@pytest.mark.asyncio
async def test_forget_ask_character_none_returns_error(sqlite_store):
    """ask_character() が None を返した場合（LLM接続失敗等）、error ステータスを返すこと。"""
    char_id = "char-none-response"
    preset_id = _make_preset(sqlite_store)
    manager = _make_manager_with_candidates(sqlite_store, char_id, ["m1"])

    with patch("backend.batch.forget_job.ask_character_with_tools", new=AsyncMock(return_value=False)), \
         patch("backend.batch.forget_job.ask_character", new=AsyncMock(return_value=None)):
        result = await run_forget_process(
            character_id=char_id,
            character_name="TestChar",
            memory_manager=manager,
            sqlite=sqlite_store,
            settings={},
            threshold=1.0,
            ghost_model=preset_id,
        )

    assert result["status"] == "error"


# ─── run_forget_process — last_accessed_at 更新 ──────────────────────────────


@pytest.mark.asyncio
async def test_forget_kept_memories_have_updated_last_accessed_at(sqlite_store):
    """「残す」と判断された記憶の last_accessed_at が更新されること。

    Issue #56: キャラクターが能動的に「残す」と判断した記憶のみ decay タイマーをリセットする。
    これにより、その記憶は次の忘却サイクルで再び候補になりにくくなる。
    """
    char_id = "char-keep-updated"
    preset_id = _make_preset(sqlite_store)
    manager = _make_manager_with_candidates(sqlite_store, char_id, ["m1", "m2"])

    old_last_accessed = sqlite_store.get_inscribed_memory("m1").last_accessed_at

    with patch("backend.batch.forget_job.ask_character_with_tools", new=AsyncMock(return_value=False)), \
         patch("backend.batch.forget_job.ask_character", new=AsyncMock(return_value="[DELETE: NONE]")):
        result = await run_forget_process(
            character_id=char_id,
            character_name="TestChar",
            memory_manager=manager,
            sqlite=sqlite_store,
            settings={},
            threshold=1.0,
            ghost_model=preset_id,
        )

    assert result["kept_count"] == 2
    m1_after = sqlite_store.get_inscribed_memory("m1")
    m2_after = sqlite_store.get_inscribed_memory("m2")
    # 「残す」判断後は decay タイマーがリセットされている
    assert m1_after.last_accessed_at > old_last_accessed
    assert m2_after.last_accessed_at > old_last_accessed


@pytest.mark.asyncio
async def test_forget_deleted_memories_do_not_update_last_accessed_at(sqlite_store):
    """削除された記憶の last_accessed_at は更新されないこと。

    削除対象記憶は recall() を呼ばれないため、last_accessed_at が古いままであることを検証する。
    """
    char_id = "char-delete-check"
    preset_id = _make_preset(sqlite_store)
    manager = _make_manager_with_candidates(sqlite_store, char_id, ["m1", "m2"])

    old_last_accessed = sqlite_store.get_inscribed_memory("m1").last_accessed_at

    with patch("backend.batch.forget_job.ask_character_with_tools", new=AsyncMock(return_value=False)), \
         patch("backend.batch.forget_job.ask_character", new=AsyncMock(return_value="[DELETE: m1]")):
        result = await run_forget_process(
            character_id=char_id,
            character_name="TestChar",
            memory_manager=manager,
            sqlite=sqlite_store,
            settings={},
            threshold=1.0,
            ghost_model=preset_id,
        )

    assert result["deleted_count"] == 1
    m1 = sqlite_store.get_inscribed_memory("m1")
    # 削除されているが last_accessed_at は更新されていないこと
    assert m1.deleted_at is not None
    assert m1.last_accessed_at == old_last_accessed


# ─── build_distill_prompt ────────────────────────────────────────────────────


class TestBuildDistillPrompt:
    """build_distill_prompt() の出力内容を検証する。"""

    def test_includes_memory_content(self):
        """記憶の content が蒸留プロンプトに含まれること。"""
        m = SimpleNamespace(memory_category="event", content="花火を見た記憶")
        prompt = build_distill_prompt([m])
        assert "花火を見た記憶" in prompt

    def test_includes_category(self):
        """記憶のカテゴリが蒸留プロンプトに含まれること。"""
        m = SimpleNamespace(memory_category="identity", content="自分の価値観")
        prompt = build_distill_prompt([m])
        assert "identity" in prompt

    def test_multiple_memories_all_included(self):
        """複数の記憶が全てプロンプトに含まれること。"""
        memories = [
            SimpleNamespace(memory_category="event", content="記憶その一"),
            SimpleNamespace(memory_category="fact", content="記憶その二"),
        ]
        prompt = build_distill_prompt(memories)
        assert "記憶その一" in prompt
        assert "記憶その二" in prompt

    def test_empty_candidates_returns_string(self):
        """candidates が空リストの場合も文字列を返すこと（クラッシュしないこと）。"""
        prompt = build_distill_prompt([])
        assert isinstance(prompt, str)


# ─── run_forget_process — システムプロンプトへの固定スレッド注入 ─────────────


@pytest.mark.asyncio
async def test_forget_system_prompt_includes_working_memory_threads(sqlite_store):
    """forget のシステムプロンプトが 1on1 基準に統一されていることを確認する。

    emotion/body/relation 固定注入（{block_wm_fixed}）に加え、Close 済み task スレッドも
    含む全スレッド一覧（{block_wm_all}）がシステムプロンプトに入る。forget は WM スレッドを操作しないが、
    「私は過去こういうことがあった」という自己認識はキャラクター造形に必要なため
    1on1 チャットと同じ形で提示する。
    バイナリ判定パス（SUPPORTS_TOOLS=False）で system_prompt を捕捉して検証する。
    """
    from backend.services.memory.working_memory_manager import WorkingMemoryManager

    char_id = "char-forget-fixed"
    preset_id = _make_preset(sqlite_store)
    manager = _make_manager_with_candidates(sqlite_store, char_id, ["m1", "m2"])

    wm = WorkingMemoryManager(sqlite_store, MagicMock())
    wm.create_thread(
        character_id=char_id, type="emotion", summary="穏やかな名残惜しさDEF", importance=0.5,
    )
    closed = wm.create_thread(
        character_id=char_id, type="task", summary="やり遂げた課題JKL", importance=0.5,
    )
    wm.set_open(closed["id"], False)

    captured_system: list[str] = []

    async def fake_generate(sys_prompt, messages):
        captured_system.append(sys_prompt)
        return "[DELETE: NONE]"

    mock_provider = MagicMock()
    mock_provider.SUPPORTS_TOOLS = False  # バイナリ判定パスへ誘導する
    mock_provider.generate = fake_generate

    with patch("backend.services.character_query.create_provider", return_value=mock_provider):
        result = await run_forget_process(
            character_id=char_id,
            character_name="TestChar",
            memory_manager=manager,
            sqlite=sqlite_store,
            settings={},
            threshold=1.0,
            ghost_model=preset_id,
        )

    assert result["status"] == "success"
    assert len(captured_system) == 1
    # emotion 固定注入（{block_wm_fixed}）
    assert "穏やかな名残惜しさDEF" in captured_system[0]
    # Close 済み task も含む全スレッド一覧（{block_wm_all}）
    assert "やり遂げた課題JKL" in captured_system[0]


# ─── run_forget_process — 蒸留パス（tool-use 対応） ──────────────────────────


@pytest.mark.asyncio
async def test_forget_distill_path_deletes_all_candidates(sqlite_store):
    """ask_character_with_tools が True を返した場合、全候補記憶が削除されること（蒸留方式）。

    蒸留成功（True）の場合、キャラクター自身が新しい形で記憶を書き直したとみなし、
    元の候補記憶は全件削除される。
    """
    char_id = "char-distill-all"
    preset_id = _make_preset(sqlite_store)
    manager = _make_manager_with_candidates(sqlite_store, char_id, ["m1", "m2", "m3"])

    with patch("backend.batch.forget_job.ask_character_with_tools", new=AsyncMock(return_value=True)):
        result = await run_forget_process(
            character_id=char_id,
            character_name="TestChar",
            memory_manager=manager,
            sqlite=sqlite_store,
            settings={},
            threshold=1.0,
            ghost_model=preset_id,
        )

    assert result["status"] == "success"
    assert result["candidates_count"] == 3
    assert result["deleted_count"] == 3
    # 削除後は active な候補記憶が残っていないこと
    active = sqlite_store.get_all_active_inscribed_memories(char_id)
    assert len(active) == 0


@pytest.mark.asyncio
async def test_forget_distill_path_keeps_candidate_rewritten_during_loop(sqlite_store):
    """昇華ループ中に本人が刻み直した（類似判定で上書きされた）候補は削除しないこと。

    2026-12-10 棚卸し #2: inscribe_memory の類似判定は、同カテゴリで近い内容の既存記憶の
    ID へ上書きする。Forget の昇華中に候補と似た内容を刻むと候補の ID が上書きされ、
    直後の「候補を全件手放す」で、刻んだばかりの記憶が一緒に消えていた。
    ここではループ中の上書きを update_inscribed_memory_for_overwrite で再現し、
    上書きされた m2 だけが残り、残りは従来どおり削除されることを確かめる。
    """
    char_id = "char-distill-rewritten"
    preset_id = _make_preset(sqlite_store)
    manager = _make_manager_with_candidates(sqlite_store, char_id, ["m1", "m2", "m3"])
    target = sqlite_store.get_inscribed_memory("m2")

    async def fake_loop(**kwargs):
        # 本人が昇華ループの中で「m2 の言い直し」を刻んだ状態を作る
        sqlite_store.update_inscribed_memory_for_overwrite(
            target.id,
            content="m2 を刻み直したもの",
            memory_category=target.memory_category,
            contextual_importance=0.9,
            semantic_importance=0.5,
            identity_importance=0.5,
            user_importance=0.5,
        )
        return True

    with patch("backend.batch.forget_job.ask_character_with_tools", new=fake_loop):
        result = await run_forget_process(
            character_id=char_id,
            character_name="TestChar",
            memory_manager=manager,
            sqlite=sqlite_store,
            settings={},
            threshold=1.0,
            ghost_model=preset_id,
        )

    assert result["deleted_count"] == 2
    assert result["rewritten_count"] == 1
    active = sqlite_store.get_all_active_inscribed_memories(char_id)
    assert [m.content for m in active] == ["m2 を刻み直したもの"]


@pytest.mark.asyncio
async def test_forget_distill_path_records_night_envelope(sqlite_store):
    """蒸留パス完走時に night.forget 封筒が正本へ1件残ること。

    昇華ループ経路は封筒を書かずに return していたため、忘却が毎晩走っていても
    タイムラインから「夢（忘却）」が欠落し、計器 night_batch_heartbeat が
    「3日以上 Forget 封筒が無い」と誤発火し続けていた（2026-09-02 修正）。
    封筒は payload 完結型で、候補数と削除数の外形だけを載せる
    （個々の忘却は memory.forgotten 側に載る）。
    """
    char_id = "char-distill-envelope"
    preset_id = _make_preset(sqlite_store)
    manager = _make_manager_with_candidates(sqlite_store, char_id, ["m1", "m2"])

    with patch("backend.batch.forget_job.ask_character_with_tools", new=AsyncMock(return_value=True)):
        await run_forget_process(
            character_id=char_id,
            character_name="TestChar",
            memory_manager=manager,
            sqlite=sqlite_store,
            settings={},
            threshold=1.0,
            ghost_model=preset_id,
        )

    envelopes = sqlite_store.list_timeline_events(
        char_id, event_type_prefixes=["night.forget"], limit=10
    )
    assert len(envelopes) == 1
    assert envelopes[0].payload == {"candidates_count": 2, "deleted_count": 2}


@pytest.mark.asyncio
async def test_forget_distill_path_true_does_not_call_ask_character(sqlite_store):
    """蒸留成功（True）の場合、バイナリ判定用の ask_character は呼ばれないこと。"""
    char_id = "char-distill-no-binary"
    preset_id = _make_preset(sqlite_store)
    manager = _make_manager_with_candidates(sqlite_store, char_id, ["m1"])
    mock_ask_char = AsyncMock(return_value="[DELETE: NONE]")

    with patch("backend.batch.forget_job.ask_character_with_tools", new=AsyncMock(return_value=True)), \
         patch("backend.batch.forget_job.ask_character", new=mock_ask_char):
        await run_forget_process(
            character_id=char_id,
            character_name="TestChar",
            memory_manager=manager,
            sqlite=sqlite_store,
            settings={},
            threshold=1.0,
            ghost_model=preset_id,
        )

    mock_ask_char.assert_not_called()


@pytest.mark.asyncio
async def test_forget_distill_path_false_falls_back_to_binary(sqlite_store):
    """ask_character_with_tools が False を返した場合、ask_character（バイナリ判定）が呼ばれること。

    tool-use 非対応プロバイダーや API 呼び出し失敗時は False が返り、
    従来のバイナリ判定方式へフォールバックする。
    """
    char_id = "char-distill-fallback"
    preset_id = _make_preset(sqlite_store)
    manager = _make_manager_with_candidates(sqlite_store, char_id, ["m1", "m2"])
    mock_ask_char = AsyncMock(return_value="[DELETE: NONE]")

    with patch("backend.batch.forget_job.ask_character_with_tools", new=AsyncMock(return_value=False)), \
         patch("backend.batch.forget_job.ask_character", new=mock_ask_char):
        result = await run_forget_process(
            character_id=char_id,
            character_name="TestChar",
            memory_manager=manager,
            sqlite=sqlite_store,
            settings={},
            threshold=1.0,
            ghost_model=preset_id,
        )

    mock_ask_char.assert_called_once()
    assert result["status"] == "success"
    assert result["deleted_count"] == 0
