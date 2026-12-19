"""
backend.api.chat のエンドポイント統合テスト。

FastAPI TestClient を使い、モック化した app.state (sqlite / chat_service / memory_manager)
で各エンドポイントの HTTP 振る舞いを検証する。
LLM への実際のネットワーク呼び出しは一切行わない。
"""

import json
import uuid
from datetime import datetime
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.api import chat as chat_module


# ---------------------------------------------------------------------------
# テスト用 FastAPI アプリのセットアップ
# ---------------------------------------------------------------------------

def _make_app(sqlite_mock, chat_service_mock=None, memory_manager_mock=None) -> FastAPI:
    """モック state を持つ最小 FastAPI アプリを生成するファクトリ。"""
    app = FastAPI()
    app.include_router(chat_module.router)
    # 枝ナビ情報は既定で「兄弟なし」。MagicMock のままだと応答 JSON に混ざって
    # シリアライズできない。枝を検証するテストは side_effect で上書きする。
    sqlite_mock.get_chat_variant_info.return_value = None
    app.state.sqlite = sqlite_mock
    app.state.chat_service = chat_service_mock or MagicMock()
    app.state.memory_manager = memory_manager_mock or MagicMock()
    app.state.vector_store = MagicMock()
    app.state.uploads_dir = "/tmp"
    return app


def _fake_session(sid=None, model_id="alice@gemini", title="新しいチャット"):
    """ChatSession 風の MagicMock を返すヘルパー。"""
    s = MagicMock()
    s.id = sid or str(uuid.uuid4())
    s.model_id = model_id
    s.title = title
    s.session_type = "1on1"
    s.created_at = datetime(2026, 3, 10, 12, 0, 0)
    s.updated_at = datetime(2026, 3, 10, 12, 0, 0)
    return s


def _fake_message(mid=None, session_id="sid", role="user", content="hello"):
    """ChatMessage 風の MagicMock を返すヘルパー。

    message_to_dict() が参照するすべてのフィールドを明示的に設定することで、
    未設定フィールドが MagicMock のまま JSON シリアライズに失敗するバグを防ぐ。
    """
    m = MagicMock()
    m.id = mid or str(uuid.uuid4())
    m.session_id = session_id
    m.role = role
    m.content = content
    m.reasoning = None
    m.attachments = None
    m.character_name = None
    m.preset_name = None
    m.is_system_message = None
    m.log_message_id = None
    m.anticipation = None
    m.created_at = datetime(2026, 3, 10, 12, 0, 0)
    return m


# ---------------------------------------------------------------------------
# GET /api/chat/settings/user-name
# ---------------------------------------------------------------------------

class TestGetUserName:
    """ユーザ名取得エンドポイントのテスト。"""

    def test_returns_username_from_settings(self):
        """設定に保存されたユーザ名を返すこと。"""
        sqlite = MagicMock()
        sqlite.get_setting.return_value = "テストユーザ"
        client = TestClient(_make_app(sqlite))

        res = client.get("/api/chat/settings/user-name")
        assert res.status_code == 200
        assert res.json() == {"user_name": "テストユーザ"}

    def test_defaults_to_user_if_not_set(self):
        """設定がない場合はデフォルト「ユーザ」を返すこと。"""
        sqlite = MagicMock()
        sqlite.get_setting.return_value = "ユーザ"
        client = TestClient(_make_app(sqlite))

        res = client.get("/api/chat/settings/user-name")
        assert res.json()["user_name"] == "ユーザ"


# ---------------------------------------------------------------------------
# GET /api/chat/sessions
# ---------------------------------------------------------------------------

class TestListSessions:
    """セッション一覧エンドポイントのテスト。"""

    def test_returns_empty_list_when_no_sessions(self):
        """セッションがない場合は空リストを返すこと。"""
        sqlite = MagicMock()
        sqlite.list_chat_sessions.return_value = []
        client = TestClient(_make_app(sqlite))

        res = client.get("/api/chat/sessions")
        assert res.status_code == 200
        assert res.json() == []

    def test_returns_session_list(self):
        """セッション一覧を正しい形式で返すこと。"""
        s = _fake_session(sid="sess-1", model_id="alice@gemini", title="朝の会話")
        sqlite = MagicMock()
        sqlite.list_chat_sessions.return_value = [s]
        client = TestClient(_make_app(sqlite))

        res = client.get("/api/chat/sessions")
        assert res.status_code == 200
        data = res.json()
        assert len(data) == 1
        assert data[0]["id"] == "sess-1"
        assert data[0]["model_id"] == "alice@gemini"
        assert data[0]["title"] == "朝の会話"


# ---------------------------------------------------------------------------
# POST /api/chat/sessions
# ---------------------------------------------------------------------------

class TestCreateSession:
    """セッション作成エンドポイントのテスト。"""

    def test_creates_session_returns_201(self):
        """セッション作成に成功し HTTP 201 を返すこと。"""
        s = _fake_session(model_id="bob@anthropic", title="新しいチャット")
        sqlite = MagicMock()
        sqlite.create_chat_session.return_value = s
        client = TestClient(_make_app(sqlite))

        res = client.post("/api/chat/sessions", json={"model_id": "bob@anthropic"})
        assert res.status_code == 201
        assert res.json()["model_id"] == "bob@anthropic"

    def test_custom_title_is_used(self):
        """カスタムタイトルを指定した場合に反映されること。"""
        s = _fake_session(title="夜の雑談")
        sqlite = MagicMock()
        sqlite.create_chat_session.return_value = s
        client = TestClient(_make_app(sqlite))

        res = client.post("/api/chat/sessions", json={"model_id": "alice@gemini", "title": "夜の雑談"})
        assert res.status_code == 201
        assert res.json()["title"] == "夜の雑談"


# ---------------------------------------------------------------------------
# GET /api/chat/sessions/{session_id}
# ---------------------------------------------------------------------------

class TestGetSession:
    """セッション詳細取得エンドポイントのテスト。"""

    def test_returns_session_with_messages(self):
        """セッションとそのメッセージ一覧を返すこと。"""
        sid = "sess-1"
        s = _fake_session(sid=sid)
        msgs = [
            _fake_message(session_id=sid, role="user", content="hi"),
            _fake_message(session_id=sid, role="character", content="hello"),
        ]
        sqlite = MagicMock()
        sqlite.get_chat_session.return_value = s
        sqlite.list_chat_messages.return_value = msgs
        client = TestClient(_make_app(sqlite))

        res = client.get(f"/api/chat/sessions/{sid}")
        assert res.status_code == 200
        data = res.json()
        assert data["id"] == sid
        assert len(data["messages"]) == 2
        assert data["messages"][0]["role"] == "user"
        assert data["messages"][1]["role"] == "character"

    def test_returns_404_when_not_found(self):
        """存在しないセッションIDは 404 を返すこと。"""
        sqlite = MagicMock()
        sqlite.get_chat_session.return_value = None
        client = TestClient(_make_app(sqlite))

        res = client.get("/api/chat/sessions/no-such-id")
        assert res.status_code == 404

    def test_without_limit_returns_all_and_has_older_false(self):
        """limit 省略時は全件取得（store へ limit を渡さない）で has_older_messages=False。"""
        sid = "sess-1"
        sqlite = MagicMock()
        sqlite.get_chat_session.return_value = _fake_session(sid=sid)
        sqlite.list_chat_messages.return_value = [_fake_message(session_id=sid)]
        client = TestClient(_make_app(sqlite))

        res = client.get(f"/api/chat/sessions/{sid}")
        assert res.status_code == 200
        assert res.json()["has_older_messages"] is False
        sqlite.list_chat_messages.assert_called_once_with(sid)

    def test_limit_trims_window_and_reports_has_older(self):
        """limit=N は store へ N+1 件を要求し、余った 1 件を落として has_older_messages=True。"""
        sid = "sess-1"
        msgs = [_fake_message(session_id=sid, content=f"m{i}") for i in range(3)]
        sqlite = MagicMock()
        sqlite.get_chat_session.return_value = _fake_session(sid=sid)
        sqlite.list_chat_messages.return_value = list(msgs)
        client = TestClient(_make_app(sqlite))

        res = client.get(f"/api/chat/sessions/{sid}?limit=2")
        assert res.status_code == 200
        data = res.json()
        sqlite.list_chat_messages.assert_called_once_with(sid, limit=3, before_id=None)
        assert data["has_older_messages"] is True
        assert [m["content"] for m in data["messages"]] == ["m1", "m2"]

    def test_limit_with_no_overflow_reports_has_older_false(self):
        """ウィンドウが履歴全体を収めていれば has_older_messages=False。"""
        sid = "sess-1"
        sqlite = MagicMock()
        sqlite.get_chat_session.return_value = _fake_session(sid=sid)
        sqlite.list_chat_messages.return_value = [_fake_message(session_id=sid)]
        client = TestClient(_make_app(sqlite))

        res = client.get(f"/api/chat/sessions/{sid}?limit=5")
        assert res.json()["has_older_messages"] is False
        assert len(res.json()["messages"]) == 1

    def test_variant_info_attached_to_window_tail(self):
        """ウィンドウ表示でも末尾のキャラ応答に枝ナビ情報が付くこと。"""
        sid = "sess-1"
        user = _fake_message(session_id=sid, role="user")
        char = _fake_message(session_id=sid, role="character")
        sqlite = MagicMock()
        sqlite.get_chat_session.return_value = _fake_session(sid=sid)
        sqlite.list_chat_messages.return_value = [user, char]
        client = TestClient(_make_app(sqlite))
        # _make_app が「兄弟なし」を既定で入れるので、その後に上書きする
        sqlite.get_chat_variant_info.return_value = {"index": 2, "count": 3}

        res = client.get(f"/api/chat/sessions/{sid}?limit=10")
        tail = res.json()["messages"][-1]
        assert tail["variant_index"] == 2
        assert tail["variant_count"] == 3
        assert tail["variant_anchor_id"] == user.id
        sqlite.get_last_chat_message.assert_not_called()

    def test_variant_anchor_looked_up_outside_window(self):
        """ウィンドウがキャラ発話だけなら、起点ユーザ発話をウィンドウ外から引いて枝ナビを付けること。"""
        sid = "sess-1"
        chars = [_fake_message(session_id=sid, role="character") for _ in range(3)]
        user_outside = _fake_message(session_id=sid, role="user")
        sqlite = MagicMock()
        sqlite.get_chat_session.return_value = _fake_session(sid=sid)
        # limit=2 に対し 3 件返す → 先頭を落として has_older=True
        sqlite.list_chat_messages.return_value = list(chars)
        sqlite.get_last_chat_message.return_value = user_outside
        client = TestClient(_make_app(sqlite))
        sqlite.get_chat_variant_info.return_value = {"index": 0, "count": 2}

        res = client.get(f"/api/chat/sessions/{sid}?limit=2")
        data = res.json()
        assert data["has_older_messages"] is True
        sqlite.get_last_chat_message.assert_called_once_with(sid, role="user")
        assert data["messages"][-1]["variant_anchor_id"] == user_outside.id
        assert data["messages"][-1]["variant_count"] == 2

    def test_variant_anchor_not_looked_up_when_nothing_older(self):
        """手前が無い（セッション全体にユーザ発話が無い）ならウィンドウ外を引かないこと。"""
        sid = "sess-1"
        sqlite = MagicMock()
        sqlite.get_chat_session.return_value = _fake_session(sid=sid)
        sqlite.list_chat_messages.return_value = [_fake_message(session_id=sid, role="character")]
        client = TestClient(_make_app(sqlite))

        res = client.get(f"/api/chat/sessions/{sid}?limit=5")
        assert res.status_code == 200
        sqlite.get_last_chat_message.assert_not_called()
        assert "variant_anchor_id" not in res.json()["messages"][-1]


# ---------------------------------------------------------------------------
# GET /api/chat/sessions/{session_id}/messages（遡り読み込み）
# ---------------------------------------------------------------------------

class TestListMessages:
    """履歴ウィンドウの遡り読み込みエンドポイントのテスト。"""

    def test_returns_window_before_cursor(self):
        """before を store へ渡し、N+1 件の余りを落として has_older を返すこと。"""
        sid = "sess-1"
        msgs = [_fake_message(session_id=sid, content=f"m{i}") for i in range(3)]
        sqlite = MagicMock()
        sqlite.get_chat_session.return_value = _fake_session(sid=sid)
        sqlite.list_chat_messages.return_value = list(msgs)
        client = TestClient(_make_app(sqlite))

        res = client.get(f"/api/chat/sessions/{sid}/messages?limit=2&before=cursor-id")
        assert res.status_code == 200
        sqlite.list_chat_messages.assert_called_once_with(sid, limit=3, before_id="cursor-id")
        data = res.json()
        assert data["has_older"] is True
        assert [m["content"] for m in data["messages"]] == ["m1", "m2"]

    def test_last_page_has_older_false(self):
        """余りが無ければ has_older=False で、返った件数はそのまま。"""
        sid = "sess-1"
        sqlite = MagicMock()
        sqlite.get_chat_session.return_value = _fake_session(sid=sid)
        sqlite.list_chat_messages.return_value = [_fake_message(session_id=sid)]
        client = TestClient(_make_app(sqlite))

        res = client.get(f"/api/chat/sessions/{sid}/messages?limit=2&before=cursor-id")
        assert res.json() == {
            "messages": res.json()["messages"],
            "has_older": False,
        }
        assert len(res.json()["messages"]) == 1

    def test_unknown_cursor_returns_404(self):
        """store が ValueError（カーソル不在）を返したら 404。"""
        sid = "sess-1"
        sqlite = MagicMock()
        sqlite.get_chat_session.return_value = _fake_session(sid=sid)
        sqlite.list_chat_messages.side_effect = ValueError("message not found")
        client = TestClient(_make_app(sqlite))

        res = client.get(f"/api/chat/sessions/{sid}/messages?before=nope")
        assert res.status_code == 404

    def test_unknown_session_returns_404(self):
        """存在しないセッションは 404。"""
        sqlite = MagicMock()
        sqlite.get_chat_session.return_value = None
        client = TestClient(_make_app(sqlite))

        res = client.get("/api/chat/sessions/no-such/messages")
        assert res.status_code == 404


class TestLazyReasoning:
    """1on1 の reasoning の遅延取得（docs/spec/history_windowing.md「reasoning の遅延取得（1on1）」）。

    直近ウィンドウはデータ量の 8〜9 割が reasoning なので、ウィンドウ取得（limit 付きの
    GET /sessions/{id}・遡りの GET .../messages）では中身を載せず、見出し用の
    reasoning_parts（想起・スケッチの有無）だけを載せる。中身は推論ブロックを開いたときに
    GET .../messages/{id}/reasoning で取る。全件取得（エクスポート・/v1 互換）は従来どおり中身を載せる。
    """

    _REASONING = "[identity] 覚えていること  (score: 0.80)\n⟦thread⟧ [topic] 話の続き\n今日は何を話そう"

    def _client_with(self, reasoning):
        sid = "sess-1"
        sqlite = MagicMock()
        sqlite.get_chat_session.return_value = _fake_session(sid=sid)
        msg = _fake_message(mid="m1", session_id=sid, role="character", content="やあ")
        msg.reasoning = reasoning
        sqlite.list_chat_messages.return_value = [msg]
        return sid, sqlite, TestClient(_make_app(sqlite))

    def test_window_omits_reasoning_and_sends_parts(self):
        """limit 付きのセッション取得は reasoning を載せず、想起・スケッチの有無だけを返す。"""
        sid, _, client = self._client_with(self._REASONING)
        (m,) = client.get(f"/api/chat/sessions/{sid}?limit=10").json()["messages"]
        assert "reasoning" not in m
        assert m["reasoning_parts"] == {"recall": True, "sketch": True}

    def test_older_page_omits_reasoning(self):
        """遡りのページも同じく中身を載せない。"""
        sid, _, client = self._client_with("[user] 呼び名  (score: 0.50)")
        (m,) = client.get(f"/api/chat/sessions/{sid}/messages?limit=10").json()["messages"]
        assert "reasoning" not in m
        assert m["reasoning_parts"] == {"recall": True, "sketch": False}

    def test_full_fetch_keeps_reasoning(self):
        """limit 無しの全件取得（エクスポート）は従来どおり中身を載せ、parts は付けない。"""
        sid, _, client = self._client_with(self._REASONING)
        (m,) = client.get(f"/api/chat/sessions/{sid}").json()["messages"]
        assert m["reasoning"] == self._REASONING
        assert "reasoning_parts" not in m

    def test_no_reasoning_sends_neither(self):
        """reasoning の無い行は reasoning も parts も載せない（見出しを出さない）。"""
        sid, _, client = self._client_with(None)
        (m,) = client.get(f"/api/chat/sessions/{sid}?limit=10").json()["messages"]
        assert "reasoning" not in m and "reasoning_parts" not in m

    def test_reasoning_endpoint_returns_one(self):
        """推論ブロックを開いたときの取得口は 1 件の reasoning を返す。"""
        sqlite = MagicMock()
        sqlite.get_chat_message_reasoning.return_value = (True, self._REASONING)
        client = TestClient(_make_app(sqlite))
        res = client.get("/api/chat/sessions/sess-1/messages/m1/reasoning")
        assert res.status_code == 200
        assert res.json() == {"reasoning": self._REASONING}
        sqlite.get_chat_message_reasoning.assert_called_once_with("sess-1", "m1")

    def test_reasoning_endpoint_404_for_unknown_message(self):
        """そのセッションに無いメッセージは 404。"""
        sqlite = MagicMock()
        sqlite.get_chat_message_reasoning.return_value = (False, None)
        client = TestClient(_make_app(sqlite))
        assert client.get("/api/chat/sessions/sess-1/messages/nope/reasoning").status_code == 404


# ---------------------------------------------------------------------------
# PATCH /api/chat/sessions/{session_id}
# ---------------------------------------------------------------------------

class TestUpdateSession:
    """セッションタイトル更新エンドポイントのテスト。"""

    def test_updates_title(self):
        """タイトルを更新してセッション情報を返すこと。"""
        s = _fake_session(sid="sess-1", title="新しいタイトル")
        sqlite = MagicMock()
        sqlite.update_chat_session.return_value = s
        client = TestClient(_make_app(sqlite))

        res = client.patch("/api/chat/sessions/sess-1", json={"title": "新しいタイトル"})
        assert res.status_code == 200
        assert res.json()["title"] == "新しいタイトル"

    def test_returns_404_when_not_found(self):
        """存在しないセッションの更新は 404 を返すこと。"""
        sqlite = MagicMock()
        sqlite.update_chat_session.return_value = None
        client = TestClient(_make_app(sqlite))

        res = client.patch("/api/chat/sessions/no-such-id", json={"title": "x"})
        assert res.status_code == 404


# ---------------------------------------------------------------------------
# DELETE /api/chat/sessions/{session_id}
# ---------------------------------------------------------------------------

class TestDeleteSession:
    """セッション削除エンドポイントのテスト。"""

    def test_deletes_session_returns_204(self):
        """セッション削除に成功し HTTP 204 を返すこと。"""
        sqlite = MagicMock()
        sqlite.delete_chat_session.return_value = ["m1"]
        client = TestClient(_make_app(sqlite))

        res = client.delete("/api/chat/sessions/sess-1")
        assert res.status_code == 204

    def test_drops_chat_turns_of_deleted_messages(self):
        """消したメッセージは LanceDB chat_turns からも消えること。

        残すと、画面から消えた発話が power_recall の会話履歴想起にだけ出てくる。
        """
        sqlite = MagicMock()
        sqlite.delete_chat_session.return_value = ["m1", "m2"]
        app = _make_app(sqlite)

        TestClient(app).delete("/api/chat/sessions/sess-1")

        app.state.vector_store.delete_chat_turns.assert_called_once_with(["m1", "m2"])

    def test_empty_session_returns_204_without_touching_vectors(self):
        """メッセージ0件のセッションも 204 で消え、ベクトルには触らないこと。

        空リストを「見つからない」と取り違えて 404 にしないことの確認。
        """
        sqlite = MagicMock()
        sqlite.delete_chat_session.return_value = []
        app = _make_app(sqlite)

        res = TestClient(app).delete("/api/chat/sessions/sess-1")

        assert res.status_code == 204
        app.state.vector_store.delete_chat_turns.assert_not_called()

    def test_returns_404_when_not_found(self):
        """存在しないセッションの削除は 404 を返すこと。"""
        sqlite = MagicMock()
        sqlite.delete_chat_session.return_value = None
        app = _make_app(sqlite)
        client = TestClient(app)

        res = client.delete("/api/chat/sessions/no-such-id")
        assert res.status_code == 404
        app.state.vector_store.delete_chat_turns.assert_not_called()


# ---------------------------------------------------------------------------
# POST /api/chat/sessions/{session_id}/messages/stream  (SSEストリーミング)
# ---------------------------------------------------------------------------

class TestStreamMessage:
    """SSEストリーミングエンドポイントのテスト。"""

    def _make_sqlite_for_stream(self, sid):
        """ストリーミングテスト用のモック sqlite を構築する内部ヘルパー。

        キャラクター・プリセット・設定の取得をすべてモックし、
        実際の DB アクセスが発生しないようにする。
        """
        session = _fake_session(sid=sid, model_id="alice@gemini")
        user_msg = _fake_message(session_id=sid, role="user", content="こんにちは")
        char_msg = _fake_message(session_id=sid, role="character", content="やあ！")

        character = MagicMock()
        character.id = "char-1"
        character.name = "alice"
        character.system_prompt_block1 = ""
        character.meta_instructions = ""
        # 応答可能性ゲートは away_until を最初に datetime と比較する。MagicMock のままだと
        # 比較できないので「離席していない」を明示する（ゲートを素通りして即時応答させる）。
        character.away_until = None

        preset = MagicMock()
        preset.id = "preset-1"
        preset.provider = "anthropic"
        preset.model_id = "claude-sonnet-4-6"
        preset.thinking_level = "default"

        sqlite = MagicMock()
        sqlite.get_chat_session.return_value = session
        sqlite.create_chat_message.side_effect = [user_msg, char_msg]
        sqlite.list_chat_messages.return_value = [user_msg]
        sqlite.get_character_by_name.return_value = character
        sqlite.get_character.return_value = character
        sqlite.get_model_preset_by_name.return_value = preset
        sqlite.get_model_preset.return_value = preset
        sqlite.get_all_settings.return_value = {"enable_time_awareness": "false"}
        sqlite.get_chat_session.return_value = session
        sqlite.update_chat_session.return_value = session
        sqlite.set_setting.return_value = None

        return sqlite, user_msg, char_msg

    def test_stream_returns_text_event_stream_content_type(self):
        """Content-Type が text/event-stream であること。"""
        sid = str(uuid.uuid4())
        sqlite, _, _ = self._make_sqlite_for_stream(sid)

        # execute_stream() は型付きタプルをyieldする
        async def fake_stream(_request):
            yield ("text", "chunk1")
            yield ("text", "chunk2")

        chat_service = MagicMock()
        chat_service.execute_stream = fake_stream

        memory_manager = MagicMock()
        memory_manager.recall_inscribed_memory.return_value = []

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr("backend.lib.debug_logger.ChotgorLogger.log_front_output", lambda *_: None)
            client = TestClient(_make_app(sqlite, chat_service, memory_manager))
            res = client.post(
                f"/api/chat/sessions/{sid}/messages/stream",
                json={"content": "こんにちは"},
            )

        assert "text/event-stream" in res.headers.get("content-type", "")

    def test_stream_returns_404_for_missing_session(self):
        """存在しないセッションへのストリーミング送信は 404 を返すこと。"""
        sqlite = MagicMock()
        sqlite.get_chat_session.return_value = None
        client = TestClient(_make_app(sqlite))

        res = client.post(
            "/api/chat/sessions/no-such-id/messages/stream",
            json={"content": "test"},
        )
        assert res.status_code == 404

    def test_stream_emits_chunk_and_done_events(self):
        """SSEストリームがchunkイベントとdoneイベントを含むこと。"""
        sid = str(uuid.uuid4())
        sqlite, user_msg, char_msg = self._make_sqlite_for_stream(sid)

        # execute_stream() は型付きタプルをyieldする
        async def fake_stream(_request):
            yield ("text", "やあ！")

        chat_service = MagicMock()
        chat_service.execute_stream = fake_stream

        memory_manager = MagicMock()
        memory_manager.recall_inscribed_memory.return_value = []

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr("backend.lib.debug_logger.ChotgorLogger.log_front_output", lambda *_: None)
            client = TestClient(_make_app(sqlite, chat_service, memory_manager))
            res = client.post(
                f"/api/chat/sessions/{sid}/messages/stream",
                json={"content": "こんにちは"},
            )

        body = res.text
        events = []
        for line in body.splitlines():
            if line.startswith("data: "):
                events.append(json.loads(line[6:]))

        types = [e["type"] for e in events]
        assert "chunk" in types
        assert "done" in types

        done_event = next(e for e in events if e["type"] == "done")
        assert "user_message" in done_event
        assert "character_message" in done_event

    def _make_sqlite_for_auto_title(self, sid, session_title="新しいチャット", pre_existing_messages=None):
        """自動タイトルテスト専用のモック sqlite を構築する内部ヘルパー。

        create_chat_message が渡された message_id を id として持つオブジェクトを返すよう
        side_effect を設定する。これにより、エンドポイント内の
        ``history = [m for m in history_before if m.id != user_msg_id]``
        のフィルタが正しく機能し、初回メッセージ時に history が空になる。

        :param sid: セッション ID
        :param session_title: セッションの初期タイトル
        :param pre_existing_messages: 事前に存在するメッセージのリスト（2回目以降の検証用）
        """
        session = _fake_session(sid=sid, model_id="alice@gemini", title=session_title)

        # 保存済みメッセージを追跡するリスト（pre_existing_messages で初期化）
        saved_messages = list(pre_existing_messages or [])

        def fake_create_message(message_id, session_id, role, content, **kwargs):
            """呼び出し時に渡された message_id を id として持つメッセージモックを返す。"""
            msg = _fake_message(mid=message_id, session_id=session_id, role=role, content=content)
            saved_messages.append(msg)
            return msg

        def fake_list_messages(session_id):
            """create_chat_message で保存されたメッセージをそのまま返す。"""
            return list(saved_messages)

        character = MagicMock()
        character.id = "char-1"
        character.name = "alice"
        character.system_prompt_block1 = ""
        character.meta_instructions = ""
        # 応答可能性ゲートは away_until を最初に datetime と比較する。MagicMock のままだと
        # 比較できないので「離席していない」を明示する（ゲートを素通りして即時応答させる）。
        character.away_until = None

        preset = MagicMock()
        preset.id = "preset-1"
        preset.provider = "anthropic"
        preset.model_id = "claude-sonnet-4-6"
        preset.thinking_level = "default"

        sqlite = MagicMock()
        sqlite.get_chat_session.return_value = session
        sqlite.create_chat_message.side_effect = fake_create_message
        sqlite.list_chat_messages.side_effect = fake_list_messages
        sqlite.get_character_by_name.return_value = character
        sqlite.get_character.return_value = character
        sqlite.get_model_preset_by_name.return_value = preset
        sqlite.get_model_preset.return_value = preset
        sqlite.get_all_settings.return_value = {"enable_time_awareness": "false"}
        sqlite.update_chat_session.return_value = session
        sqlite.set_setting.return_value = None

        return sqlite

    def _run_stream(self, sid, content, sqlite):
        """ストリーミングエンドポイントを呼び出す共通ヘルパー。"""
        async def fake_stream(_request):
            yield ("text", "応答")

        chat_service = MagicMock()
        chat_service.execute_stream = fake_stream
        memory_manager = MagicMock()
        memory_manager.recall_inscribed_memory.return_value = []

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr("backend.lib.debug_logger.ChotgorLogger.log_front_output", lambda *_: None)
            client = TestClient(_make_app(sqlite, chat_service, memory_manager))
            client.post(
                f"/api/chat/sessions/{sid}/messages/stream",
                json={"content": content},
            )

    def test_auto_title_set_on_first_message(self):
        """初回メッセージ送信時にセッションタイトルが自動設定されること。

        バグ修正確認: sse_generator 完了後の update_chat_session が
        古い session.title（"新しいチャット"）で上書きせず、
        effective_title（auto_title）を使うこと。
        修正前は session オブジェクトのキャプチャにより "新しいチャット" が
        最終更新で再セットされていた。
        """
        sid = str(uuid.uuid4())
        sqlite = self._make_sqlite_for_auto_title(sid)

        self._run_stream(sid, "おはよう、今日もよろしく！", sqlite)

        all_calls = sqlite.update_chat_session.call_args_list
        assert len(all_calls) >= 1

        # どの呼び出しにも "新しいチャット" が title として渡されていないこと
        for call in all_calls:
            title = call.kwargs.get("title")
            if title is not None:
                assert title != "新しいチャット", (
                    f"update_chat_session に古い title が渡された: {call}"
                )

    def test_auto_title_truncated_to_30_chars(self):
        """30文字を超えるメッセージは先頭30文字でタイトルが設定されること。"""
        sid = str(uuid.uuid4())
        sqlite = self._make_sqlite_for_auto_title(sid)

        long_message = "あ" * 50  # 50文字のメッセージ
        self._run_stream(sid, long_message, sqlite)

        # 自動タイトル設定呼び出し（最初の update_chat_session）を確認する
        first_call = sqlite.update_chat_session.call_args_list[0]
        title = first_call.kwargs.get("title")
        assert title is not None
        assert len(title) == 30
        assert title == "あ" * 30

    def test_auto_title_replaces_newlines(self):
        """メッセージ中の改行はスペースに置換されてタイトルに設定されること。"""
        sid = str(uuid.uuid4())
        sqlite = self._make_sqlite_for_auto_title(sid)

        self._run_stream(sid, "一行目\n二行目\n三行目", sqlite)

        first_call = sqlite.update_chat_session.call_args_list[0]
        title = first_call.kwargs.get("title")
        assert title is not None
        assert "\n" not in title
        assert title == "一行目 二行目 三行目"

    def test_auto_title_not_set_on_second_message(self):
        """2回目以降のメッセージ送信ではタイトルが変更されないこと。

        既にタイトルが設定済みのセッション（history に既存メッセージあり）では
        自動タイトルのロジックが発動せず、既存タイトルが保持されることを確認する。
        """
        sid = str(uuid.uuid4())
        # 既存メッセージ1件（キャラクター応答）を事前にセットしておく
        existing_msg = _fake_message(
            mid="existing-char-msg",
            session_id=sid,
            role="character",
            content="前の返事",
        )
        sqlite = self._make_sqlite_for_auto_title(
            sid,
            session_title="昨日の話の続き",
            pre_existing_messages=[existing_msg],
        )

        self._run_stream(sid, "続きの話題を始めよう", sqlite)

        # 全 update_chat_session 呼び出しで title が既存タイトルのまま保たれること
        for call in sqlite.update_chat_session.call_args_list:
            title = call.kwargs.get("title")
            if title is not None:
                assert title == "昨日の話の続き", (
                    f"2回目のメッセージでタイトルが変わってしまった: {call}"
                )


# ---------------------------------------------------------------------------
# POST /api/chat/sessions/{session_id}/messages/stream （引き直し / regenerate_from）
# ---------------------------------------------------------------------------

class TestStreamMessageRegenerate:
    """引き直し（再生成）経路のテスト。

    検証したいのは「新しい応答が確定するまで旧応答を消さない」という置き換えの原子性。
    フロントが先に消していた旧実装では、モデルがエラーを返した瞬間に元の応答が DB ごと
    失われ、引き直しガチャを外すと直前の応答を取り戻せなくなっていた。
    ここでは (1) 発話を作り直さないこと (2) 旧応答の削除が応答確定の直前にだけ走ること
    (3) エラー時には何も消えないこと (4) 旧ターンが履歴・本文に混ざらないこと を押さえる。
    """

    def _make_sqlite(self, sid):
        """「ユーザ発話 u1 → キャラ応答 c1」が保存済みのセッションを模した sqlite モック。

        u1 を起点に引き直す状況を作る。create_chat_message / delete_chat_messages_from /
        archive_chat_messages_as_variant は呼び出し順を calls に記録し、置き換えが
        「退避（または削除）→ 保存」の順で起きることをテスト側から検証できるようにする。
        退避された行は本物のストアと同じく本線（saved）から消える。

        Returns:
            (sqlite モック, u1, c1, 保存済みメッセージのリスト, 呼び出し順の記録)
        """
        session = _fake_session(sid=sid, model_id="alice@gemini", title="既存タイトル")
        u1 = _fake_message(mid="u1", session_id=sid, role="user", content="こんにちは")
        c1 = _fake_message(mid="c1", session_id=sid, role="character", content="旧応答")
        c1.character_name = "alice"

        saved = [u1, c1]
        calls = []

        def fake_create_message(message_id, session_id, role, content, **kwargs):
            calls.append(("create", role))
            msg = _fake_message(mid=message_id, session_id=session_id, role=role, content=content)
            saved.append(msg)
            return msg

        def fake_delete_from(session_id, message_id):
            calls.append(("delete", message_id))
            ids = [m.id for m in saved]
            if message_id not in ids:
                return None
            del saved[ids.index(message_id):]
            return ids[ids.index(message_id):]

        character = MagicMock()
        character.id = "char-1"
        character.name = "alice"
        character.system_prompt_block1 = ""
        character.meta_instructions = ""
        # 応答可能性ゲートは away_until を最初に datetime と比較する。MagicMock のままだと
        # 比較できないので「離席していない」を明示する（ゲートを素通りして即時応答させる）。
        character.away_until = None

        def fake_archive(session_id, anchor_message_id):
            calls.append(("archive", anchor_message_id))
            ids = [m.id for m in saved]
            tail = saved[ids.index(anchor_message_id) + 1:]
            del saved[ids.index(anchor_message_id) + 1:]
            return [m.id for m in tail]

        preset = MagicMock()
        preset.id = "preset-1"
        preset.provider = "anthropic"
        preset.model_id = "claude-sonnet-4-6"
        preset.thinking_level = "default"

        sqlite = MagicMock()
        sqlite.get_chat_session.return_value = session
        sqlite.create_chat_message.side_effect = fake_create_message
        sqlite.delete_chat_messages_from.side_effect = fake_delete_from
        sqlite.archive_chat_messages_as_variant.side_effect = fake_archive
        sqlite.list_chat_messages.side_effect = lambda session_id: list(saved)
        sqlite.get_character_by_name.return_value = character
        sqlite.get_character.return_value = character
        sqlite.get_model_preset_by_name.return_value = preset
        sqlite.get_model_preset.return_value = preset
        sqlite.get_all_settings.return_value = {"enable_time_awareness": "false"}
        sqlite.update_chat_session.return_value = session
        sqlite.set_setting.return_value = None

        return sqlite, u1, c1, saved, calls

    def _post(self, sid, sqlite, body, fake_stream):
        """ストリーミングエンドポイントを叩く共通ヘルパー。"""
        chat_service = MagicMock()
        chat_service.execute_stream = fake_stream
        memory_manager = MagicMock()
        memory_manager.recall_inscribed_memory.return_value = []

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr("backend.lib.debug_logger.ChotgorLogger.log_front_output", lambda *_: None)
            client = TestClient(_make_app(sqlite, chat_service, memory_manager))
            return client.post(f"/api/chat/sessions/{sid}/messages/stream", json=body)

    @staticmethod
    def _events(res):
        """SSE レスポンスボディをイベント辞書のリストへ変換する。"""
        return [
            json.loads(line[6:])
            for line in res.text.splitlines()
            if line.startswith("data: ")
        ]

    def test_reuses_existing_user_message(self):
        """引き直しではユーザ発話を作り直さず、既存の発話をそのまま返すこと。"""
        sid = str(uuid.uuid4())
        sqlite, _u1, _c1, _saved, _calls = self._make_sqlite(sid)

        async def fake_stream(_request):
            yield ("text", "新応答")

        res = self._post(
            sid, sqlite, {"content": "こんにちは", "regenerate_from": "u1"}, fake_stream
        )

        done = next(e for e in self._events(res) if e["type"] == "done")
        assert done["user_message"]["id"] == "u1"
        # 新規保存はキャラ応答の1件だけ（ユーザ発話は再 INSERT されない）
        roles = [c.kwargs["role"] for c in sqlite.create_chat_message.call_args_list]
        assert roles == ["character"]

    def test_replaces_old_response_only_after_response_settles(self):
        """旧応答の退避が、新しい応答の保存直前に1回だけ走ること（置き換えの原子性）。

        最新ターンの引き直しなので、旧応答は物理削除ではなく退避される
        （◀ ▶ で選び直せるように残す）。
        """
        sid = str(uuid.uuid4())
        sqlite, _u1, _c1, saved, calls = self._make_sqlite(sid)

        async def fake_stream(_request):
            yield ("text", "新応答")

        self._post(
            sid, sqlite, {"content": "こんにちは", "regenerate_from": "u1"}, fake_stream
        )

        assert calls == [("archive", "u1"), ("create", "character")]
        sqlite.delete_chat_messages_from.assert_not_called()
        assert [m.id for m in saved][0] == "u1"
        assert [m.content for m in saved] == ["こんにちは", "新応答"]

    def test_keeps_old_response_when_model_errors(self):
        """モデルがエラーを返したら、旧応答も発話も一切消えない・増えないこと。

        これが本経路の存在理由。引き直しを外しても直前の応答が残るので、
        ユーザは発話を編集し直さずにもう一度引き直せる。
        """
        sid = str(uuid.uuid4())
        sqlite, _u1, _c1, saved, calls = self._make_sqlite(sid)

        async def failing_stream(_request):
            raise RuntimeError("模擬的なモデル側エラー")
            yield ("text", "")  # async generator にするための到達しない yield

        res = self._post(
            sid, sqlite, {"content": "こんにちは", "regenerate_from": "u1"}, failing_stream
        )

        types = [e["type"] for e in self._events(res)]
        assert "error" in types
        assert "done" not in types
        assert calls == []
        sqlite.delete_chat_messages_from.assert_not_called()
        sqlite.archive_chat_messages_as_variant.assert_not_called()
        sqlite.create_chat_message.assert_not_called()
        assert [m.id for m in saved] == ["u1", "c1"]

    def test_keeps_old_response_when_provider_returns_error(self):
        """プロバイダーがエラー文（provider_error）を返したときも、旧応答を残して失敗を返すこと。

        2026-12-10 棚卸し #5: 1on1 では provider_error を text として保存する方針のため、
        引き直し中のエラーも「新しい応答」とみなされ、旧応答がエラー文に置き換わっていた。
        引き直しに限り、エラーを保存せず error イベントで返す（フロントは伏せた旧応答を戻す）。
        """
        sid = str(uuid.uuid4())
        sqlite, _u1, _c1, saved, calls = self._make_sqlite(sid)

        async def provider_error_stream(_request):
            yield ("provider_error", "[Error: APIError: overloaded]")

        res = self._post(
            sid, sqlite, {"content": "こんにちは", "regenerate_from": "u1"}, provider_error_stream
        )

        events = self._events(res)
        errors = [e for e in events if e["type"] == "error"]
        assert errors and "overloaded" in errors[0]["message"]
        assert "done" not in [e["type"] for e in events]
        assert calls == []
        sqlite.create_chat_message.assert_not_called()
        assert [m.id for m in saved] == ["u1", "c1"]

    def test_normal_send_still_saves_provider_error_as_text(self):
        """通常送信（引き直しでない）では、従来どおりエラー文をキャラ発話として保存すること。"""
        sid = str(uuid.uuid4())
        sqlite, _u1, _c1, _saved, _calls = self._make_sqlite(sid)

        async def provider_error_stream(_request):
            yield ("provider_error", "[Error: APIError: overloaded]")

        res = self._post(sid, sqlite, {"content": "もう一回"}, provider_error_stream)

        done = next(e for e in self._events(res) if e["type"] == "done")
        assert "overloaded" in done["character_message"]["content"]

    def test_falls_back_to_delete_when_not_latest_turn(self):
        """退避できない（最新ターンでない）引き直しは、従来どおり物理削除に切り替わること。

        過去の応答からの引き直しは下流ごと巻き戻る操作で、枝ナビ（最新ターン限定）の
        対象外。ストアが None を返したら delete_chat_messages_from へ落ちる。
        """
        sid = str(uuid.uuid4())
        sqlite, _u1, _c1, saved, calls = self._make_sqlite(sid)

        def refuse_archive(session_id, anchor_message_id):
            calls.append(("archive", anchor_message_id))
            return None

        sqlite.archive_chat_messages_as_variant.side_effect = refuse_archive

        async def fake_stream(_request):
            yield ("text", "新応答")

        self._post(
            sid, sqlite, {"content": "こんにちは", "regenerate_from": "u1"}, fake_stream
        )

        assert calls == [("archive", "u1"), ("delete", "c1"), ("create", "character")]
        assert [m.content for m in saved] == ["こんにちは", "新応答"]

    def test_fallback_delete_drops_chat_turns(self):
        """物理削除フォールバックで消えた旧応答も LanceDB chat_turns から消えること。

        退避経路だけでなく、過去ターンからの引き直しでも旧応答が想起に残らないようにする。
        """
        sid = str(uuid.uuid4())
        sqlite, _u1, _c1, _saved, _calls = self._make_sqlite(sid)
        sqlite.archive_chat_messages_as_variant.side_effect = lambda *_: None

        async def fake_stream(_request):
            yield ("text", "新応答")

        chat_service = MagicMock()
        chat_service.execute_stream = fake_stream
        memory_manager = MagicMock()
        memory_manager.recall_inscribed_memory.return_value = []
        app = _make_app(sqlite, chat_service, memory_manager)

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr("backend.lib.debug_logger.ChotgorLogger.log_front_output", lambda *_: None)
            TestClient(app).post(
                f"/api/chat/sessions/{sid}/messages/stream",
                json={"content": "こんにちは", "regenerate_from": "u1"},
            )

        app.state.vector_store.delete_chat_turns.assert_any_call(["c1"])

    def test_done_event_carries_variant_info(self):
        """兄弟の応答があれば、done のキャラ応答に枝ナビ情報が載ること。

        フロントはこれを見て ◀ n/m ▶ を出す。追加リクエストなしで出せるよう
        done に埋め込む。_make_app が既定 return_value=None を入れるので
        side_effect で上書きする。
        """
        sid = str(uuid.uuid4())
        sqlite, _u1, _c1, _saved, _calls = self._make_sqlite(sid)
        sqlite.get_chat_variant_info.side_effect = lambda *_: {"index": 2, "count": 2}

        async def fake_stream(_request):
            yield ("text", "新応答")

        res = self._post(
            sid, sqlite, {"content": "こんにちは", "regenerate_from": "u1"}, fake_stream
        )

        done = next(e for e in self._events(res) if e["type"] == "done")
        cm = done["character_message"]
        assert (cm["variant_index"], cm["variant_count"]) == (2, 2)
        assert cm["variant_anchor_id"] == "u1"

    def test_replaced_turn_is_excluded_from_prompt(self):
        """引き直し対象の旧応答は履歴に混ざらず、本文は保存済み発話が使われること。

        旧ターンは DB に残したまま引き直すため、履歴から明示的に外さないと
        「同じ発話が2回続く」プロンプトになってしまう。
        本文はフロントが送る content ではなく保存済み発話を正とする。
        """
        sid = str(uuid.uuid4())
        sqlite, _u1, _c1, _saved, _calls = self._make_sqlite(sid)
        captured = []

        async def fake_stream(request):
            captured.append(request)
            yield ("text", "新応答")

        self._post(
            sid,
            sqlite,
            {"content": "フロントが送ってきた別の本文", "regenerate_from": "u1"},
            fake_stream,
        )

        contents = [str(m.content) for m in captured[0].messages]
        assert not any("旧応答" in c for c in contents)
        assert contents[-1] == "こんにちは"
        assert not any("フロントが送ってきた別の本文" in c for c in contents)

    def test_unknown_regenerate_from_returns_404(self):
        """存在しないメッセージIDを起点に指定したら 404 を返すこと。"""
        sid = str(uuid.uuid4())
        sqlite, _u1, _c1, _saved, _calls = self._make_sqlite(sid)

        async def fake_stream(_request):
            yield ("text", "新応答")

        res = self._post(
            sid, sqlite, {"content": "こんにちは", "regenerate_from": "no-such-id"}, fake_stream
        )
        assert res.status_code == 404

    def test_regenerate_from_character_message_returns_400(self):
        """キャラクター発話を起点に指定したら 400 を返すこと。

        引き直しの起点は必ずユーザ発話（＝その発話への応答を引き直す）。
        キャラ発話を起点にすると発話そのものが履歴から落ちるため、入口で弾く。
        """
        sid = str(uuid.uuid4())
        sqlite, _u1, _c1, _saved, _calls = self._make_sqlite(sid)

        async def fake_stream(_request):
            yield ("text", "新応答")

        res = self._post(
            sid, sqlite, {"content": "こんにちは", "regenerate_from": "c1"}, fake_stream
        )
        assert res.status_code == 400


# ---------------------------------------------------------------------------
# POST /api/chat/sessions/{session_id}/variants/activate （1on1 レスポンスガチャ）
# ---------------------------------------------------------------------------

class TestActivateVariant:
    """最新ターンの応答を ◀ ▶ で切り替える API のテスト。

    docs/spec/chat_turn_variants.md。切替の実体（退避・復元・封筒）はストアの
    責務なのでここではモックし、API 層の責務である
    (1) 最新ターン以外・範囲外は 400 で弾く
    (2) 戻した応答を枝ナビ情報付きで返す
    (3) ベクトルを本線に揃える（退避分を削除し、戻した分を再登録）
    を押さえる。
    """

    def _sqlite(self, sid, activate_result):
        sqlite = MagicMock()
        sqlite.get_chat_session.return_value = _fake_session(sid=sid)
        sqlite.activate_chat_variant.return_value = activate_result
        sqlite.get_setting.return_value = "ユーザ"
        return sqlite

    def _post(self, app, sid, index):
        return TestClient(app).post(
            f"/api/chat/sessions/{sid}/variants/activate",
            json={"anchor_message_id": "u1", "index": index},
        )

    def test_returns_restored_messages_with_variant_info(self):
        """切替後の応答が、枝ナビ情報付きで返ること。"""
        sid = str(uuid.uuid4())
        restored = _fake_message(mid="c1", session_id=sid, role="character", content="前の応答")
        sqlite = self._sqlite(sid, (["c2"], [restored]))
        app = _make_app(sqlite)
        sqlite.get_chat_variant_info.side_effect = lambda *_: {"index": 1, "count": 2}

        res = self._post(app, sid, 1)

        assert res.status_code == 200
        msgs = res.json()["messages"]
        assert [m["id"] for m in msgs] == ["c1"]
        assert (msgs[0]["variant_index"], msgs[0]["variant_count"]) == (1, 2)
        sqlite.activate_chat_variant.assert_called_once_with(sid, "u1", 1)

    def test_syncs_vectors_after_switch(self):
        """退避した応答はベクトルから消え、戻した応答は再登録されること。

        選ばれなかった応答が想起（power_recall）に出てこないようにするため。
        """
        sid = str(uuid.uuid4())
        restored = _fake_message(mid="c1", session_id=sid, role="character", content="前の応答")
        app = _make_app(self._sqlite(sid, (["c2"], [restored])))
        indexed = []

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(
                chat_module, "index_message_sync",
                lambda m, *_args, **_kw: indexed.append(m.id),
            )
            mp.setattr(chat_module, "get_participant_char_ids", lambda *_: ["char-1"])
            self._post(app, sid, 1)

        app.state.vector_store.delete_chat_turns.assert_called_once_with(["c2"])
        assert indexed == ["c1"]

    def test_already_active_variant_skips_vector_sync(self):
        """本線にいる枝を指定したら何も動かさない（ベクトルも触らない）こと。"""
        sid = str(uuid.uuid4())
        current = _fake_message(mid="c2", session_id=sid, role="character", content="今の応答")
        app = _make_app(self._sqlite(sid, ([], [current])))

        res = self._post(app, sid, 2)

        assert res.status_code == 200
        app.state.vector_store.delete_chat_turns.assert_not_called()

    def test_not_latest_turn_returns_400(self):
        """最新ターン以外・範囲外の指定（ストアが None）は 400 を返すこと。"""
        sid = str(uuid.uuid4())
        app = _make_app(self._sqlite(sid, None))
        assert self._post(app, sid, 9).status_code == 400

    def test_unknown_session_returns_404(self):
        """存在しないセッションは 404 を返すこと。"""
        sqlite = MagicMock()
        sqlite.get_chat_session.return_value = None
        assert self._post(_make_app(sqlite), "no-such", 1).status_code == 404


# ---------------------------------------------------------------------------
# DELETE /api/chat/sessions/{session_id}/messages/from/{message_id}
# ---------------------------------------------------------------------------

class TestDeleteMessagesFrom:
    """指定メッセージ以降削除エンドポイントのテスト。

    ユーザメッセージ編集・キャラクター応答再生成の前処理として呼ばれる
    DELETE エンドポイントの正常系・異常系を検証する。
    """

    def test_returns_204_on_success(self):
        """削除成功時に HTTP 204 を返すこと。"""
        session = _fake_session(sid="sess-1")
        sqlite = MagicMock()
        sqlite.get_chat_session.return_value = session
        sqlite.delete_chat_messages_from.return_value = ["msg-1"]
        client = TestClient(_make_app(sqlite))

        res = client.delete("/api/chat/sessions/sess-1/messages/from/msg-1")

        assert res.status_code == 204

    def test_drops_chat_turns_of_deleted_messages(self):
        """編集・末尾削除で消えたメッセージは LanceDB chat_turns からも消えること。"""
        session = _fake_session(sid="sess-1")
        sqlite = MagicMock()
        sqlite.get_chat_session.return_value = session
        sqlite.delete_chat_messages_from.return_value = ["msg-1", "msg-2"]
        app = _make_app(sqlite)

        TestClient(app).delete("/api/chat/sessions/sess-1/messages/from/msg-1")

        app.state.vector_store.delete_chat_turns.assert_called_once_with(["msg-1", "msg-2"])

    def test_calls_delete_with_correct_args(self):
        """sqlite.delete_chat_messages_from が正しい引数で呼ばれること。"""
        session = _fake_session(sid="sess-1")
        sqlite = MagicMock()
        sqlite.get_chat_session.return_value = session
        sqlite.delete_chat_messages_from.return_value = ["msg-abc"]
        client = TestClient(_make_app(sqlite))

        client.delete("/api/chat/sessions/sess-1/messages/from/msg-abc")

        sqlite.delete_chat_messages_from.assert_called_once_with("sess-1", "msg-abc")

    def test_returns_404_when_session_not_found(self):
        """セッションが存在しない場合は 404 を返すこと。"""
        sqlite = MagicMock()
        sqlite.get_chat_session.return_value = None
        client = TestClient(_make_app(sqlite))

        res = client.delete("/api/chat/sessions/no-such-sess/messages/from/msg-1")

        assert res.status_code == 404
        # セッションが存在しない場合は delete_chat_messages_from を呼ばないこと
        sqlite.delete_chat_messages_from.assert_not_called()

    def test_returns_404_when_message_not_found(self):
        """メッセージが存在しない場合は 404 を返すこと。"""
        session = _fake_session(sid="sess-1")
        sqlite = MagicMock()
        sqlite.get_chat_session.return_value = session
        sqlite.delete_chat_messages_from.return_value = None
        app = _make_app(sqlite)
        client = TestClient(app)

        res = client.delete("/api/chat/sessions/sess-1/messages/from/no-such-msg")

        assert res.status_code == 404
        app.state.vector_store.delete_chat_turns.assert_not_called()


class TestStreamNoReply:
    """通常の 1on1 送信で、言葉を返さないターンがバブルを作らないことのテスト。

    本文が [no_reply] だけなら react の有無にかかわらず吹き出しを作らない（character_message=None）。
    通知はリアクションを返したときだけ飛ぶ。以前は単独配達だけが [no_reply] を見ており、
    通常の送信ではこの文字のまま保存・表示されていた（docs/spec/character_resident_rules.md §7.14）。
    """

    def _post(self, sqlite, text, notified):
        """[no_reply] などの本文を返すキャラとしてストリーミング送信し、done イベントを返す。"""
        sid = sqlite.get_chat_session.return_value.id

        async def fake_stream(_request):
            yield ("text", text)

        chat_service = MagicMock()
        chat_service.execute_stream = fake_stream
        memory_manager = MagicMock()
        memory_manager.recall_inscribed_memory.return_value = []

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr("backend.lib.debug_logger.ChotgorLogger.log_front_output", lambda *_: None)
            mp.setattr("backend.lib.notify.notify_character_spoke", lambda *a, **k: notified.append(a))
            client = TestClient(_make_app(sqlite, chat_service, memory_manager))
            res = client.post(f"/api/chat/sessions/{sid}/messages/stream", json={"content": "こんにちは"})

        events = [json.loads(l[6:]) for l in res.text.splitlines() if l.startswith("data: ")]
        return next(e for e in events if e["type"] == "done")

    def test_no_reply_without_reaction_makes_no_bubble_and_no_notice(self):
        """react なしの [no_reply]: 吹き出しも通知も無い（既読スルーも本人の選択）。"""
        sid = str(uuid.uuid4())
        sqlite, _, _ = TestStreamMessage()._make_sqlite_for_stream(sid)
        sqlite.has_character_reaction_since.return_value = False
        notified: list = []

        done = self._post(sqlite, " [no_reply]\n", notified)

        assert done["character_message"] is None
        assert sqlite.create_chat_message.call_count == 1  # ユーザ発言だけ
        assert notified == []

    def test_no_reply_with_reaction_notifies_without_bubble(self):
        """react ありの [no_reply]: 吹き出しは作らず、通知は飛ぶ。"""
        sid = str(uuid.uuid4())
        sqlite, _, _ = TestStreamMessage()._make_sqlite_for_stream(sid)
        sqlite.has_character_reaction_since.return_value = True
        notified: list = []

        done = self._post(sqlite, "[no_reply]", notified)

        assert done["character_message"] is None
        assert len(notified) == 1

    def test_words_around_marker_are_kept(self):
        """[no_reply] の前後に言葉があれば、ふつうの発言として保存される。"""
        sid = str(uuid.uuid4())
        sqlite, _, _ = TestStreamMessage()._make_sqlite_for_stream(sid)
        sqlite.has_character_reaction_since.return_value = False

        done = self._post(sqlite, "うん [no_reply]", [])

        assert done["character_message"] is not None
        assert sqlite.create_chat_message.call_args_list[-1].kwargs["content"] == "うん [no_reply]"
