"""メッセージへのリアクション（docs/spec/message_reactions.md）のテスト。

LLM 本体は固定イベントを流すフェイクに差し替え、SQLite は実物（一時 DB）を使う。
"""

import uuid
from datetime import datetime, timedelta
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.api import chat as chat_module
from backend.character_actions.context_tools import resolve_context_tool_names
from backend.character_actions.reactor import Reactor
from backend.services.chat.content import build_1on1_history
from backend.services.chat.reactions import (
    REACTION_PALETTE,
    REACTION_SETTLE_SECONDS,
    build_reaction_delivery_annotation,
    normalize_emoji,
)
from backend.services.gate.reaction_delivery import run_pending_reaction_deliveries


# ---------------------------------------------------------------------------
# 共通ヘルパー
# ---------------------------------------------------------------------------

def _make_char_session(store, name="はる", **char_kwargs):
    """キャラ＋1on1 セッションを作り (char_id, session_id) を返す。"""
    char_id = str(uuid.uuid4())
    store.create_character(character_id=char_id, name=name)
    if char_kwargs:
        store.update_character(char_id, **char_kwargs)
    sid = str(uuid.uuid4())
    store.create_chat_session(session_id=sid, model_id=f"{name}@d")
    return char_id, sid


def _msg(store, sid, role, content, **kw):
    mid = str(uuid.uuid4())
    store.create_chat_message(message_id=mid, session_id=sid, role=role, content=content, **kw)
    return mid


class _FakeFlow:
    """ChatFlow の代役。on_stream で生成中の出来事（送信・react）を差し込める。"""

    def __init__(self, events=None, on_stream=None):
        self.events = events if events is not None else [("text", "ふふ、ありがと")]
        self.on_stream = on_stream
        self.calls = 0

    async def execute_stream(self, request):
        self.calls += 1
        if self.on_stream:
            self.on_stream()
        for ev in self.events:
            yield ev


def _state(store, flow=None):
    return SimpleNamespace(
        sqlite=store, chat_service=flow or _FakeFlow(), vector_store=None, uploads_dir="",
    )


@pytest.fixture
def patched_llm(monkeypatch):
    """リクエスト構築・インデックス・計器・通知をフェイク化し、渡った内容と通知を記録する。"""
    captured = {"notified": []}

    async def _fake_build(state, session, history, user_content, model_id=None):
        captured["history"] = history
        captured["user_content"] = user_content
        return SimpleNamespace(character_name="fake", character_id=None)

    monkeypatch.setattr(chat_module, "build_1on1_chat_request", _fake_build)
    monkeypatch.setattr("backend.services.gate.delivery.index_message_sync", lambda *a, **kw: None)
    monkeypatch.setattr(
        "backend.services.instruments.tier2.record_response_smells", lambda *a, **kw: None,
    )
    monkeypatch.setattr(
        "backend.lib.notify.notify_character_spoke",
        lambda name, *, source, session_id, message_id=None: captured["notified"].append(name),
    )
    return captured


# ---------------------------------------------------------------------------
# パレット・注釈
# ---------------------------------------------------------------------------

class TestPaletteAndAnnotation:
    """パレットの正規化と、本人へ渡す注釈文の組み立てを検証する。

    ハートは異体字セレクタの有無を吸収すること、パレット外は弾くこと、
    注釈に「返さない選択肢」が明示されること（返事を書く癖を抑えるため）を確認する。
    言葉を返さないときの本文 [no_reply] は、単独配達（standalone=True）のときだけ添える
    （送信に併合するターンはユーザの発言へ返事を書く前提なので添えない）。
    """

    def test_normalize_heart_and_reject_others(self):
        assert normalize_emoji("❤") == "❤️"
        assert normalize_emoji("❤️") == "❤️"
        assert normalize_emoji("👍") == "👍"
        assert normalize_emoji("🍣") is None
        assert len(REACTION_PALETTE) == 9

    def test_annotation_states_no_reply_is_fine(self):
        msg = SimpleNamespace(id="m1", content="今日は雨だったね")
        r = SimpleNamespace(message_id="m1", emoji="👍")
        text = build_reaction_delivery_annotation([r], {"m1": msg}, "もわ")
        assert "もわが、あなたの「今日は雨だったね」に 👍 を付けた" in text
        assert "しなくてもいい" in text
        assert "何もしなくてもいい" in text

    def test_no_reply_marker_only_in_standalone(self):
        r = SimpleNamespace(message_id="m1", emoji="👍")
        msg = SimpleNamespace(content="今日は雨だったね")
        assert "[no_reply]" in build_reaction_delivery_annotation(
            [r], {"m1": msg}, "もわ", standalone=True,
        )
        assert "[no_reply]" not in build_reaction_delivery_annotation([r], {"m1": msg}, "もわ")

    def test_annotation_skips_vanished_messages(self):
        r = SimpleNamespace(message_id="gone", emoji="👍")
        assert build_reaction_delivery_annotation([r], {}, "もわ") == ""


# ---------------------------------------------------------------------------
# ストア
# ---------------------------------------------------------------------------

class TestReactionStore:
    """付ける・置き換え・外す・届いた扱い・封筒を検証する。

    付け手ごとに1つ（付け直しは置き換え）、ユーザのリアクションは届くまで本人から見えず、
    届いた時点で chat.reaction 封筒が積まれる。キャラのリアクションは即座に届いた扱い。
    """

    def test_replace_and_remove(self, sqlite_store):
        _, sid = _make_char_session(sqlite_store)
        mid = _msg(sqlite_store, sid, "character", "やあ")
        sqlite_store.set_reaction(session_id=sid, message_id=mid, reactor="user", emoji="👍")
        sqlite_store.set_reaction(session_id=sid, message_id=mid, reactor="user", emoji="🎉")
        active = sqlite_store.list_active_reactions(sid)
        assert [r.emoji for r in active] == ["🎉"]
        assert sqlite_store.remove_reaction(mid, "user") is True
        assert sqlite_store.list_active_reactions(sid) == []
        assert sqlite_store.remove_reaction(mid, "user") is False

    def test_user_reaction_visible_only_after_delivery(self, sqlite_store):
        char_id, sid = _make_char_session(sqlite_store)
        mid = _msg(sqlite_store, sid, "character", "やあ")
        r = sqlite_store.set_reaction(session_id=sid, message_id=mid, reactor="user", emoji="👍")
        assert sqlite_store.list_visible_reactions_for_character([sid]) == []
        assert sqlite_store.list_timeline_events(character_id=char_id, event_type_prefixes=["chat.reaction"]) == []

        sqlite_store.mark_reactions_delivered([r.id])
        assert len(sqlite_store.list_visible_reactions_for_character([sid])) == 1
        events = sqlite_store.list_timeline_events(character_id=char_id, event_type_prefixes=["chat.reaction"])
        assert len(events) == 1 and events[0].actor == "user"

    def test_character_reaction_is_delivered_immediately(self, sqlite_store):
        char_id, sid = _make_char_session(sqlite_store)
        mid = _msg(sqlite_store, sid, "user", "ただいま")
        since = datetime.now() - timedelta(seconds=1)
        sqlite_store.set_reaction(session_id=sid, message_id=mid, reactor="character", emoji="❤️")
        assert sqlite_store.has_character_reaction_since(sid, since)
        events = sqlite_store.list_timeline_events(character_id=char_id, event_type_prefixes=["chat.reaction"])
        assert len(events) == 1 and events[0].actor == "character"


# ---------------------------------------------------------------------------
# 削除・退避の追従
# ---------------------------------------------------------------------------

class TestDeletionFollowsMessages:
    """メッセージの削除・セッション削除・引き直しの退避で、リアクションも消えることを検証する。

    退避（引き直し）では、退避する応答に付いたユーザのリアクションと、同じターンで
    キャラが起点のユーザ発話に付けたリアクションの両方を消す（◀ ▶ で戻しても復活させない）。
    """

    def test_delete_messages_from_removes_reactions(self, sqlite_store):
        _, sid = _make_char_session(sqlite_store)
        mid = _msg(sqlite_store, sid, "character", "やあ")
        sqlite_store.set_reaction(session_id=sid, message_id=mid, reactor="user", emoji="👍")
        sqlite_store.delete_chat_messages_from(sid, mid)
        assert sqlite_store.list_active_reactions(sid) == []

    def test_delete_session_removes_reactions(self, sqlite_store):
        _, sid = _make_char_session(sqlite_store)
        mid = _msg(sqlite_store, sid, "character", "やあ")
        sqlite_store.set_reaction(session_id=sid, message_id=mid, reactor="user", emoji="👍")
        sqlite_store.delete_chat_session(sid)
        assert sqlite_store.list_active_reactions(sid) == []

    def test_archive_removes_turn_reactions(self, sqlite_store):
        _, sid = _make_char_session(sqlite_store)
        user_mid = _msg(sqlite_store, sid, "user", "ただいま")
        char_mid = _msg(sqlite_store, sid, "character", "おかえり")
        sqlite_store.set_reaction(session_id=sid, message_id=char_mid, reactor="user", emoji="👍")
        sqlite_store.set_reaction(session_id=sid, message_id=user_mid, reactor="character", emoji="❤️")
        assert sqlite_store.archive_chat_messages_as_variant(sid, user_mid) == [char_mid]
        assert sqlite_store.list_active_reactions(sid) == []


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------

def _client(store):
    app = FastAPI()
    app.include_router(chat_module.router)
    app.state.sqlite = store
    app.state.uploads_dir = ""
    return TestClient(app)


class TestReactionApi:
    """ユーザのリアクション API の検証。

    キャラの発言にだけ付けられ、パレット外は 400、対面中は 409（両方向とも禁止）。
    一覧はパレットと「いま付けられるか」も返す。
    """

    def test_put_list_delete(self, sqlite_store):
        _, sid = _make_char_session(sqlite_store)
        mid = _msg(sqlite_store, sid, "character", "やあ")
        c = _client(sqlite_store)
        res = c.put(f"/api/chat/sessions/{sid}/messages/{mid}/reaction", json={"emoji": "❤"})
        assert res.status_code == 200 and res.json()["emoji"] == "❤️"
        data = c.get(f"/api/chat/sessions/{sid}/reactions").json()
        assert data["enabled"] is True
        assert data["palette"] == list(REACTION_PALETTE)
        assert [r["emoji"] for r in data["reactions"]] == ["❤️"]
        assert data["reactions"][0]["delivered"] is False
        assert c.delete(f"/api/chat/sessions/{sid}/messages/{mid}/reaction").status_code == 204
        assert c.get(f"/api/chat/sessions/{sid}/reactions").json()["reactions"] == []

    def test_rejects_user_message_and_unknown_emoji(self, sqlite_store):
        _, sid = _make_char_session(sqlite_store)
        user_mid = _msg(sqlite_store, sid, "user", "ただいま")
        char_mid = _msg(sqlite_store, sid, "character", "おかえり")
        c = _client(sqlite_store)
        assert c.put(f"/api/chat/sessions/{sid}/messages/{user_mid}/reaction", json={"emoji": "👍"}).status_code == 400
        assert c.put(f"/api/chat/sessions/{sid}/messages/{char_mid}/reaction", json={"emoji": "🍣"}).status_code == 400

    def test_face_to_face_forbidden(self, sqlite_store):
        _, sid = _make_char_session(sqlite_store, face_to_face_mode=1)
        mid = _msg(sqlite_store, sid, "character", "やあ")
        c = _client(sqlite_store)
        assert c.put(f"/api/chat/sessions/{sid}/messages/{mid}/reaction", json={"emoji": "👍"}).status_code == 409
        assert c.get(f"/api/chat/sessions/{sid}/reactions").json()["enabled"] is False


# ---------------------------------------------------------------------------
# 本人から見える形（履歴・送信への併合）
# ---------------------------------------------------------------------------

class TestCharacterView:
    """本人に渡る会話履歴と、送信ターンへの併合を検証する。

    届いたリアクションは発言の末尾に注記として載り、届く前のものは載らない。
    送信時は未配達のリアクションを拾って注釈にし、届いた扱いにする（1回のリクエストで済む）。
    """

    def test_history_marks_only_delivered(self, sqlite_store):
        _, sid = _make_char_session(sqlite_store)
        user_mid = _msg(sqlite_store, sid, "user", "ただいま")
        char_mid = _msg(sqlite_store, sid, "character", "おかえり")
        sqlite_store.set_reaction(session_id=sid, message_id=user_mid, reactor="character", emoji="❤️")
        r = sqlite_store.set_reaction(session_id=sid, message_id=char_mid, reactor="user", emoji="👍")

        msgs = build_1on1_history(sqlite_store.list_chat_messages(sid), sqlite_store, "", user_label="もわ")
        assert "（あなたが ❤️ を付けた）" in msgs[0].content
        assert "👍" not in msgs[1].content

        sqlite_store.mark_reactions_delivered([r.id])
        msgs = build_1on1_history(sqlite_store.list_chat_messages(sid), sqlite_store, "", user_label="もわ")
        assert "（もわが 👍 を付けた）" in msgs[1].content

    def test_send_takes_pending_reactions(self, sqlite_store):
        _, sid = _make_char_session(sqlite_store)
        mid = _msg(sqlite_store, sid, "character", "やあ")
        sqlite_store.set_reaction(session_id=sid, message_id=mid, reactor="user", emoji="😁")
        state = _state(sqlite_store)
        text = chat_module._take_pending_reactions(state, sid, None)
        assert "😁" in text
        assert sqlite_store.list_undelivered_user_reactions(sid) == []
        assert chat_module._take_pending_reactions(state, sid, None) == ""


# ---------------------------------------------------------------------------
# 単独配達（待ち時間・併合・行き違い・リアクションだけの返事）
# ---------------------------------------------------------------------------

class TestReactionDelivery:
    """毎分 tick による単独配達を検証する。

    - 待ち時間（REACTION_SETTLE_SECONDS）の間は届けない
    - 待ち時間後は合成注釈で1回だけ問い合わせ、届いた扱いにする
    - 未配達のメッセージがあるセッションは能動配達に任せる（二重に問い合わせない）
    - 返信は生成開始時刻で保存され、生成中にユーザが送った発言より前に並ぶ（行き違い）
    - 本文なしでリアクションだけ返したときも通知する
    - 本文が [no_reply] だけなら保存しない（「No reply.」等が発言として表示されるのを防ぐ）。
      リアクションも返していれば、リアクションだけの返事として通知する
    - 対面に入る前に付けたリアクションも、対面中にそのまま届ける
    """

    @pytest.mark.asyncio
    async def test_waits_for_settle_then_delivers(self, sqlite_store, patched_llm):
        _, sid = _make_char_session(sqlite_store)
        mid = _msg(sqlite_store, sid, "character", "やあ")
        r = sqlite_store.set_reaction(session_id=sid, message_id=mid, reactor="user", emoji="👍")
        flow = _FakeFlow()
        state = _state(sqlite_store, flow)

        await run_pending_reaction_deliveries(state, now=r.created_at + timedelta(seconds=10))
        assert flow.calls == 0

        await run_pending_reaction_deliveries(
            state, now=r.created_at + timedelta(seconds=REACTION_SETTLE_SECONDS + 1),
        )
        assert flow.calls == 1
        assert sqlite_store.list_undelivered_user_reactions(sid) == []
        assert "👍" in patched_llm["user_content"]
        assert patched_llm["notified"] == ["はる"]

    @pytest.mark.asyncio
    async def test_leaves_sessions_with_escrow_to_escrow_delivery(self, sqlite_store, patched_llm):
        _, sid = _make_char_session(sqlite_store)
        mid = _msg(sqlite_store, sid, "character", "やあ")
        _msg(sqlite_store, sid, "user", "仕事中に送った", delivered=False)
        r = sqlite_store.set_reaction(session_id=sid, message_id=mid, reactor="user", emoji="👍")
        flow = _FakeFlow()
        await run_pending_reaction_deliveries(
            _state(sqlite_store, flow), now=r.created_at + timedelta(minutes=10),
        )
        assert flow.calls == 0

    @pytest.mark.asyncio
    async def test_crossing_reply_is_placed_where_she_saw_it(self, sqlite_store, patched_llm):
        _, sid = _make_char_session(sqlite_store)
        mid = _msg(sqlite_store, sid, "character", "やあ")
        r = sqlite_store.set_reaction(session_id=sid, message_id=mid, reactor="user", emoji="👍")

        def _user_sends_meanwhile():
            # 生成の最中にユーザが送信した（並び順の差が出るよう少し後の時刻にする）
            _msg(sqlite_store, sid, "user", "ところでさ")

        flow = _FakeFlow(on_stream=_user_sends_meanwhile)
        await run_pending_reaction_deliveries(
            _state(sqlite_store, flow), now=r.created_at + timedelta(minutes=5),
        )
        contents = [m.content for m in sqlite_store.list_chat_messages(sid)]
        assert contents == ["やあ", "ふふ、ありがと", "ところでさ"]

    @pytest.mark.asyncio
    async def test_reaction_only_reply_notifies_without_bubble(self, sqlite_store, patched_llm):
        _, sid = _make_char_session(sqlite_store)
        user_mid = _msg(sqlite_store, sid, "user", "見て見て")
        mid = _msg(sqlite_store, sid, "character", "どれどれ")
        r = sqlite_store.set_reaction(session_id=sid, message_id=mid, reactor="user", emoji="🎉")

        def _she_reacts():
            sqlite_store.set_reaction(
                session_id=sid, message_id=user_mid, reactor="character", emoji="😁",
            )

        flow = _FakeFlow(events=[], on_stream=_she_reacts)
        await run_pending_reaction_deliveries(
            _state(sqlite_store, flow), now=r.created_at + timedelta(minutes=5),
        )
        assert [m.content for m in sqlite_store.list_chat_messages(sid)] == ["見て見て", "どれどれ"]
        assert patched_llm["notified"] == ["はる"]

    @pytest.mark.asyncio
    async def test_silence_is_saved_as_nothing(self, sqlite_store, patched_llm):
        _, sid = _make_char_session(sqlite_store)
        mid = _msg(sqlite_store, sid, "character", "やあ")
        r = sqlite_store.set_reaction(session_id=sid, message_id=mid, reactor="user", emoji="👀")
        await run_pending_reaction_deliveries(
            _state(sqlite_store, _FakeFlow(events=[])), now=r.created_at + timedelta(minutes=5),
        )
        assert len(sqlite_store.list_chat_messages(sid)) == 1
        assert patched_llm["notified"] == []
        assert sqlite_store.list_undelivered_user_reactions(sid) == []

    @pytest.mark.asyncio
    async def test_no_reply_marker_is_not_saved(self, sqlite_store, patched_llm):
        _, sid = _make_char_session(sqlite_store)
        mid = _msg(sqlite_store, sid, "character", "やあ")
        r = sqlite_store.set_reaction(session_id=sid, message_id=mid, reactor="user", emoji="👍")
        await run_pending_reaction_deliveries(
            _state(sqlite_store, _FakeFlow(events=[("text", " [no_reply]\n")])),
            now=r.created_at + timedelta(minutes=5),
        )
        assert [m.content for m in sqlite_store.list_chat_messages(sid)] == ["やあ"]
        assert patched_llm["notified"] == []
        assert "[no_reply]" in patched_llm["user_content"]

    @pytest.mark.asyncio
    async def test_no_reply_marker_with_reaction_notifies(self, sqlite_store, patched_llm):
        _, sid = _make_char_session(sqlite_store)
        user_mid = _msg(sqlite_store, sid, "user", "見て見て")
        mid = _msg(sqlite_store, sid, "character", "どれどれ")
        r = sqlite_store.set_reaction(session_id=sid, message_id=mid, reactor="user", emoji="🎉")

        def _she_reacts():
            sqlite_store.set_reaction(
                session_id=sid, message_id=user_mid, reactor="character", emoji="👀",
            )

        flow = _FakeFlow(events=[("text", "[no_reply]")], on_stream=_she_reacts)
        await run_pending_reaction_deliveries(
            _state(sqlite_store, flow), now=r.created_at + timedelta(minutes=5),
        )
        assert [m.content for m in sqlite_store.list_chat_messages(sid)] == ["見て見て", "どれどれ"]
        assert patched_llm["notified"] == ["はる"]

    @pytest.mark.asyncio
    async def test_pre_face_to_face_reaction_still_delivered(self, sqlite_store, patched_llm):
        char_id, sid = _make_char_session(sqlite_store)
        mid = _msg(sqlite_store, sid, "character", "やあ")
        r = sqlite_store.set_reaction(session_id=sid, message_id=mid, reactor="user", emoji="👍")
        sqlite_store.update_character(char_id, face_to_face_mode=1)
        flow = _FakeFlow()
        await run_pending_reaction_deliveries(
            _state(sqlite_store, flow), now=r.created_at + timedelta(minutes=5),
        )
        assert flow.calls == 1


# ---------------------------------------------------------------------------
# react ツール
# ---------------------------------------------------------------------------

class TestReactTool:
    """キャラ側の react ツールを検証する。

    最新のユーザ発言に付き、対面中・パレット外・1on1 以外はエラーを返す。
    露出は 1on1 かつ対面中でないときだけ。
    """

    def test_reacts_to_latest_user_message(self, sqlite_store):
        char_id, sid = _make_char_session(sqlite_store)
        _msg(sqlite_store, sid, "user", "おはよ")
        latest = _msg(sqlite_store, sid, "user", "起きた？")
        result = Reactor(char_id, sid, sqlite_store).react("❤")
        assert "❤️" in result
        active = sqlite_store.list_active_reactions(sid)
        assert [(r.message_id, r.reactor) for r in active] == [(latest, "character")]

    def test_errors(self, sqlite_store):
        char_id, sid = _make_char_session(sqlite_store)
        _msg(sqlite_store, sid, "user", "おはよ")
        assert "error" in Reactor(char_id, sid, sqlite_store).react("🍣")
        assert "error" in Reactor(char_id, None, sqlite_store).react("👍")
        assert "error" in Reactor(char_id, sid, sqlite_store, default_origin="usual").react("👍")
        sqlite_store.update_character(char_id, face_to_face_mode=1)
        assert "error" in Reactor(char_id, sid, sqlite_store).react("👍")

    def test_exposure_hidden_in_face_to_face(self, sqlite_store):
        char_id, sid = _make_char_session(sqlite_store)
        assert "react" in resolve_context_tool_names(sqlite_store, char_id, session_id=sid)
        sqlite_store.update_character(char_id, face_to_face_mode=1)
        assert "react" not in resolve_context_tool_names(sqlite_store, char_id, session_id=sid)


# ---------------------------------------------------------------------------
# めぐり・Chronicle
# ---------------------------------------------------------------------------

class TestMeguriAndChronicle:
    """リアクションが接触として社会圧に効くこと、Chronicle の会話に注記が載ることを検証する。"""

    def test_reaction_counts_as_contact(self):
        from backend.services.pressure.engine import _partner_of
        ev = SimpleNamespace(event_type="chat.reaction", actor="user", counterpart="user")
        assert _partner_of(ev) == "user"

    def test_chronicle_shows_markers(self, sqlite_store):
        from backend.batch.chronicle_job import _format_conversation
        char_id, sid = _make_char_session(sqlite_store)
        user_mid = _msg(sqlite_store, sid, "user", "ただいま")
        _msg(sqlite_store, sid, "character", "おかえり", character_name="はる")
        sqlite_store.set_reaction(session_id=sid, message_id=user_mid, reactor="character", emoji="❤️")
        text = _format_conversation(
            messages=sqlite_store.list_chat_messages(sid), usual_turns=[], trpg_turns=[],
            self_character_id=char_id, self_character_name="はる", sqlite=sqlite_store,
        )
        assert "（あなたが ❤️ を付けた）" in text
