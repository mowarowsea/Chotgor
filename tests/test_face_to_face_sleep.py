"""対面中の眠り（寝ているところを起こす）のテスト — docs/spec/schedule.md「寝ているところを対面で起こす」。

検証対象:
    1. 起動ガード（PUT /api/characters/{id}/face_to_face_mode）
       - 予定が offline（就寝）なら対面を始められ、眠りマーカーが立つ（asleep=True を返す）
       - busy（仕事中）・本人の離席中（away_until）は従来どおり blocked で DB は変わらない
       - 起きている時間帯の対面 ON・対面 OFF は両マーカーを消す
       - すでに対面中への ON は何もしない（眠っている人を起こしてしまわない）
    2. availability
       - 対面中に眠っている間は offline（理由＝就寝予定のラベル）
       - wake_up 後は聖域（OnTime 強制）が効く
       - 起きていた対面中に就寝時刻が来ても眠り扱いにしない（マーカーが無いため）
       - 就寝予定が明けたら自然に目覚めた扱い（眠りマーカーが残っていても）
    3. wake_up（Waker）
       - 眠っていれば眠りマーカーを外して起床マーカーを立て、寝起きの手助け文を返す
       - 眠っていなければ「もう起きています」を返して何も変えない
    4. ツール露出（context_tools）: wake_up は 1on1・対面中・眠っている間だけ
    5. 起こされた直後の判定: 起床時刻以降のキャラ発話がちょうど1件のときだけ
    6. ターン注釈 {block_sleep}: 眠っている間の文（判断基準・wake_up・寝起きの反応）と、
       起こされた直後の文が出る。素材なしなら空
"""

import types
import uuid
from datetime import datetime, timedelta

import pytest

from backend.api.characters import update_face_to_face_mode
from backend.api.schemas import FaceToFaceModeUpdate
from backend.character_actions.context_tools import resolve_context_tool_names
from backend.character_actions.waker import WAKE_UP_RESULT, Waker
from backend.services.chat.request_builder import _build_sleep_block, build_turn_annotation
from backend.services.gate.availability import check_availability
from backend.services.gate.face_to_face_sleep import (
    asleep_in_face_to_face,
    build_sleep_context,
    just_woken_in_session,
    mark_asleep,
    mark_woken,
)


def _make_character(sqlite_store, living=1):
    char_id = str(uuid.uuid4())
    sqlite_store.create_character(character_id=char_id, name="はるテスト")
    sqlite_store.update_character(char_id, living_schedule_enabled=living)
    return char_id


def _add_entry(sqlite_store, char_id, state, label, start, end, occupancy=0.5):
    return sqlite_store.create_schedule_entry(
        character_id=char_id,
        start_at=start,
        end_at=end,
        state=state,
        source="character",
        origin="template",
        occupancy=occupancy,
        status="planned",
        label=label,
    )


def _add_sleep(sqlite_store, char_id, now=None):
    now = now or datetime.now()
    return _add_entry(
        sqlite_store, char_id, "offline", "睡眠",
        now - timedelta(hours=1), now + timedelta(hours=6),
    )


def _request(sqlite_store):
    return types.SimpleNamespace(
        app=types.SimpleNamespace(state=types.SimpleNamespace(sqlite=sqlite_store))
    )


def _toggle(sqlite_store, char_id, enabled):
    import asyncio

    return asyncio.run(
        update_face_to_face_mode(
            _request(sqlite_store), char_id, FaceToFaceModeUpdate(enabled=enabled)
        )
    )


def _new_char_message(sqlite_store, session_id, content="…"):
    return sqlite_store.create_chat_message(
        message_id=str(uuid.uuid4()),
        session_id=session_id,
        role="character",
        content=content,
        character_name="はるテスト",
        face_to_face=1,
    )


class TestStartGuard:
    """対面トグルの起動ガード。就寝中だけ「眠ったままの対面」を始められる。"""

    def test_sleep_starts_face_to_face_asleep(self, sqlite_store):
        """就寝中に対面を ON にすると、対面フラグが立ち、眠ったまま（asleep）になること。"""
        char_id = _make_character(sqlite_store)
        _add_sleep(sqlite_store, char_id)
        result = _toggle(sqlite_store, char_id, True)
        assert result["face_to_face_mode"] == 1
        assert result["asleep"] is True
        assert result["reason"] == "睡眠"
        char = sqlite_store.get_character(char_id)
        assert char.face_to_face_mode == 1
        assert asleep_in_face_to_face(char, sqlite_store) is not None

    def test_busy_is_blocked(self, sqlite_store):
        """仕事中（busy）は従来どおり blocked で、DB の対面フラグは変わらないこと。"""
        char_id = _make_character(sqlite_store)
        now = datetime.now()
        _add_entry(sqlite_store, char_id, "busy", "仕事", now - timedelta(hours=1), now + timedelta(hours=3))
        result = _toggle(sqlite_store, char_id, True)
        assert result["blocked"] is True
        assert result["reason"] == "仕事"
        assert sqlite_store.get_character(char_id).face_to_face_mode == 0

    def test_away_is_blocked_even_while_sleeping(self, sqlite_store):
        """本人の離席中（take_leave・疲労離席）は、就寝予定と重なっていても起こせないこと。"""
        char_id = _make_character(sqlite_store)
        _add_sleep(sqlite_store, char_id)
        sqlite_store.update_character(
            char_id, away_until=datetime.now() + timedelta(hours=2), away_reason="休みたい",
        )
        result = _toggle(sqlite_store, char_id, True)
        assert result["blocked"] is True
        assert result["reason"] == "休みたい"
        assert sqlite_store.get_character(char_id).face_to_face_mode == 0

    def test_awake_start_clears_stale_markers(self, sqlite_store):
        """起きている時間帯の対面 ON では、古い眠りマーカーが残っていても消えること。"""
        char_id = _make_character(sqlite_store)
        mark_asleep(sqlite_store, char_id, "睡眠")
        result = _toggle(sqlite_store, char_id, True)
        assert result == {"character_id": char_id, "face_to_face_mode": 1}
        assert sqlite_store.get_setting(f"face_to_face_asleep_{char_id}", "") == ""

    def test_enable_while_already_face_to_face_keeps_sleep(self, sqlite_store):
        """眠ったままの対面中に再度 ON を送っても、眠りマーカーは触られないこと。"""
        char_id = _make_character(sqlite_store)
        _add_sleep(sqlite_store, char_id)
        _toggle(sqlite_store, char_id, True)
        _toggle(sqlite_store, char_id, True)
        assert asleep_in_face_to_face(sqlite_store.get_character(char_id), sqlite_store) is not None

    def test_disable_clears_markers_and_returns_to_schedule(self, sqlite_store):
        """対面 OFF で両マーカーが消え、就寝時間中なら通常の offline（眠っている）に戻ること。"""
        char_id = _make_character(sqlite_store)
        _add_sleep(sqlite_store, char_id)
        _toggle(sqlite_store, char_id, True)
        mark_woken(sqlite_store, char_id, "s1")
        _toggle(sqlite_store, char_id, False)
        assert sqlite_store.get_setting(f"face_to_face_asleep_{char_id}", "") == ""
        assert sqlite_store.get_setting(f"face_to_face_woken_{char_id}", "") == ""
        char = sqlite_store.get_character(char_id)
        assert check_availability(char, sqlite=sqlite_store).state == "offline"


class TestAvailability:
    """対面中の眠りと聖域の関係。"""

    def test_asleep_is_offline_then_wake_is_ontime(self, sqlite_store):
        """眠っている間は offline（理由＝就寝ラベル）、wake_up 後は OnTime 強制になること。"""
        char_id = _make_character(sqlite_store)
        _add_sleep(sqlite_store, char_id)
        _toggle(sqlite_store, char_id, True)
        char = sqlite_store.get_character(char_id)
        avail = check_availability(char, sqlite=sqlite_store)
        assert avail.state == "offline"
        assert avail.reason == "睡眠"

        Waker(char_id, "s1", sqlite_store).wake_up()
        assert check_availability(char, sqlite=sqlite_store).state == "OnTime"

    def test_bedtime_during_awake_face_to_face_keeps_sanctuary(self, sqlite_store):
        """起きていた対面中に就寝時刻が来ても、眠り扱いにならず OnTime のままであること。"""
        char_id = _make_character(sqlite_store)
        _toggle(sqlite_store, char_id, True)  # 予定なし＝起きている状態で対面開始
        _add_sleep(sqlite_store, char_id)  # その後に就寝時間へ入った
        char = sqlite_store.get_character(char_id)
        assert asleep_in_face_to_face(char, sqlite_store) is None
        assert check_availability(char, sqlite=sqlite_store).state == "OnTime"

    def test_sleep_ends_naturally(self, sqlite_store):
        """就寝予定が明けたら、眠りマーカーが残っていても眠り扱いにならないこと。"""
        char_id = _make_character(sqlite_store)
        sleep = _add_sleep(sqlite_store, char_id)
        _toggle(sqlite_store, char_id, True)
        char = sqlite_store.get_character(char_id)
        after = sleep.end_at + timedelta(minutes=1)
        assert asleep_in_face_to_face(char, sqlite_store, after) is None
        assert check_availability(char, after, sqlite=sqlite_store).state == "OnTime"


    def test_natural_wake_clears_marker_so_next_bedtime_keeps_sanctuary(self, sqlite_store):
        """朝が来て自然に目覚めたら眠りマーカーが消え、翌晩の就寝時刻が来ても眠りへ戻らないこと。

        2026-12-10 棚卸し #8: 就寝中に対面を始め、wake_up を呼ばないまま朝を迎えると
        マーカーが残り、対面が翌晩まで続くと再び眠り扱い（offline）に戻っていた。
        対面中は予定に縛られない（起きたまま寝ない）ので、自然な目覚めでマーカーを消す。
        """
        from backend.services.gate.face_to_face_sleep import _ASLEEP_KEY

        char_id = _make_character(sqlite_store)
        sleep = _add_sleep(sqlite_store, char_id)
        _toggle(sqlite_store, char_id, True)
        char = sqlite_store.get_character(char_id)
        morning = sleep.end_at + timedelta(minutes=1)
        assert asleep_in_face_to_face(char, sqlite_store, morning) is None
        assert sqlite_store.get_setting(_ASLEEP_KEY.format(char_id), "") == ""

        next_night = sleep.start_at + timedelta(days=1)
        _add_entry(
            sqlite_store, char_id, "offline", "睡眠",
            next_night, next_night + timedelta(hours=7),
        )
        at = next_night + timedelta(minutes=30)
        assert asleep_in_face_to_face(char, sqlite_store, at) is None
        assert check_availability(char, at, sqlite=sqlite_store).state == "OnTime"


class TestWaker:
    """wake_up ツールの実行。"""

    def test_wake_up_sets_woken_marker(self, sqlite_store):
        """眠っていれば起床マーカーが立ち、寝起きの手助け文が返ること。"""
        char_id = _make_character(sqlite_store)
        _add_sleep(sqlite_store, char_id)
        _toggle(sqlite_store, char_id, True)
        result = Waker(char_id, "s1", sqlite_store).wake_up(feeling="ぼんやり")
        assert result == WAKE_UP_RESULT
        assert "寝ぼけ" in result
        woken = sqlite_store.get_setting(f"face_to_face_woken_{char_id}", "")
        assert woken["session_id"] == "s1"
        assert sqlite_store.get_setting(f"face_to_face_asleep_{char_id}", "") == ""

    def test_wake_up_when_awake_is_noop(self, sqlite_store):
        """眠っていなければ「もう起きています」を返し、起床マーカーを立てないこと。"""
        char_id = _make_character(sqlite_store)
        _toggle(sqlite_store, char_id, True)
        result = Waker(char_id, "s1", sqlite_store).wake_up()
        assert "起きています" in result
        assert sqlite_store.get_setting(f"face_to_face_woken_{char_id}", "") == ""


class TestToolExposure:
    """wake_up の露出は 1on1・対面中・眠っている間だけ。"""

    def test_exposed_only_while_asleep(self, sqlite_store):
        char_id = _make_character(sqlite_store)
        _add_sleep(sqlite_store, char_id)
        assert "wake_up" not in resolve_context_tool_names(sqlite_store, char_id, session_id="s1")
        _toggle(sqlite_store, char_id, True)
        names = resolve_context_tool_names(sqlite_store, char_id, session_id="s1")
        assert "wake_up" in names
        # 1on1 以外（うつつ・バッチ）には出ない
        assert "wake_up" not in resolve_context_tool_names(sqlite_store, char_id, origin="usual")
        assert "wake_up" not in resolve_context_tool_names(sqlite_store, char_id)
        Waker(char_id, "s1", sqlite_store).wake_up()
        assert "wake_up" not in resolve_context_tool_names(sqlite_store, char_id, session_id="s1")


class TestJustWoken:
    """起こされた直後の最初のターンの判定（状態を消費しない）。"""

    def test_only_first_turn_after_waking(self, sqlite_store):
        """起床後のキャラ発話が1件（起きたターン）のときだけ True、2件目以降は False。"""
        char_id = _make_character(sqlite_store)
        sqlite_store.create_chat_session(session_id="s1", model_id="はるテスト@p", title="t")
        mark_woken(sqlite_store, char_id, "s1", datetime.now() - timedelta(seconds=5))
        assert just_woken_in_session(sqlite_store, char_id, "s1") is False  # まだ起きたターンが無い
        _new_char_message(sqlite_store, "s1", "ん……なに……")
        assert just_woken_in_session(sqlite_store, char_id, "s1") is True
        assert just_woken_in_session(sqlite_store, char_id, "other") is False
        _new_char_message(sqlite_store, "s1", "……おはよ")
        assert just_woken_in_session(sqlite_store, char_id, "s1") is False


class TestSleepBlock:
    """ターン注釈 {block_sleep} の中身。"""

    def test_asleep_block(self, sqlite_store):
        """眠っている間は、予定・判断基準・wake_up・寝起きの反応が注釈に載ること。"""
        char_id = _make_character(sqlite_store)
        _add_sleep(sqlite_store, char_id)
        _toggle(sqlite_store, char_id, True)
        ctx = build_sleep_context(sqlite_store, sqlite_store.get_character(char_id), "s1")
        assert ctx["state"] == "asleep"
        block = _build_sleep_block(ctx, "もわ")
        assert "## いま、あなたは眠っています" in block
        assert "予定: 睡眠" in block
        assert "もわが対面で" in block
        assert "目を覚ますのが自然かどうか" in block
        assert "`wake_up`" in block
        assert "寝ぼけたり" in block
        annotation = build_turn_annotation(sleep_context=ctx, user_label="もわ")
        assert "いま、あなたは眠っています" in annotation

    def test_woken_block(self, sqlite_store):
        """起こされた直後の最初のターンは「さっき起こされたばかり」が載ること。"""
        char_id = _make_character(sqlite_store)
        sqlite_store.create_chat_session(session_id="s1", model_id="はるテスト@p", title="t")
        _add_sleep(sqlite_store, char_id)
        _toggle(sqlite_store, char_id, True)
        mark_woken(sqlite_store, char_id, "s1", datetime.now() - timedelta(seconds=5))
        _new_char_message(sqlite_store, "s1")
        ctx = build_sleep_context(sqlite_store, sqlite_store.get_character(char_id), "s1")
        assert ctx["state"] == "woken"
        block = _build_sleep_block(ctx, "もわ")
        assert "## あなたはさっき起こされたばかりです" in block
        assert "寝起き" in block

    def test_no_context(self):
        assert _build_sleep_block(None) == ""
