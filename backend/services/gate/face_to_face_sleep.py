"""対面中の眠り — 寝ているところへ対面で行き、起こす（docs/spec/schedule.md §13）。

生活カレンダー有効キャラは、予定が offline（意識がない時間＝就寝）のときでも対面を
始められる。そのときは「対面なのに眠っている」状態になり、本人が `wake_up` を呼ぶまで
聖域（対面中の OnTime 強制）は効かない。

状態は global_settings の2キーだけで持つ:
    - 眠りマーカー `face_to_face_asleep_{character_id}` = {"since", "label"}
      対面を就寝中に始めたときだけ立つ。起きていたキャラと対面中に就寝時刻が来ても
      眠り扱いにしないため（状態なし導出は docs/adr/2026-12-13_schedule_legacy.md で棄却済み）。
    - 起床マーカー `face_to_face_woken_{character_id}` = {"at", "session_id"}
      wake_up で立つ。起きた直後の最初のターンにだけ寝起きの注釈を出すのに使う。

値を消すときは空文字列を書く（settings_store に削除 API がないため。
usual_scene_running マーカーと同じ流儀）。
"""

from __future__ import annotations

from datetime import datetime

_ASLEEP_KEY = "face_to_face_asleep_{}"
_WOKEN_KEY = "face_to_face_woken_{}"

# 予定がこの state のとき「意識がない（眠っている）」とみなす
_SLEEP_STATE = "offline"


def _read_marker(sqlite, key: str) -> dict | None:
    """マーカー値を dict で返す。未設定・空・壊れた値は None。"""
    raw = sqlite.get_setting(key, "")
    return raw if isinstance(raw, dict) and raw else None


def current_sleep_entry(sqlite, character_id: str, now: datetime):
    """いまの予定（占有圧最大）が offline ならそのエントリを返す。そうでなければ None。

    本人の上書き（override_schedule・OnTime 0.85）が就寝を轢いていれば、最大は上書き側に
    なるので眠りにはならない。
    """
    entries = sqlite.get_active_schedule_entries(character_id, now)
    if not entries:
        return None
    top = max(entries, key=lambda e: float(getattr(e, "occupancy", 0.0) or 0.0))
    return top if (getattr(top, "state", "") or "") == _SLEEP_STATE else None


def asleep_in_face_to_face(character, sqlite, now: datetime | None = None):
    """対面中に眠っているなら、いまの就寝エントリを返す。起きていれば None。

    条件: 生活カレンダー有効 ∧ 対面中 ∧ 眠りマーカーあり ∧ いまの予定が offline。
    就寝予定が明けた（朝が来た）ら最後の条件が外れ、自然に目覚めた扱いになる。
    そのときは眠りマーカーも消す。残すと、対面が翌晩の就寝時刻まで続いたときに
    再び眠り扱いへ戻ってしまう（対面中は予定に縛られない＝起きたまま寝ない）。
    """
    if character is None or sqlite is None:
        return None
    if not int(getattr(character, "living_schedule_enabled", 0) or 0):
        return None
    if not int(getattr(character, "face_to_face_mode", 0) or 0):
        return None
    if _read_marker(sqlite, _ASLEEP_KEY.format(character.id)) is None:
        return None
    entry = current_sleep_entry(sqlite, character.id, now or datetime.now())
    if entry is None:
        sqlite.set_setting(_ASLEEP_KEY.format(character.id), "")
    return entry


def mark_asleep(sqlite, character_id: str, label: str, now: datetime | None = None) -> None:
    """眠りマーカーを立てる（就寝中に対面を始めたとき）。前回の起床マーカーは消す。"""
    now = now or datetime.now()
    sqlite.set_setting(
        _ASLEEP_KEY.format(character_id),
        {"since": now.isoformat(timespec="seconds"), "label": label},
    )
    sqlite.set_setting(_WOKEN_KEY.format(character_id), "")


def mark_woken(
    sqlite, character_id: str, session_id: str | None, now: datetime | None = None
) -> None:
    """眠りマーカーを消し、起床マーカーを立てる（wake_up）。"""
    now = now or datetime.now()
    sqlite.set_setting(_ASLEEP_KEY.format(character_id), "")
    sqlite.set_setting(
        _WOKEN_KEY.format(character_id),
        {"at": now.isoformat(timespec="seconds"), "session_id": session_id or ""},
    )


def clear_sleep_markers(sqlite, character_id: str) -> None:
    """眠り・起床の両マーカーを消す（対面 OFF・起きた状態での対面 ON・本人の来訪）。"""
    sqlite.set_setting(_ASLEEP_KEY.format(character_id), "")
    sqlite.set_setting(_WOKEN_KEY.format(character_id), "")


def just_woken_in_session(sqlite, character_id: str, session_id: str | None) -> bool:
    """このセッションで起こされた直後の最初のターンかを返す。

    起床時刻以降のキャラ発話がちょうど1件（＝起きたターン自身）なら True。状態を消費
    しないので、引き直しでも同じ判定になる。
    """
    if sqlite is None or not session_id:
        return False
    woken = _read_marker(sqlite, _WOKEN_KEY.format(character_id))
    if woken is None or woken.get("session_id") != session_id:
        return False
    try:
        woken_at = datetime.fromisoformat(str(woken.get("at", "")))
    except ValueError:
        return False
    return sqlite.count_character_messages_since(session_id, woken_at) == 1


def build_sleep_context(
    sqlite, character, session_id: str | None, now: datetime | None = None
) -> dict | None:
    """ターン注釈 {block_sleep} の素材を返す（対面中の眠り・起きた直後）。

    Returns:
        {"state": "asleep" | "woken", "label", "start_at", "end_at"}。該当しなければ None。
        start_at / end_at は就寝エントリの時刻（起きた直後で予定が明けていれば None）。
    """
    if sqlite is None or character is None:
        return None
    if not int(getattr(character, "face_to_face_mode", 0) or 0):
        return None
    now = now or datetime.now()
    entry = asleep_in_face_to_face(character, sqlite, now)
    if entry is not None:
        return {
            "state": "asleep",
            "label": str(getattr(entry, "label", None) or "睡眠"),
            "start_at": entry.start_at,
            "end_at": entry.end_at,
        }
    if just_woken_in_session(sqlite, character.id, session_id):
        entry = current_sleep_entry(sqlite, character.id, now)
        return {
            "state": "woken",
            "label": str(getattr(entry, "label", None) or "睡眠") if entry else "",
            "start_at": entry.start_at if entry else None,
            "end_at": entry.end_at if entry else None,
        }
    return None
