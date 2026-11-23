"""祝日の自動反映（schedule_plan.md §2「祝日の自動反映」）のテスト。"""

from datetime import date, datetime

import pytest

from backend.lib import jp_holidays

# 内閣府 CSV と同じ形（Shift_JIS・ヘッダ1行・yyyy/m/d）の最小サンプル。
_SAMPLE = "国民の祝日・休日月日,国民の祝日・休日名称\r\n2026/11/3,文化の日\r\n2026/11/23,勤労感謝の日\r\n"


@pytest.fixture
def holiday_csv(monkeypatch, tmp_path):
    path = tmp_path / "syukujitsu.csv"
    path.write_bytes(_SAMPLE.encode("cp932"))
    monkeypatch.setenv("HOLIDAYS_CSV_PATH", str(path))
    return path


class TestParseAndLookup:
    """CSV の読み込みと祝日判定 holiday_name を検証するテストクラス。

    1. Shift_JIS の内閣府形式を {date: 名称} に読めること（ヘッダ・空行は捨てる）。
    2. UTF-8（BOM 付き）で配られても読めること（過去に UTF-8 版があったため）。
    3. holiday_name が date / datetime の両方を日付で判定し、祝日でなければ None。
    4. CSV が未取得（ファイル無し）なら常に None に縮退すること。
    """

    def test_parse_cp932(self):
        """Shift_JIS の内閣府形式を読める。ヘッダ行は捨てられる。"""
        got = jp_holidays.parse_csv(_SAMPLE.encode("cp932"))
        assert got == {date(2026, 11, 3): "文化の日", date(2026, 11, 23): "勤労感謝の日"}

    def test_parse_utf8_bom(self):
        """UTF-8（BOM 付き）でも読める。"""
        got = jp_holidays.parse_csv(_SAMPLE.encode("utf-8-sig"))
        assert got[date(2026, 11, 23)] == "勤労感謝の日"

    def test_holiday_name(self, holiday_csv):
        """date でも datetime でも日付で判定し、平日は None。"""
        assert jp_holidays.holiday_name(date(2026, 11, 23)) == "勤労感謝の日"
        assert jp_holidays.holiday_name(datetime(2026, 11, 23, 22, 0)) == "勤労感謝の日"
        assert jp_holidays.holiday_name(date(2026, 11, 24)) is None

    def test_missing_file_degrades(self):
        """CSV が無ければ祝日なし扱い（conftest が存在しないパスを向けている）。"""
        assert jp_holidays.holiday_name(date(2026, 11, 23)) is None


class TestResolveWithHolidays:
    """resolve_day_blocks の祝日層（例外日 ＞ 祝日 ＞ 曜日）を検証するテストクラス。

    2026-11-23 は月曜の祝日（勤労感謝の日）。ここで検証するのは以下:

        1. holidays_as 未設定なら祝日でも素の曜日テンプレ（祝日を無視）。
        2. holidays_as: <曜日> なら祝日にその曜日のブロックを流用する。
        3. holidays_as: "off" なら祝日は予定なし。
        4. 同じ日に手入力の例外日があれば、そちらが祝日指定に勝つ（「祝日だけど出勤」）。
        5. 祝日でない日は holidays_as を設定していても影響を受けない。
    """

    SCHEDULE = {
        "mon": [{"from": "09:00", "to": "18:00", "label": "仕事"}],
        "sun": [{"from": "13:00", "to": "15:00", "label": "昼寝"}],
    }

    def _resolve(self, sched, d):
        from backend.services.gate.availability import resolve_day_blocks
        return resolve_day_blocks(sched, d)

    def test_unset_ignores_holiday(self, holiday_csv):
        """holidays_as 未設定なら祝日でも月曜テンプレのまま。"""
        assert self._resolve(self.SCHEDULE, date(2026, 11, 23)) == self.SCHEDULE["mon"]

    def test_holiday_as_weekday(self, holiday_csv):
        """祝日を日曜扱いにすると日曜のブロックが返る。"""
        sched = dict(self.SCHEDULE, holidays_as="sun")
        assert self._resolve(sched, date(2026, 11, 23)) == self.SCHEDULE["sun"]

    def test_holiday_as_off(self, holiday_csv):
        """祝日を off にすると予定なし。"""
        sched = dict(self.SCHEDULE, holidays_as="off")
        assert self._resolve(sched, date(2026, 11, 23)) == []

    def test_exception_beats_holiday(self, holiday_csv):
        """手入力の例外日（月曜扱い＝出勤）が祝日指定より優先される。"""
        sched = dict(self.SCHEDULE, holidays_as="sun",
                     exceptions={"2026-11-23": {"as": "mon", "label": "出勤"}})
        assert self._resolve(sched, date(2026, 11, 23)) == self.SCHEDULE["mon"]

    def test_non_holiday_unaffected(self, holiday_csv):
        """翌週の月曜（祝日でない）は素の月曜テンプレ。"""
        sched = dict(self.SCHEDULE, holidays_as="sun")
        assert self._resolve(sched, date(2026, 11, 30)) == self.SCHEDULE["mon"]


class TestHolidayDisplay:
    """GM プロンプトの例外日節と時刻表示への祝日の載り方を検証するテストクラス。

    1. format_template_exceptions は holidays_as があれば祝日を祝日名つきで載せる。
    2. 手入力の例外日にラベルが無い祝日は、祝日名がラベルとして補われる。
    3. holidays_as 未設定・例外日なしなら祝日は節に載らない（時間割に影響しないため）。
    4. 時刻表示（compute_time_awareness / format_time_context）は設定に関係なく祝日名を添える。
    """

    WEEK = date(2026, 11, 23)  # 月曜

    def test_exceptions_text_lists_holiday(self, holiday_csv):
        """祝日指定があれば「11/23（月）: 日曜と同じ扱い — 勤労感謝の日」が載る。"""
        from backend.services.schedule.plan_parser import format_template_exceptions
        text = format_template_exceptions({"mon": [], "holidays_as": "sun"}, self.WEEK)
        assert text == "- 11/23（月）: 日曜と同じ扱い — 勤労感謝の日"

    def test_exception_without_label_gets_holiday_name(self, holiday_csv):
        """ラベル無しの例外日が祝日に当たれば祝日名を補う。"""
        from backend.services.schedule.plan_parser import format_template_exceptions
        sched = {"mon": [], "exceptions": {"2026-11-23": {"as": "mon"}}}
        assert format_template_exceptions(sched, self.WEEK) == \
            "- 11/23（月）: 月曜と同じ扱い — 勤労感謝の日"

    def test_no_setting_no_line(self, holiday_csv):
        """holidays_as も例外日も無ければ空文字列。"""
        from backend.services.schedule.plan_parser import format_template_exceptions
        assert format_template_exceptions({"mon": []}, self.WEEK) == ""

    def test_time_strings_carry_holiday(self, holiday_csv):
        """本人向け・GM 向けの時刻表示に祝日名が付き、平日は曜日だけ。"""
        from backend.lib.time_awareness import compute_time_awareness, format_time_context
        ta = compute_time_awareness({}, "c1", None, now=datetime(2026, 11, 23, 10, 0, 0))
        assert ta.current_time_str == "2026-11-23(月・勤労感謝の日) 10:00:00"
        assert "（月・勤労感謝の日）" in format_time_context(datetime(2026, 11, 23, 10, 0))
        ta2 = compute_time_awareness({}, "c1", None, now=datetime(2026, 11, 24, 10, 0, 0))
        assert ta2.current_time_str == "2026-11-24(火) 10:00:00"


class TestParseHolidaysAsForm:
    """管理UIフォームの holidays_as 解釈（_parse_availability_schedule）を検証するテストクラス。

    1. 曜日キー・"off" はそのまま保存されること（大文字は小文字へ正規化）。
    2. 未知の値・空は保存されないこと（＝祝日の特別扱いなし）。
    3. 曜日テンプレが空なら holidays_as も載らない（上書きする相手が無いため・例外日と同じ扱い）。
    """

    def _parse(self, payload):
        import json
        from backend.api.ui.characters import _parse_availability_schedule
        return _parse_availability_schedule({"availability_schedule_json": json.dumps(payload)})

    BLOCKS = [{"from": "09:00", "to": "18:00", "label": "仕事"}]

    def test_valid_values_kept(self):
        """sun / OFF は正規化して保存される。"""
        assert self._parse({"mon": self.BLOCKS, "holidays_as": "sun"})["holidays_as"] == "sun"
        assert self._parse({"mon": self.BLOCKS, "holidays_as": "OFF"})["holidays_as"] == "off"

    def test_invalid_values_dropped(self):
        """未知の値・空は保存しない。"""
        for v in ("holiday", "", None):
            assert "holidays_as" not in self._parse({"mon": self.BLOCKS, "holidays_as": v})

    def test_empty_template_drops_holidays_as(self):
        """曜日テンプレが空なら全体が None（holidays_as だけでは保存しない）。"""
        assert self._parse({"holidays_as": "sun"}) is None
