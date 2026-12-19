"""応答可能性ゲート（gate）のテスト — めぐり（巡り / Aliveness）Phase 5。

検証対象（docs/spec/aliveness.md §5.1〜5.2）:
    1. check_availability: 純関数の判定優先順位
       （away > 対面 > うつつシーン進行中 > 生活時間割）と日跨ぎ時間帯。
       away が対面より上なのは、本人の離席（take_leave・疲労離席）を対面中でも
       効かせるため（docs/adr/2026-12-13_schedule_legacy.md「離席を対面より上にした理由（2026-10-07）」）
    2. メッセージ預かり（escrow）: delivered=False 保存では封筒が作られず、
       配達（mark_messages_delivered）で初めて chat.message 封筒ができること。
       時間差注釈の整形
    3. 疲労離席: 発火式（体調圧 > θ_base + β×engagement / θ_hard 無条件）、
       away 設定・退去挨拶・chat.farewell(fatigue) 封筒
    4. take_leave: 呼べば必ず執行される権利（away 設定＋封筒＋上限クランプ）
    5. farewell judge の engagement パース（縮退込み）
"""

import uuid
from datetime import datetime, timedelta

from backend.character_actions.leaver import Leaver
from backend.services.gate.availability import (
    check_availability,
    format_escrow_annotation,
    is_usual_scene_running,
    mark_usual_scene_running,
)
from backend.services.gate.fatigue import check_fatigue_leave
from backend.services.pressure.engine import _RHYTHM_AMPLITUDE


def _make_character(sqlite_store, name="はるテスト", **kwargs):
    """テスト用キャラクターを1体作成して返すヘルパ。"""
    char_id = str(uuid.uuid4())
    sqlite_store.create_character(character_id=char_id, name=name)
    if kwargs:
        sqlite_store.update_character(char_id, **kwargs)
    return char_id, name


class _FakeChar:
    """check_availability に渡す Character スタブ（純関数テスト用）。"""

    def __init__(self, face_to_face=0, away_until=None, away_reason=None, schedule=None):
        self.face_to_face_mode = face_to_face
        self.away_until = away_until
        self.away_reason = away_reason
        self.availability_schedule = schedule


# 月曜の昼（2026-07-06 は月曜）
_MONDAY_NOON = datetime(2026, 7, 6, 12, 30)


class TestCheckAvailability:
    """check_availability の判定優先順位と時間割の解釈を検証するテストクラス。"""

    def test_default_available(self):
        """設定なし（スケジュール空・away なし）は available。"""
        a = check_availability(_FakeChar(), _MONDAY_NOON)
        assert a.available is True and a.reason == ""

    def test_none_character_available(self):
        """キャラ未解決（None）はゲート対象外として available。"""
        assert check_availability(None).available is True

    def test_schedule_blocks(self):
        """生活時間割の応答不可時間帯に入っていれば unavailable(ラベル)。"""
        schedule = {"mon": [{"from": "09:00", "to": "18:00", "label": "仕事"}]}
        a = check_availability(_FakeChar(schedule=schedule), _MONDAY_NOON)
        assert a.available is False and a.reason == "仕事"
        # 時間帯の外（夜）は available
        evening = _MONDAY_NOON.replace(hour=20)
        assert check_availability(_FakeChar(schedule=schedule), evening).available

    def test_schedule_overnight_block(self):
        """from > to は日跨ぎ（23:00〜06:00 = 就寝など）として扱う。"""
        schedule = {"mon": [{"from": "23:00", "to": "06:00", "label": "就寝"}]}
        late = _MONDAY_NOON.replace(hour=23, minute=30)
        early = _MONDAY_NOON.replace(hour=5, minute=0)
        assert check_availability(_FakeChar(schedule=schedule), late).available is False
        assert check_availability(_FakeChar(schedule=schedule), early).available is False
        assert check_availability(_FakeChar(schedule=schedule), _MONDAY_NOON).available

    def test_away_blocks_until_expiry(self):
        """away_until が未来なら unavailable(理由)、過ぎれば自動解除。"""
        char = _FakeChar(
            away_until=_MONDAY_NOON + timedelta(hours=2), away_reason="疲労のため休息中",
        )
        a = check_availability(char, _MONDAY_NOON)
        assert a.available is False and a.reason == "疲労のため休息中"
        after = _MONDAY_NOON + timedelta(hours=3)
        assert check_availability(char, after).available is True

    def test_face_to_face_overrides_schedule(self):
        """対面モード中は時間割・うつつ進行中に関係なく available（目の前にいる）。"""
        char = _FakeChar(
            face_to_face=1,
            schedule={"mon": [{"from": "00:00", "to": "23:59", "label": "仕事"}]},
        )
        assert check_availability(char, _MONDAY_NOON).available is True
        assert check_availability(
            char, _MONDAY_NOON, usual_scene_running=True
        ).available is True

    def test_away_overrides_face_to_face(self):
        """対面中でも away_until が未来なら unavailable（本人の離席は対面より強い）。

        旧仕様（対面 > away）では、対面中に take_leave や疲労離席が発火しても
        次の発言で即応答させられていた。期限が過ぎれば対面の OnTime に戻る。
        """
        char = _FakeChar(
            face_to_face=1,
            away_until=_MONDAY_NOON + timedelta(hours=2),
            away_reason="ちょっと外の空気を吸ってくる",
        )
        a = check_availability(char, _MONDAY_NOON)
        assert a.available is False and a.state == "offline"
        assert a.reason == "ちょっと外の空気を吸ってくる"
        after = _MONDAY_NOON + timedelta(hours=3)
        assert check_availability(char, after).state == "OnTime"

    def test_usual_scene_running_blocks(self):
        """うつつシーン進行中は unavailable("usual_scene")。"""
        a = check_availability(_FakeChar(), _MONDAY_NOON, usual_scene_running=True)
        assert a.available is False and a.reason == "usual_scene"

    def test_usual_scene_marker_ttl(self, sqlite_store):
        """進行中マーカーは TTL（30分）を超えると無視される（クラッシュ耐性）。"""
        char_id, _ = _make_character(sqlite_store)
        mark_usual_scene_running(sqlite_store, char_id, True)
        assert is_usual_scene_running(sqlite_store, char_id) is True
        # TTL 超過を再現
        assert is_usual_scene_running(
            sqlite_store, char_id, now=datetime.now() + timedelta(minutes=31)
        ) is False
        mark_usual_scene_running(sqlite_store, char_id, False)
        assert is_usual_scene_running(sqlite_store, char_id) is False


class TestEscrow:
    """メッセージ預かり（escrow）の保存・配達・封筒タイミングを検証するテストクラス。

    「呼ばれなければ継続できない」の実装 — 預かり中のメッセージはキャラの身に
    まだ起きていないため封筒に載らず、配達の瞬間に chat.message 封筒ができる。
    """

    def _make_session(self, sqlite_store, char_name):
        """キャラ名に紐づく 1on1 セッションを作るヘルパ。"""
        sid = str(uuid.uuid4())
        sqlite_store.create_chat_session(session_id=sid, model_id=f"{char_name}@d")
        return sid

    def test_escrowed_message_has_no_envelope(self, sqlite_store):
        """delivered=False で保存されたメッセージは封筒を作らない。"""
        char_id, char_name = _make_character(sqlite_store)
        sid = self._make_session(sqlite_store, char_name)
        msg_id = str(uuid.uuid4())
        sqlite_store.create_chat_message(
            message_id=msg_id, session_id=sid, role="user",
            content="仕事中に送ったメッセージ", delivered=False,
        )
        assert sqlite_store.list_timeline_events(char_id) == []
        pending = sqlite_store.list_undelivered_messages(sid)
        assert [m.id for m in pending] == [msg_id]

    def test_delivery_creates_envelope(self, sqlite_store):
        """配達で delivered_at が立ち、chat.message 封筒（occurred_at=配達時刻）ができる。"""
        char_id, char_name = _make_character(sqlite_store)
        sid = self._make_session(sqlite_store, char_name)
        msg_id = str(uuid.uuid4())
        sqlite_store.create_chat_message(
            message_id=msg_id, session_id=sid, role="user",
            content="預かり分", delivered=False,
        )
        sqlite_store.mark_messages_delivered([msg_id])
        assert sqlite_store.list_undelivered_messages(sid) == []
        events = sqlite_store.list_timeline_events(char_id)
        assert len(events) == 1
        assert events[0].event_type == "chat.message"
        assert events[0].source_id == msg_id

    def test_delivery_is_idempotent(self, sqlite_store):
        """二重配達しても封筒は増えない（delivered_at IS NULL のみ対象）。"""
        char_id, char_name = _make_character(sqlite_store)
        sid = self._make_session(sqlite_store, char_name)
        msg_id = str(uuid.uuid4())
        sqlite_store.create_chat_message(
            message_id=msg_id, session_id=sid, role="user",
            content="a", delivered=False,
        )
        sqlite_store.mark_messages_delivered([msg_id])
        sqlite_store.mark_messages_delivered([msg_id])
        assert len(sqlite_store.list_timeline_events(char_id)) == 1

    def test_sessions_with_undelivered(self, sqlite_store):
        """配達スケジューラ用の未配達セッション一覧が件数・最古到着時刻付きで返る。"""
        _, char_name = _make_character(sqlite_store)
        sid = self._make_session(sqlite_store, char_name)
        for i in range(2):
            sqlite_store.create_chat_message(
                message_id=str(uuid.uuid4()), session_id=sid, role="user",
                content=f"m{i}", delivered=False,
            )
        rows = sqlite_store.list_sessions_with_undelivered()
        assert len(rows) == 1
        session, count, oldest_at = rows[0]
        assert session.id == sid and count == 2
        # 最古到着時刻はチェック間隔格子の起点（schedule.md §5）
        msgs = sqlite_store.list_undelivered_messages(sid)
        assert oldest_at == min(m.created_at for m in msgs)

    def test_escrow_annotation_format(self, sqlite_store):
        """時間差注釈が送信時刻付きで本文の前に付く（DB は変更しない）。"""
        _, char_name = _make_character(sqlite_store)
        sid = self._make_session(sqlite_store, char_name)
        msg_id = str(uuid.uuid4())
        sqlite_store.create_chat_message(
            message_id=msg_id, session_id=sid, role="user",
            content="本文", delivered=False,
        )
        msg = sqlite_store.list_undelivered_messages(sid)[0]
        annotated = format_escrow_annotation(msg)
        assert "席を外している間に届いていた" in annotated
        assert annotated.endswith("本文")


class TestFatigueLeave:
    """疲労離席の発火式と執行内容を検証するテストクラス。

    体調圧は封筒の純関数なので、封筒を大量投入して高圧状態を作って検証する。

    【体調圧の内訳とフレーキーの罠】
    体調圧 body = clamp(疲労成分 + リズム成分) で、2つの成分の性質が違う:
      - 疲労成分: 封筒だけで決まる。_exhaust(count=300) を now 直前の1分刻みで
        積むと load ≈ 280、平常 load（当日しか封筒が無いのでコールドスタート既定
        45件/日 × 2.055 ≈ 92.5）との比が ≈ 3.03 で HEADROOM(3.0) をわずかに超え、
        疲労成分は上限 1.0 に張り付く。
      - リズム成分: character_id をシードにした固有周期の波で、
        ±_RHYTHM_AMPLITUDE/2（= ±0.125）の範囲で振れる。_make_character は
        毎回ランダムな uuid を作るため、テスト実行ごとに位相が変わる。
    したがってこのフィクスチャの体調圧は [1.0 - 0.125, 1.0] = [0.875, 1.0] の
    どこかに**実行ごとランダムに**落ちる。かつて θ_hard=0.9 を置いていたため、
    リズムの谷（sin < -0.8 の区間、確率 ≈ 20%）を引いた回だけ発火せず落ちていた。

    【決定的にする方針】
    閾値はリズム成分の振れ幅を差し引いた「体調圧が取りうる最小値」より下に置く
    （_HARD_SAFE_THETA）。プロダクションのリズム成分・疲労式はいじらない
    （テストでしか起きない問題なのでテスト側で吸収する）。振幅定数は engine から
    import して導出するので、振幅が変わっても追従する。
    """

    # 体調圧が取りうる最小値（疲労成分 1.0 − リズム成分の谷 _RHYTHM_AMPLITUDE/2）から
    # さらに余裕を引いた θ_hard。疲労成分が 1.0 にクランプされる前提なので、
    # 疲労成分の比がちょうど HEADROOM 付近（≈3.03）で 1.0 をわずかに下回るような
    # 計算誤差・定数調整にも耐えるよう 0.05 の余裕を持たせる。
    _HARD_SAFE_THETA = 1.0 - _RHYTHM_AMPLITUDE / 2 - 0.05

    def _exhaust(self, sqlite_store, char_id, count=300, base=None):
        """直近数時間に本人の発言を大量に積んで体調圧を最大化するヘルパ。

        疲労に数えるのは外に向けてやったことだけなので、actor は本人（character）にする。

        1分刻みで詰めるのは、体調圧が**平常との比の対数**になったため。
        5分刻み（25時間に散る）だと減衰で load が目減りし、リズム成分（±0.125）の
        位相次第で θ を跨いだり跨がなかったりしてフレーキーになる。
        """
        base = base or datetime.now()
        for i in range(count):
            sqlite_store.record_timeline_event(
                character_id=char_id, event_type="scene.turn", actor="character",
                origin="usual", occurred_at=base - timedelta(minutes=i),
            )

    def test_no_fatigue_config_never_fires(self, sqlite_store):
        """farewell_config に fatigue が無ければ発火しない（機能オプトイン）。"""
        char_id, char_name = _make_character(sqlite_store)
        now = datetime(2026, 7, 10, 12, 0)
        self._exhaust(sqlite_store, char_id, count=300, base=now)
        fired = check_fatigue_leave(
            sqlite_store, char_id, char_name, "s1", farewell_config={},
            now=now,
        )
        assert fired is False

    def test_fires_on_hard_threshold(self, sqlite_store):
        """体調圧が θ_hard 超なら没入度に関係なく無条件発火（限界は限界）。

        θ_hard はリズム成分の谷を考慮した _HARD_SAFE_THETA を使う（クラス docstring 参照）。
        θ_base は到達不能な値（2.0）に固定し、相対閾値（θ_base + β×engagement）の
        経路では発火し得ないようにする。これで「θ_hard の無条件発火」の分岐だけを
        確実に検証できる（θ_base を既定の p75 に任せると、どちらの経路で発火したのか
        区別できず、テストの主張がぼやける）。
        """
        char_id, char_name = _make_character(sqlite_store)
        sid = str(uuid.uuid4())
        sqlite_store.create_chat_session(session_id=sid, model_id=f"{char_name}@d")
        now = datetime(2026, 7, 10, 12, 0)
        self._exhaust(sqlite_store, char_id, count=300, base=now)
        fired = check_fatigue_leave(
            sqlite_store, char_id, char_name, sid,
            farewell_config={"fatigue": {
                "theta_base": 2.0,  # 相対閾値の経路を封じる
                "theta_hard": self._HARD_SAFE_THETA,
            }},
            engagement=1.0,  # 夢中でも限界は限界
            now=now,
        )
        assert fired is True
        char = sqlite_store.get_character(char_id)
        assert char.away_until is not None and char.away_until > now
        assert "休息" in char.away_reason
        # 退去挨拶（システムメッセージ）が保存されている
        msgs = sqlite_store.list_chat_messages(sid)
        assert any(m.is_system_message for m in msgs)
        # chat.farewell(fatigue) 封筒が正本に載る
        farewells = sqlite_store.list_timeline_events(
            char_id, event_type_prefixes=["chat.farewell"],
        )
        assert farewells[0].payload["farewell_type"] == "fatigue"

    def test_fatigue_leave_effective_in_face_to_face(self, sqlite_store):
        """対面中に疲労離席が発火しても、休息が明けるまで応答しない（対面は離席を握りつぶさない）。

        旧仕様では対面が away より優先され、挨拶を残して休んだはずのキャラが
        次の発言で即座に呼び戻されていた。対面フラグ自体は落とさない。
        """
        char_id, char_name = _make_character(sqlite_store, face_to_face_mode=1)
        sid = str(uuid.uuid4())
        sqlite_store.create_chat_session(session_id=sid, model_id=f"{char_name}@d")
        now = datetime(2026, 7, 10, 12, 0)
        self._exhaust(sqlite_store, char_id, count=300, base=now)
        fired = check_fatigue_leave(
            sqlite_store, char_id, char_name, sid,
            # θ_hard はリズム成分の谷を考慮した値にする（クラス docstring「フレーキーの罠」）
            farewell_config={"fatigue": {
                "theta_base": 2.0,
                "theta_hard": self._HARD_SAFE_THETA,
            }},
            engagement=1.0,
            now=now,
        )
        assert fired is True
        char = sqlite_store.get_character(char_id)
        assert char.face_to_face_mode == 1
        a = check_availability(char, now + timedelta(minutes=1))
        assert a.available is False and a.state == "offline"

    def test_engagement_raises_threshold(self, sqlite_store):
        """没入度が高いと閾値が持ち上がり、同じ体調圧でも発火しない。"""
        char_id, char_name = _make_character(sqlite_store)
        sid = str(uuid.uuid4())
        sqlite_store.create_chat_session(session_id=sid, model_id=f"{char_name}@d")
        # 体調圧を「θ_base とβ持ち上げの間」に置くための調整はイベント数では難しいので、
        # θ を直接調整して式の分岐だけを検証する（体調圧はこのフィクスチャで最大近く）。
        now = datetime(2026, 7, 10, 12, 0)
        self._exhaust(sqlite_store, char_id, count=300, base=now)
        # θ_base=0.5, β=0.6 → engagement=1.0 で閾値 1.1（体調圧 <= 1.0 なので発火しない）
        fired_engaged = check_fatigue_leave(
            sqlite_store, char_id, char_name, sid,
            farewell_config={"fatigue": {
                "theta_base": 0.5, "beta": 0.6, "theta_hard": 1.1,
            }},
            engagement=1.0,
            now=now,
        )
        assert fired_engaged is False
        # engagement=0.0 なら閾値 0.5 → 発火する
        fired_bored = check_fatigue_leave(
            sqlite_store, char_id, char_name, sid,
            farewell_config={"fatigue": {
                "theta_base": 0.5, "beta": 0.6, "theta_hard": 1.1,
            }},
            engagement=0.0,
            now=now,
        )
        assert fired_bored is True


class TestTakeLeave:
    """take_leave ツール（本人宣言の離席）を検証するテストクラス。"""

    def test_take_leave_sets_away_and_envelope(self, sqlite_store):
        """執行で away 状態＋chat.farewell(take_leave) 封筒ができる。"""
        char_id, _ = _make_character(sqlite_store)
        sid = str(uuid.uuid4())
        leaver = Leaver(char_id, sid, sqlite_store)
        result = leaver.take_leave(reason="少し一人になりたい", hours=3)
        assert "席を外した" in result
        char = sqlite_store.get_character(char_id)
        assert char.away_reason == "少し一人になりたい"
        assert char.away_until > datetime.now() + timedelta(hours=2.5)
        ev = sqlite_store.list_timeline_events(
            char_id, event_type_prefixes=["chat.farewell"],
        )[0]
        assert ev.payload["farewell_type"] == "take_leave"

    def test_take_leave_effective_in_face_to_face(self, sqlite_store):
        """対面中に take_leave しても、戻るまでは応答しない（呼べば必ず執行される権利）。

        対面フラグは落とさない — 席を外すのは「その場をいったん離れる」ことで、
        戻れば同じ空間に戻る。期限が過ぎれば対面の OnTime に戻ることも確認する。
        """
        char_id, _ = _make_character(sqlite_store, face_to_face_mode=1)
        Leaver(char_id, str(uuid.uuid4()), sqlite_store).take_leave(
            reason="少し一人になりたい", hours=1,
        )
        char = sqlite_store.get_character(char_id)
        assert char.face_to_face_mode == 1
        a = check_availability(char)
        assert a.available is False and a.reason == "少し一人になりたい"
        back = datetime.now() + timedelta(hours=1, minutes=5)
        assert check_availability(char, back).state == "OnTime"

    def test_hours_clamped(self, sqlite_store):
        """離席時間は上限12時間・不正値は既定2時間にクランプされる。"""
        char_id, _ = _make_character(sqlite_store)
        leaver = Leaver(char_id, None, sqlite_store)
        leaver.take_leave(reason="長期休暇", hours=100)
        char = sqlite_store.get_character(char_id)
        assert char.away_until <= datetime.now() + timedelta(hours=12.1)
        leaver.take_leave(reason="変な値", hours="abc")
        char = sqlite_store.get_character(char_id)
        assert char.away_until <= datetime.now() + timedelta(hours=2.1)


class TestEngagementParsing:
    """ambience judge 応答の engagement パース（縮退込み）を検証するテストクラス。"""

    def test_engagement_parsed_and_clamped(self):
        """JSON の engagement が AmbienceReading に載り、範囲外はクランプされる。"""
        from backend.character_actions.ambience_judge import _parse_judge_response
        parsed = _parse_judge_response(
            '{"emotions": {"anger": 0.1}, "engagement": 0.9, "should_exit": false}'
        )
        assert parsed["engagement"] == 0.9

    def test_missing_engagement_defaults(self):
        """engagement フィールドが無い judge 応答でもパースは成立する（0.5 縮退は detect 側）。"""
        from backend.character_actions.ambience_judge import _parse_judge_response
        parsed = _parse_judge_response(
            '{"emotions": {}, "should_exit": false, "farewell_type": null}'
        )
        assert "engagement" not in parsed  # detect() が 0.5 に縮退させる


class TestParseAvailabilitySchedule:
    """生活時間割フォームの解釈 _parse_availability_schedule を検証するテストクラス。

    管理UI（キャラ編集画面）の JS が編集内容を availability_schedule_json という
    隠しフィールドへ JSON 直列化して送る。バックエンドはこの JSON を検証し、
    壊れたブロックを捨てて characters.availability_schedule 用の dict へ正規化する。

    ここで検証するのは以下の4点:
        1. 正常系: 曜日ごとの時間帯（from/to/label）がそのまま採用されること。
           label 省略ブロックや日跨ぎ（from > to）もそのまま通ること。
        2. 空・未指定・非 dict は None（＝常時応答可能・NULL 保存）へ倒れること。
        3. 時刻フォーマット不正（"bad" / "24:00" 等）のブロックだけが捨てられ、
           同じ曜日の妥当なブロックは残ること。
        4. 全曜日が空になった場合は None を返すこと（半端入力の掃除結果が空でも安全）。
    """

    def _parser(self):
        """テスト対象の解釈関数を取得するヘルパ（import をテスト内に閉じる）。"""
        from backend.api.ui.characters import _parse_availability_schedule
        return _parse_availability_schedule

    def test_normal_case_keeps_blocks(self):
        """正常な曜日・時間帯はそのまま採用され、label 省略・日跨ぎも通る。"""
        import json
        parse = self._parser()
        form = {
            "availability_schedule_json": json.dumps({
                "mon": [{"from": "09:00", "to": "18:00", "label": "仕事"}],
                "wed": [{"from": "23:00", "to": "06:00"}],  # 日跨ぎ・label 省略
            })
        }
        result = parse(form)
        assert result == {
            "mon": [{"from": "09:00", "to": "18:00", "label": "仕事"}],
            "wed": [{"from": "23:00", "to": "06:00"}],
        }

    def test_empty_or_invalid_returns_none(self):
        """空文字・未指定・"{}"・非 dict JSON はすべて None（常時応答可能）へ倒れる。"""
        parse = self._parser()
        assert parse({}) is None
        assert parse({"availability_schedule_json": ""}) is None
        assert parse({"availability_schedule_json": "{}"}) is None
        assert parse({"availability_schedule_json": "not json"}) is None
        assert parse({"availability_schedule_json": "[1,2,3]"}) is None  # 配列は dict でない

    def test_broken_blocks_dropped_valid_kept(self):
        """時刻不正のブロックだけ捨て、同じ曜日の妥当なブロックは残る。"""
        import json
        parse = self._parser()
        form = {
            "availability_schedule_json": json.dumps({
                "tue": [
                    {"from": "bad", "to": "18:00"},   # 開始が不正 → 捨てる
                    {"from": "10:00", "to": "24:00"},  # 終了が範囲外 → 捨てる
                    {"from": "10:00", "to": "12:00"},  # 妥当 → 残す
                ],
                "fri": [],  # 空リストの曜日はキーごと消える
            })
        }
        result = parse(form)
        assert result == {"tue": [{"from": "10:00", "to": "12:00"}]}

    def test_all_blocks_dropped_returns_none(self):
        """全ブロックが不正で掃除の結果が空になった場合は None を返す。"""
        import json
        parse = self._parser()
        form = {
            "availability_schedule_json": json.dumps({
                "mon": [{"from": "bad", "to": "bad"}],
                "sun": [{"foo": "bar"}],  # dict だが時刻キー無し
            })
        }
        assert parse(form) is None

    def test_exceptions_normalized_and_past_dropped(self):
        """例外日は as/label だけに正規化され、過ぎた日付と不正 as は捨てられる。

        「テンプレを書き換えて翌週に戻す」運用をやめるための機構なので、
        過去日をここで落とすことが仕様（戻し忘れが構造的に起きない）。
        """
        import json
        from datetime import date, timedelta
        parse = self._parser()
        today = date.today()
        future = (today + timedelta(days=3)).isoformat()
        past = (today - timedelta(days=1)).isoformat()
        form = {
            "availability_schedule_json": json.dumps({
                "mon": [{"from": "09:00", "to": "18:00"}],
                "exceptions": {
                    future: {"as": "sun", "label": "お盆休み", "noise": 1},
                    today.isoformat(): {"as": "off"},
                    past: {"as": "sun"},          # 過去日 → 捨てる
                    "2026-99-99": {"as": "sun"},  # 日付として不正 → 捨てる
                    (today + timedelta(days=4)).isoformat(): {"as": "holiday"},  # 不正 as
                },
            })
        }
        result = parse(form)
        assert result["exceptions"] == {
            future: {"as": "sun", "label": "お盆休み"},
            today.isoformat(): {"as": "off"},
        }

    def test_exceptions_dropped_when_no_weekday_blocks(self):
        """曜日テンプレが空なら例外日は上書きする相手が無いので載らない（None へ倒れる）。"""
        import json
        from datetime import date, timedelta
        parse = self._parser()
        form = {
            "availability_schedule_json": json.dumps({
                "exceptions": {(date.today() + timedelta(days=1)).isoformat(): {"as": "sun"}},
            })
        }
        assert parse(form) is None


class TestResolveDayBlocks:
    """例外日の解決 resolve_day_blocks（schedule.md §2）を検証するテストクラス。

    曜日の繰り返しだけでは「今週の水曜だけ休み」を表現できないため、同じ JSON 内の
    exceptions に日付キーの上書きを置ける。ここで検証するのは以下:

        1. 例外なしの日は素の曜日テンプレが返ること。
        2. as: <曜日> はその曜日のブロックを流用すること（「この日は日曜ということにする」）。
        3. as: "off" は空（予定なし）を返すこと。
        4. 壊れた例外（未知の as・非 dict・日付キー違い）は無視され曜日テンプレに戻ること。
        5. 二値経路 _schedule_block が同じ解決を通ること（例外日は応答可否にも効く）。
    """

    SCHEDULE = {
        "wed": [{"from": "09:00", "to": "18:00", "label": "仕事"}],
        "sun": [{"from": "13:00", "to": "15:00", "label": "昼寝"}],
    }

    def _resolve(self):
        from backend.services.gate.availability import resolve_day_blocks
        return resolve_day_blocks

    def test_no_exception_uses_weekday(self):
        """例外が無ければその日の曜日テンプレがそのまま返る。"""
        from datetime import date
        assert self._resolve()(self.SCHEDULE, date(2026, 8, 12)) == self.SCHEDULE["wed"]

    def test_exception_borrows_other_weekday(self):
        """as: <曜日> はその曜日のブロックを流用する（水曜を日曜扱い）。"""
        from datetime import date
        sched = dict(self.SCHEDULE, exceptions={"2026-08-12": {"as": "sun"}})
        assert self._resolve()(sched, date(2026, 8, 12)) == self.SCHEDULE["sun"]
        # 例外を張っていない翌週の水曜は素の曜日テンプレのまま
        assert self._resolve()(sched, date(2026, 8, 19)) == self.SCHEDULE["wed"]

    def test_exception_off_returns_empty(self):
        """as: "off" はその日の時間帯を全部外す（終日そのままの時間）。"""
        from datetime import date
        sched = dict(self.SCHEDULE, exceptions={"2026-08-12": {"as": "off"}})
        assert self._resolve()(sched, date(2026, 8, 12)) == []

    def test_broken_exception_falls_back_to_weekday(self):
        """未知の as・非 dict の例外は無視され、曜日テンプレへ戻る。"""
        from datetime import date
        resolve = self._resolve()
        for broken in ({"as": "holiday"}, {"as": ""}, "sun", None, []):
            sched = dict(self.SCHEDULE, exceptions={"2026-08-12": broken})
            assert resolve(sched, date(2026, 8, 12)) == self.SCHEDULE["wed"]
        # exceptions 自体が dict でない場合も曜日テンプレ
        assert resolve(dict(self.SCHEDULE, exceptions="x"), date(2026, 8, 12)) \
            == self.SCHEDULE["wed"]

    def test_binary_gate_sees_exception(self):
        """二値経路（_schedule_block）も例外日を通す — 休みの日は仕事ラベルが出ない。"""
        from datetime import datetime
        from backend.services.gate.availability import _schedule_block
        sched = dict(self.SCHEDULE, exceptions={"2026-08-12": {"as": "sun"}})
        # 水曜 10:00 は本来「仕事」だが、日曜扱いなので該当なし
        assert _schedule_block(sched, datetime(2026, 8, 12, 10, 0)) is None
        # 日曜テンプレの昼寝時間には掛かる
        assert _schedule_block(sched, datetime(2026, 8, 12, 14, 0)) == "昼寝"
