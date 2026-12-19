"""圧力（pressure）のテスト — めぐり（巡り / Aliveness）Phase 3。

検証対象（docs/spec/aliveness.md §4.1〜4.2）:
    1. 純関数性: 圧力は保存されず、封筒＋体質＋時刻から毎回同じ値が出る
    2. 社会圧: 接触からの経過で単調増加・相手別重み（関係の厚み×体質の鋭さ）で
       減衰量が変わる・同日の接触件数と対面かどうかが頭打ち付きで安らぎに反映される
    3. 退屈圧: イベント密度・多様性の低さで上がり、賑やかなタイムラインで下がる
    4. 体調圧: 疲労成分（イベント密度の減衰積分）＋リズム成分（決定論の波）。
       正規化はキャラ自身の平常活動量から動的に導き、回復は静かな日の指数減衰が担う
       （夜間バッチ night.* は活動でも回復でもなく無視される）
    5. 淡白な一行: 閾値を超えた圧だけが物理の報告として言語化される
    6. 体質インタビュー: 返答パースの堅牢性・ルーブリックの決定論写像
    7. 動機ブロック: 圧力の一行＋意図＋話題権の明文化がプロンプトに載る
"""

import uuid

import pytest
from datetime import datetime, timedelta

from backend.services.chat.request_builder import build_system_prompt, build_turn_annotation
from backend.services.pressure.engine import (
    _BODY_GOOD_LINES,
    _BODY_HIGH_LINES,
    _BODY_MID_LINES,
    _BOREDOM_GOOD_LINES,
    _BOREDOM_HIGH_LINES,
    _BOREDOM_MID_LINES,
    _FATIGUE_DEFAULT_RATE,
    _FATIGUE_MIN_RATE,
    _FATIGUE_ONSET_RATE,
    _SOCIAL_GOOD_LINES,
    _SOCIAL_HIGH_LINES,
    _SOCIAL_MID_LINES,
    DEFAULT_PROFILE,
    _baseline_activity_rate,
    _is_outward_act,
    _canonical_label_map,
    _FORMULA_EPOCH,
    compute_speech_thresholds,
    _partner_of,
    compute_boredom,
    compute_body,
    compute_pressures,
    compute_social,
    merge_profile,
    pressure_plain_lines,
    record_pressure_meters,
    rhythm_component,
)
from backend.services.pressure.interview import (
    answers_to_profile,
    parse_interview_answers,
)


def _make_character(sqlite_store, name="はるテスト"):
    """テスト用キャラクターを1体作成して返すヘルパ。"""
    char_id = str(uuid.uuid4())
    sqlite_store.create_character(character_id=char_id, name=name)
    return char_id, name


class _FakeEvent:
    """圧力計算に渡す封筒のスタブ（純関数テスト用の最小属性セット）。"""

    def __init__(
        self, event_type, occurred_at, actor=None, counterpart=None, origin="real",
        modality=None,
    ):
        self.event_type = event_type
        self.occurred_at = occurred_at
        self.actor = actor
        self.counterpart = counterpart
        self.origin = origin
        self.modality = modality


_NOW = datetime(2026, 7, 6, 12, 0, 0)


def _chat_event(days_ago: float, modality: str | None = None, actor: str = "user"):
    """days_ago 日前の chat.message 封筒スタブを作るヘルパ。"""
    return _FakeEvent(
        "chat.message", _NOW - timedelta(days=days_ago), actor=actor, modality=modality,
    )


def _acts_on_day(days_ago: int, count: int):
    """days_ago 日前に本人が count 回発言した封筒（疲労に数える側）を作るヘルパ。"""
    return _events_on_day(days_ago, count, actor="character")


def _events_on_day(days_ago: int, count: int, actor: str = "user"):
    """days_ago 日前の「同一日内」に count 件の chat.message を作るヘルパ。

    分単位のオフセットで同じ日付内に収める（時間の広がりで日付を跨がせない）。
    平常件数/日 の算出テストで、日ごとの件数を厳密に制御するために使う。
    """
    base = _NOW - timedelta(days=days_ago)
    return [
        _FakeEvent("chat.message", base + timedelta(minutes=m), actor=actor)
        for m in range(count)
    ]


class TestSocialPressure:
    """社会圧の計算を検証するテストクラス。

    接触なし→最大、直近接触→低下、経過で単調増加、体質の鋭さと関係の重みで
    減衰量が変わること、同日の接触件数（対数）・対面かどうかが安らぎに反映される
    ことを確認する。

    社会圧は**キャラ自身の平常の安らぎとの比**で測る（平常=0.5）。かつての
    `clamp(1 - relief)` は relief が1を超えた分を捨てるため、よく話す子ほど 0 に
    張り付いた。平常比になったことで守るべき性質は次のとおり:

    - 毎日同じように話していれば 0.5 前後（張り付かない）
    - 普段どおりの状態から無接触が続くと日ごとに上がる。人恋しい側は緩やかで、
      3〜4日で 0.6（穏やかな一行）・約10日で 0.8（強い一行）に届く
    - たくさん話す子ほど平常が高く、同じ接触でも安らぎが相対的に小さい（慣れ）
    - 封筒が7日分に満たない間はコールドスタートの平常で計算する
    """

    def test_no_contact_is_max(self):
        """対人イベントゼロなら社会圧は 1.0。"""
        profile = merge_profile(None)
        assert compute_social([], _NOW, profile, lambda p: 0.5) == 1.0

    def test_recent_contact_lowers_pressure(self):
        """直近の接触があるほど圧が低く、時間経過で単調に上がる。"""
        profile = merge_profile(None)
        w = lambda p: 0.8  # noqa: E731
        fresh = compute_social([_chat_event(0.1)], _NOW, profile, w)
        stale = compute_social([_chat_event(3.0)], _NOW, profile, w)
        old = compute_social([_chat_event(10.0)], _NOW, profile, w)
        assert fresh < stale < old

    def test_same_day_messages_give_diminishing_boost(self):
        """同日の発言が多いほど安らぐが、対数なのでスパムで無限には積み上がらない。"""
        profile = merge_profile(None)
        w = lambda p: 0.8  # noqa: E731
        one = compute_social([_chat_event(3.0)], _NOW, profile, w)
        six = compute_social([_chat_event(3.0) for _ in range(6)], _NOW, profile, w)
        sixty = compute_social([_chat_event(3.0) for _ in range(60)], _NOW, profile, w)
        spam = compute_social([_chat_event(3.0) for _ in range(600)], _NOW, profile, w)
        # 発言が多い日ほど安らぎが増え、圧は下がる（6件で頭打ちにはならない）
        assert spam < sixty < six < one
        # ただし3日前の1日分は、600件送っても平常以上には安らがない
        assert spam > 0.5

    def test_face_to_face_relieves_more_than_text(self):
        """同じ回数の接触でも、対面がある日はテキストのみの日より安らぐ。"""
        profile = merge_profile(None)
        w = lambda p: 0.8  # noqa: E731
        text_only = compute_social(
            [_chat_event(3.0) for _ in range(3)], _NOW, profile, w,
        )
        with_face = compute_social(
            [_chat_event(3.0, modality="face")] + [_chat_event(3.0) for _ in range(2)],
            _NOW, profile, w,
        )
        assert with_face < text_only

    def test_sharpness_discounts_light_relations(self):
        """鋭さが高い体質では、軽い関係（重み小）の接触がほぼ安らぎにならない。"""
        events = [_FakeEvent(
            "scene.turn", _NOW - timedelta(hours=6), actor="npc:通りすがり",
        )]
        light = lambda p: 0.35  # noqa: E731
        soft = merge_profile({"social": {"sharpness": 0.0}})
        sharp = merge_profile({"social": {"sharpness": 1.0}})
        # 本命（重み0.9）が別にいる前提。渡さないと唯一の接触相手が正規化の分母に
        # なり、通りすがりでも満額安らいでしまう
        p_soft = compute_social(events, _NOW, soft, light, top_weight=0.9)
        p_sharp = compute_social(events, _NOW, sharp, light, top_weight=0.9)
        # 誰でもいい派は通りすがりでも安らぐが、特定の人派はほぼ安らがない
        assert p_soft < p_sharp
        assert p_sharp > 0.9

    def test_heavy_relation_relieves_even_sharp(self):
        """鋭い体質でも、厚い関係（重み大）の接触は安らぎになる。"""
        events = [_FakeEvent(
            "scene.turn", _NOW - timedelta(hours=6), actor="npc:親友",
        )]
        sharp = merge_profile({"social": {"sharpness": 1.0}})
        p = compute_social(events, _NOW, sharp, lambda p: 0.9)
        assert p < 0.6

    @staticmethod
    def _steady_events(days: int, per_day: int, until_days_ago: int = 0):
        """毎日 per_day 件ずつユーザと話してきた封筒を作る（until_days_ago 日前まで）。"""
        events = []
        for d in range(days, until_days_ago - 1, -1):
            events.extend(_events_on_day(d, per_day))
        return events

    def test_steady_contact_sits_near_middle(self):
        """毎日同じように話していれば、0 に張り付かず平常付近（0.5前後）にいる。"""
        profile = merge_profile(None)
        p = compute_social(self._steady_events(29, 20), _NOW, profile, lambda p: 0.8)
        assert 0.4 <= p <= 0.6

    def test_silence_rises_gradually(self):
        """普段どおりの状態から無接触が続くと、日ごとに緩やかに上がる。

        合意した体感: 3〜4日ぶりの連絡で「そういえば」と気づく（0.6前後）、
        空白1週間でも強い一行（0.8）にはまだ届かない、10日を超えると届く。
        """
        profile = merge_profile(None)
        w = lambda p: 0.8  # noqa: E731

        def after_gap(days):
            return compute_social(
                self._steady_events(29, 20, until_days_ago=days), _NOW, profile, w,
            )

        two, four, seven, twelve = after_gap(2), after_gap(4), after_gap(7), after_gap(12)
        assert two < four < seven < twelve
        assert two < 0.6
        assert 0.6 <= four < 0.8
        assert seven < 0.8
        assert twelve >= 0.8

    def test_heavy_talker_habituates(self):
        """たくさん話す子ほど平常が高く、同じ接触でも安らぎが相対的に小さい（慣れ）。"""
        profile = merge_profile(None)
        w = lambda p: 0.8  # noqa: E731
        # 直近3日は双方とも同じ（1日1件）。違うのはそれ以前の平常
        recent = [ev for d in (2, 1, 0) for ev in _events_on_day(d, 1)]
        light = self._steady_events(29, 1, until_days_ago=3) + recent
        heavy = []
        for d in range(29, 2, -1):
            heavy.extend(_events_on_day(d, 1))
            heavy.extend(_FakeEvent("chat.message", ev.occurred_at, actor="user", modality="face")
                         for ev in _events_on_day(d, 50))
        heavy += recent
        assert compute_social(heavy, _NOW, profile, w) > compute_social(light, _NOW, profile, w)

    def test_cold_start_uses_default_baseline(self):
        """封筒が7日分に満たない新しいキャラでも、平常の既定値で計算できる。"""
        profile = merge_profile(None)
        p = compute_social([_chat_event(0.05)], _NOW, profile, lambda p: 0.8)
        assert 0.0 < p < 0.6


class TestPartnerIdentification:
    """対人接触の「相手」判定を検証するテストクラス。

    うつつの封筒は GM が `@名前:` に書いた文字列がそのまま actor に入るため、
    次の2つの汚染が構造的に起きる。どちらも社会圧を誤らせるので明示的に守る:

    1. **キャラクター本人の混入** — GM は PC 本人の発話も `@<本人名>:` で書く。
       素通しすると「自分と会話して人恋しさが癒える」ことになる
       （はるの実測で30日に89件混入していた）。
    2. **同一人物の表記揺れ** — 「ひろこ」と「田中ひろこ」が別人として扱われ、
       relation スレッドと突合できずコールドスタート既定値へ落ちる。
       正規名の辞書は存在しない（未知 NPC を通す設計）ため、封筒に現れた
       ラベル集合だけから寄せ先を決める必要がある。
    """

    def test_self_is_not_a_partner(self):
        """本人名の npc: 発話は対人接触として数えない。"""
        ev = _FakeEvent("scene.turn", _NOW, actor="npc:はる")
        assert _partner_of(ev, self_name="はる") is None
        # 本人名を渡さなければ従来どおり相手として拾う（後方互換）
        assert _partner_of(ev) == "はる"

    def test_other_npc_is_still_a_partner(self):
        """本人以外の npc: 発話はこれまでどおり相手として拾う。"""
        ev = _FakeEvent("scene.turn", _NOW, actor="npc:田中ひろこ")
        assert _partner_of(ev, self_name="はる") == "田中ひろこ"

    def test_self_contact_does_not_relieve_social_pressure(self):
        """自分との会話ばかりの週は、社会圧が下がらない。"""
        events = [
            _FakeEvent("scene.turn", _NOW - timedelta(hours=h), actor="npc:はる")
            for h in range(1, 10)
        ]
        p = compute_social(events, _NOW, merge_profile(None), lambda p: 0.9, self_name="はる")
        assert p == 1.0

    def test_label_variant_folds_into_longer_form(self):
        """短いラベルは、それを含む一意な長いラベルへ寄る。"""
        m = _canonical_label_map({"ひろこ", "田中ひろこ", "菊地寛", "user"})
        assert m == {"ひろこ": "田中ひろこ"}

    def test_ambiguous_label_is_left_alone(self):
        """寄せ先の候補が複数あるラベルは、取り違えを避けて寄せない。"""
        m = _canonical_label_map({"佐藤", "佐藤彰", "佐藤花子"})
        assert "佐藤" not in m

    def test_variants_share_one_relation_weight(self):
        """表記揺れした接触は同一人物として集約され、関係の重みが引ける。

        「ひろこ」名義の接触も「田中ひろこ」の重み（厚い関係）で安らぐこと。
        寄せが効かないと既定値（薄い関係）に落ちて社会圧が下がらない。
        """
        events = [
            _FakeEvent("scene.turn", _NOW - timedelta(hours=2), actor="npc:ひろこ"),
            _FakeEvent("scene.turn", _NOW - timedelta(hours=1), actor="npc:田中ひろこ"),
        ]
        weights = {"田中ひろこ": 0.9}
        sharp = merge_profile({"social": {"sharpness": 1.0}})
        p = compute_social(events, _NOW, sharp, lambda t: weights.get(t, 0.05))
        assert p < 0.6


class TestBoredomPressure:
    """退屈圧の計算を検証するテストクラス。

    退屈は「密度の低さ」と「新規性の乏しさ」の配合で測る。どちらもキャラ自身の
    平常からの相対で見る（固定基準だと、よく動く子は退屈圧0・動かない子は1に
    貼りついて実質2値になる）。

    とくに新規性は、旧実装の「多様性＝種類の異なり数」が**反復を検出できなかった**
    ことへの答え。毎日同じ顔ぶれ・同じ種類が繰り返されても異なり数は満点になり、
    実際には単調な生活が「多様性満点」と誤判定されていた。

    配合比は体調圧で変わる（体調が悪い日は刺激が乏しくても退屈しない）。圧力どうしを
    結合させる唯一の箇所なので、方向が逆転していないことを明示的に守る。
    """

    @staticmethod
    def _repeating_days(day_range, kinds=2):
        """毎日まったく同じ顔ぶれ・同じ種類が並ぶ封筒を作るヘルパ。"""
        events = []
        for day in day_range:
            for i in range(14):
                events.append(_FakeEvent(
                    ["chat.message", "scene.turn"][i % kinds],
                    _NOW - timedelta(days=day, hours=i % 12),
                    actor=["user", "npc:同僚"][i % kinds],
                    origin="real",
                ))
        return events

    def test_empty_timeline_is_bored(self):
        """イベントゼロの1週間は退屈圧が最大近く。"""
        profile = merge_profile(None)
        assert compute_boredom([], _NOW, profile) == 1.0

    def test_busy_diverse_week_is_not_bored(self):
        """密度も多様性も高い1週間は退屈圧が低い。"""
        profile = merge_profile(None)
        events = []
        for day in range(7):
            for i in range(14):
                events.append(_FakeEvent(
                    ["chat.message", "scene.turn", "memory.inscribed", "scene.closed"][i % 4],
                    _NOW - timedelta(days=day, hours=i),
                    actor=["user", "character", "npc:店主", "narrator"][i % 4],
                    origin=["real", "usual"][i % 2],
                ))
        assert compute_boredom(events, _NOW, profile) < 0.2

    def test_repetition_is_boring_even_when_busy(self):
        """忙しくても、同じ顔ぶれ・同じ種類の反復なら退屈圧が立つ。

        旧実装（多様性＝異なり数）ではこの状況が「多様性満点」と判定され、
        退屈圧が 0 に固定されていた。
        """
        profile = merge_profile(None)
        events = self._repeating_days(range(0, 30))
        p = compute_boredom(events, _NOW, profile, body=0.5)
        assert p > 0.4

    def test_new_faces_relieve_boredom(self):
        """同じ密度でも、直近に新顔が出れば退屈圧は下がる。"""
        profile = merge_profile(None)
        same = self._repeating_days(range(0, 30))
        with_new = self._repeating_days(range(8, 30)) + [
            _FakeEvent("scene.turn", _NOW - timedelta(days=d, hours=h), actor=f"npc:新顔{h}")
            for d in range(0, 7) for h in range(14)
        ]
        assert compute_boredom(with_new, _NOW, profile, body=0.5) < compute_boredom(
            same, _NOW, profile, body=0.5
        )

    def test_label_variants_are_not_new_faces(self):
        """表記揺れした同じ相手は「新顔」に数えない。

        寄せないと「ひろこ」→「田中ひろこ」の揺れが新規性を押し上げ、
        同じ人と会い続けているのに退屈しないことになる。
        """
        profile = merge_profile(None)
        older = [
            _FakeEvent("scene.turn", _NOW - timedelta(days=d, hours=h), actor="npc:田中ひろこ")
            for d in range(8, 30) for h in range(14)
        ]
        # 直近だけ短い呼び方に揺れている（同一人物）
        recent = [
            _FakeEvent("scene.turn", _NOW - timedelta(days=d, hours=h), actor="npc:ひろこ")
            for d in range(0, 7) for h in range(14)
        ]
        p = compute_boredom(older + recent, _NOW, profile, body=0.5)
        assert p > 0.4  # 新顔が現れたことにはならない

    def test_body_modulates_the_blend(self):
        """体調が悪い日は、同じ単調さでも退屈しにくい。"""
        profile = merge_profile(None)
        events = self._repeating_days(range(0, 30))
        unwell = compute_boredom(events, _NOW, profile, body=0.9)
        well = compute_boredom(events, _NOW, profile, body=0.1)
        assert unwell < well

    def test_sensitivity_scales(self):
        """感度が高い体質ほど同じタイムラインでも退屈圧が高い。"""
        events = [_chat_event(d) for d in range(3)]
        bored_prone = merge_profile({"boredom": {"sensitivity": 1.4}})
        calm = merge_profile({"boredom": {"sensitivity": 0.6}})
        assert (
            compute_boredom(events, _NOW, bored_prone)
            > compute_boredom(events, _NOW, calm)
        )


class TestBodyPressure:
    """体調圧（疲労＋リズム）の計算を検証するテストクラス。"""

    def test_rhythm_is_deterministic(self):
        """リズム成分は同じキャラ・同じ時刻なら常に同じ値（乱数は世界に置く）。"""
        a = rhythm_component("char-123", _NOW)
        b = rhythm_component("char-123", _NOW)
        assert a == b
        # 別キャラは（ほぼ確実に）別の波
        c = rhythm_component("char-456", _NOW)
        # 中心ゼロの波（±振幅/2）— 好調側にも振れる
        assert -0.125 <= a <= 0.125 and -0.125 <= c <= 0.125

    def test_fatigue_accumulates_with_activity(self):
        """直近の活動イベントが多いほど疲労が積み上がる。

        疲労は平常との比で測るので、平常が確立した状態で比べる
        （履歴のないキャラはコールドスタート既定値との比になり、
        どちらも下限に張り付いて差が出ない）。
        """
        profile = merge_profile(None)
        base = []
        for day in range(30):
            base.extend(_acts_on_day(day, 20))
        calm = compute_body(base, _NOW, profile, "c1")
        busy = compute_body(base + _acts_on_day(0, 60), _NOW, profile, "c1")
        assert busy > calm

    def test_night_batch_is_ignored(self):
        """夜間バッチ（night.*）は活動でも回復項でもなく、疲労に影響しない。

        回復は静かな日の指数減衰が担う設計になったため、夢（night.chronicle）を
        足しても疲労は変わらない（成否が不安定な夜間バッチに回復を依存させない）。
        """
        profile = merge_profile(None)
        activity = [_chat_event(i / 24, actor="character") for i in range(24)]
        without = compute_body(activity, _NOW, profile, "c1")
        with_dream = compute_body(
            activity + [_FakeEvent("night.chronicle", _NOW - timedelta(hours=8))],
            _NOW, profile, "c1",
        )
        assert with_dream == without

    def test_normal_activity_sits_at_midpoint(self):
        """平常運転の日は体調圧が中央（0.5前後）に来る。

        対数中心化の眼目。かつては `load / (HEADROOM × 平常rate × τ)` としており、
        定常状態では load ≈ 平常rate × τ なので**定義上 1/HEADROOM ≒ 0.33 に張り付き**、
        「平常＝すでに3割疲れている」状態になっていた。
        """
        profile = merge_profile(None)
        # 30日間ずっと同じ件数＝平常運転
        events = []
        for day in range(30):
            events.extend(_acts_on_day(day, 20))
        body = compute_body(events, _NOW, profile, "char-mid")
        rhythm = rhythm_component("char-mid", _NOW)
        assert abs((body - rhythm) - 0.5) < 0.1

    def test_quiet_days_reach_the_good_end(self):
        """平常よりずっと静かな日々では、体調圧が好調側まで落ちる。

        超過分だけを見る定式化だと平常以下が全て 0 に潰れて好調側の解像度が消える。
        対数なら平常を挟んで両側に開く。
        """
        profile = merge_profile(None)
        events = []
        for day in range(8, 30):
            events.extend(_acts_on_day(day, 40))  # 昔はよく動いていた
        for day in range(0, 3):
            events.extend(_acts_on_day(day, 2))   # 直近は静か
        assert compute_body(events, _NOW, profile, "char-quiet") < 0.3

    def test_sensitivity_only_affects_the_overworked_side(self):
        """体質係数は超過側にだけ効く（疲れやすさであって回復しにくさではない）。"""
        tough = merge_profile({"body": {"fatigue_sensitivity": 0.6}})
        frail = merge_profile({"body": {"fatigue_sensitivity": 1.4}})
        busy = []
        for day in range(30):
            busy.extend(_acts_on_day(day, 20))
        busy.extend(_acts_on_day(0, 60))  # 直近に無理をした
        assert compute_body(busy, _NOW, frail, "c") > compute_body(busy, _NOW, tough, "c")

        quiet = []
        for day in range(8, 30):
            quiet.extend(_acts_on_day(day, 40))
        for day in range(0, 3):
            quiet.extend(_acts_on_day(day, 2))
        assert compute_body(quiet, _NOW, frail, "c") == compute_body(quiet, _NOW, tough, "c")

    def test_baseline_rate_cold_start_uses_default(self):
        """平常が測れない間（データ無し・当日のみ）はコールドスタート既定値を返す。

        当日ぶんの活動は平常の分母に入れない（今日の忙しさで基準が甘くならない）。
        """
        assert _baseline_activity_rate([], _NOW) == _FATIGUE_DEFAULT_RATE
        today_only = _acts_on_day(0, 30)  # 今日だけ30件
        assert _baseline_activity_rate(today_only, _NOW) == _FATIGUE_DEFAULT_RATE

    def test_baseline_rate_from_history(self):
        """十分な履歴があれば「活動件数 ÷ 実データ日数」で平常件数/日を導く。"""
        events = []
        for d in range(1, 11):  # 昨日〜10日前、毎日20件
            events += _acts_on_day(d, 20)
        # 200件 ÷ 10日 = 20.0 件/日
        assert _baseline_activity_rate(events, _NOW) == 20.0

    def test_baseline_rate_short_history_falls_back(self):
        """データ日数が最小要件未満なら既定値（過渡のブレを避ける）。"""
        events = _acts_on_day(1, 50) + _acts_on_day(2, 50) + _acts_on_day(3, 50)
        assert _baseline_activity_rate(events, _NOW) == _FATIGUE_DEFAULT_RATE

    def test_baseline_rate_floored(self):
        """寡動キャラでも下限でクランプし、極端に小さい NORM にしない。"""
        events = []
        for d in range(1, 11):  # 昨日〜10日前、毎日1件（=1.0件/日）
            events += _acts_on_day(d, 1)
        assert _baseline_activity_rate(events, _NOW) == _FATIGUE_MIN_RATE


class TestOutwardActs:
    """疲労に数える「外に向けてやったこと」の判定（_is_outward_act）を検証するテストクラス。

    以前は night.* 以外の封筒を一律に数えていたため、1on1 の1往復が2件、うつつで GM の
    一回の語りが地の文・NPC の台詞ごとに数件、さらに意図や記憶の内側の作業まで疲れに
    入っていた（2026-12-19、キャラの体調圧が 0.97 に跳ねて発覚）。数えるのは本人が
    外に向けてやったことだけ — 自分の発言・リアクション・別れの挨拶、行動権の行使
    （action.performed）、場面での自分の発言。うつつでは本人の発言も GM が
    `npc:<本人名>` で書くので、本人の名前を渡したときだけそれを本人の発言とみなす。
    """

    def test_counts_only_own_chat(self):
        """chat の発言・リアクション・別れの挨拶は本人の分だけ数え、相手の分は数えない。"""
        for et in ("chat.message", "chat.reaction", "chat.farewell"):
            assert _is_outward_act(_FakeEvent(et, _NOW, actor="character"))
            assert not _is_outward_act(_FakeEvent(et, _NOW, actor="user"))

    def test_action_performed_counts(self):
        """行動権の行使（遊び・調べものなど）は相手を問わず数える。"""
        assert _is_outward_act(_FakeEvent("action.performed", _NOW, actor="character"))
        assert _is_outward_act(
            _FakeEvent("action.performed", _NOW, actor="character", counterpart="user"),
        )

    def test_scene_turn_counts_only_own_lines(self):
        """場面では本人の発言だけ数える。GM の地の文・NPC の台詞は本人の負荷ではない。"""
        assert _is_outward_act(_FakeEvent("scene.turn", _NOW, actor="character"))
        assert _is_outward_act(
            _FakeEvent("scene.turn", _NOW, actor="npc:はる"), self_name="はる",
        )
        assert not _is_outward_act(
            _FakeEvent("scene.turn", _NOW, actor="npc:八百屋の店主"), self_name="はる",
        )
        assert not _is_outward_act(_FakeEvent("scene.turn", _NOW, actor="narrator"), "はる")
        # 本人の名前が分からなければ npc:<名前> は本人と判定できない
        assert not _is_outward_act(_FakeEvent("scene.turn", _NOW, actor="npc:はる"))

    def test_inner_work_is_not_counted(self):
        """意図・記憶の内側の作業、場面の幕引き、夜間バッチは数えない。"""
        for et in (
            "intent.created", "intent.settled", "memory.inscribed", "memory.recalled",
            "scene.closed", "night.chronicle",
        ):
            assert not _is_outward_act(_FakeEvent(et, _NOW, actor="character"))

    def test_partner_lines_do_not_add_fatigue(self):
        """相手の発言や NPC の台詞をいくら足しても、本人の疲労は変わらない（1往復は1件）。"""
        profile = merge_profile(None)
        own = []
        for day in range(30):
            own.extend(_acts_on_day(day, 10))
        noisy = own + _events_on_day(0, 60) + [
            _FakeEvent("scene.turn", _NOW - timedelta(minutes=m), actor="narrator")
            for m in range(60)
        ]
        assert compute_body(noisy, _NOW, profile, "c1", self_name="はる") == compute_body(
            own, _NOW, profile, "c1", self_name="はる",
        )

    def test_own_scene_lines_add_fatigue(self):
        """うつつで本人が場面に出て話した分は疲れに入る。"""
        profile = merge_profile(None)
        base = []
        for day in range(30):
            base.extend(_acts_on_day(day, 10))
        scene = [
            _FakeEvent("scene.turn", _NOW - timedelta(minutes=m), actor="npc:はる")
            for m in range(30)
        ]
        calm = compute_body(base, _NOW, profile, "c1", self_name="はる")
        busy = compute_body(base + scene, _NOW, profile, "c1", self_name="はる")
        assert busy > calm


class TestFatigueOnsetRate:
    """疲れはじめる下限（_FATIGUE_ONSET_RATE）を検証するテストクラス。

    疲労は本人の平常との比で測るので、平常が小さい静かな子は少し話しただけで比が大きく
    振れていた（キャラの平常約12件/日で、38件話した翌日に体調圧 0.96）。超過側だけ平常件数を
    max(平常, 下限) に置き換え、1日に下限ほどまでなら疲れが増えないようにする。
    好調側（平常より静かな日）は本人の平常のまま測るので、下限の影響を受けない。
    """

    @staticmethod
    def _quiet_history():
        events = []
        for day in range(1, 30):
            events.extend(_acts_on_day(day, 5))  # 平常 5件/日の静かな子
        return events

    def test_below_onset_does_not_tire(self):
        """平常より多くても、下限に届かない日なら疲労はちょうど平常（0.5）に留まる。"""
        profile = merge_profile({"body": {"fatigue_sensitivity": 1.4}})
        events = self._quiet_history() + _acts_on_day(0, 12)
        body = compute_body(events, _NOW, profile, "c-onset")
        assert body - rhythm_component("c-onset", _NOW) == pytest.approx(0.5)

    def test_above_onset_tires(self):
        """下限を大きく超えて話した日は、ちゃんと疲れる。"""
        profile = merge_profile(None)
        events = self._quiet_history() + _acts_on_day(0, 80)
        body = compute_body(events, _NOW, profile, "c-onset")
        assert body - rhythm_component("c-onset", _NOW) > 0.6

    def test_quiet_side_uses_own_baseline(self):
        """平常より静かな日は本人の平常で測る（下限で好調側が潰れない）。"""
        profile = merge_profile(None)
        events = []
        for day in range(3, 30):
            events.extend(_acts_on_day(day, 5))
        body = compute_body(events, _NOW, profile, "c-onset")
        assert body - rhythm_component("c-onset", _NOW) < 0.4

    def test_busy_character_unaffected(self):
        """平常が下限を上回るよく喋る子には、下限は効かない（本人の平常で測る）。"""
        assert _FATIGUE_ONSET_RATE < 20
        profile = merge_profile(None)
        events = []
        for day in range(1, 30):
            events.extend(_acts_on_day(day, 20))
        events.extend(_acts_on_day(0, 20))
        body = compute_body(events, _NOW, profile, "c-busy")
        assert abs(body - rhythm_component("c-busy", _NOW) - 0.5) < 0.1


class TestPlainLines:
    """淡白な一行（プロンプト注入用の物理報告）を検証するテストクラス。

    語彙は口癖化を避けるためプールから乱数選択されるので、個々の文言では
    なく「どのプール（高圧/中圧/好調/ニュートラル）から選ばれたか」を検証する。
    """

    def test_neutral_pressures_say_nothing(self):
        """全部ニュートラル（中間域）なら何も言わない（沈黙も情報）。"""
        assert pressure_plain_lines({"social": 0.5, "boredom": 0.3, "body": 0.5}) == []

    def test_high_pressures_reported_plainly(self):
        """閾値超えの圧だけが淡白に言語化される。"""
        lines = pressure_plain_lines({"social": 0.7, "boredom": 0.3, "body": 0.9})
        assert any(line in _BODY_HIGH_LINES for line in lines)
        assert any(line in _SOCIAL_MID_LINES for line in lines)
        assert not any(line in _BOREDOM_HIGH_LINES or line in _BOREDOM_MID_LINES for line in lines)

    def test_social_uses_fixed_thresholds(self):
        """社会圧は分位点を使わず固定閾値（0.8 / 0.6 / 0.4）で言う。

        値がすでに平常比で、「何日空いたら何を言うか」を日数で意味づけているため。
        分位点の閾値を渡しても社会圧には効かない。
        """
        quantile = {"social": (0.3, 0.2, 0.1)}
        assert pressure_plain_lines({"social": 0.5, "boredom": 0.3, "body": 0.5}, quantile) == []
        assert pressure_plain_lines(
            {"social": 0.35, "boredom": 0.3, "body": 0.5}, quantile,
        )[0] in _SOCIAL_GOOD_LINES
        assert pressure_plain_lines(
            {"social": 0.65, "boredom": 0.3, "body": 0.5}, quantile,
        )[0] in _SOCIAL_MID_LINES

    def test_good_pressures_reported_plainly(self):
        """きわめて低圧（好調）のときも一行報告される。"""
        lines = pressure_plain_lines({"social": 0.1, "boredom": 0.2, "body": 0.05})
        assert any(line in _BODY_GOOD_LINES for line in lines)
        assert any(line in _SOCIAL_GOOD_LINES for line in lines)
        assert any(line in _BOREDOM_GOOD_LINES for line in lines)


class TestSpeechThresholds:
    """発話閾値の分位点化を検証するテストクラス。

    絶対値の閾値は「その定式化のときたまたま噛み合っていた数字」でしかなく、
    物理量を触るたびに言いすぎ／言わなすぎへ倒れる。そこで閾値をキャラ自身の
    メーター履歴の分布から取る。ここで守るのは3点:

    1. 十分な履歴と分散があれば分位点が引けること（p90/p75/p20）。
    2. **平坦ガード** — 分布が平坦な圧は絶対値閾値へ戻ること。分位点は分布が
       どれだけ平坦でも必ず上位10%を作るため、これが無いと毎日どれかの圧が喋る。
       黙らせるのではなく絶対値へ戻すのは、張り付き先が中庸とは限らないから
       （毎日会えていて社会圧ゼロ、はその事実を言えたほうがよい）。
    3. **ウォームアップ** — 履歴が足りない間は絶対値へフォールバックし、
       導入直後に無言にならないこと。
    """

    @staticmethod
    def _neutral(**overrides):
        """全圧を沈黙域(0.5)に置き、指定した圧だけ差し替えるヘルパ。

        1つの圧だけを dict に入れると、残りの圧が 0.0 として「好調」と判定され、
        検証したい圧以外の一行が混ざる。
        """
        p = {"body": 0.5, "social": 0.5, "boredom": 0.5}
        p.update(overrides)
        return p

    # 分位点は _FORMULA_EPOCH より前のメーターを読まない（別の物差しの値のため）。
    # テストの基準時刻はエポックより十分あとに置き、仕込んだ履歴が窓に収まるようにする。
    _NOW_AFTER_EPOCH = _FORMULA_EPOCH + timedelta(days=70)

    def _seed_meters(self, sqlite_store, char_id, meter_id, values):
        """メーター履歴を日次1点ずつ過去へ遡って仕込むヘルパ。"""
        for i, v in enumerate(values):
            sqlite_store.record_meter(
                meter_id, v, character_id=char_id,
                occurred_at=self._NOW_AFTER_EPOCH - timedelta(days=i),
            )

    def test_quantiles_from_history(self, sqlite_store):
        """十分な履歴と分散があれば p90/p75/p20 が閾値になる。"""
        char_id, _ = _make_character(sqlite_store)
        self._seed_meters(
            sqlite_store, char_id, "pressure_body", [i / 40.0 for i in range(41)]
        )
        th = compute_speech_thresholds(sqlite_store, char_id, now=self._NOW_AFTER_EPOCH)
        high, mid, good = th["body"]
        assert good < mid < high
        assert 0.85 <= high <= 0.95
        assert 0.15 <= good <= 0.25

    def test_flat_middle_distribution_stays_quiet(self, sqlite_store):
        """中庸に張り付いた圧は、絶対値へ戻った結果として沈黙する。"""
        char_id, _ = _make_character(sqlite_store)
        self._seed_meters(
            sqlite_store, char_id, "pressure_boredom", [0.45 + (i % 3) * 0.005 for i in range(30)]
        )
        th = compute_speech_thresholds(sqlite_store, char_id, now=self._NOW_AFTER_EPOCH)
        assert "boredom" not in th  # 分位点を使わない＝絶対値へ
        assert pressure_plain_lines(self._neutral(boredom=0.46), th) == []

    def test_flat_extreme_distribution_still_speaks(self, sqlite_store):
        """端に張り付いた圧は、平坦でもその事実を言う。

        ずっと体調が良くて体調圧がゼロ付近、のような状態を黙らせると情報が落ちる。
        平坦ガードが「黙る」ではなく「絶対値へ戻す」である理由。
        """
        char_id, _ = _make_character(sqlite_store)
        self._seed_meters(
            sqlite_store, char_id, "pressure_body", [0.0 + (i % 3) * 0.005 for i in range(30)]
        )
        th = compute_speech_thresholds(sqlite_store, char_id, now=self._NOW_AFTER_EPOCH)
        assert "body" not in th
        lines = pressure_plain_lines(self._neutral(body=0.0), th)
        assert len(lines) == 1 and lines[0] in _BODY_GOOD_LINES

    def test_warmup_falls_back_to_absolute(self, sqlite_store):
        """履歴が足りない間は絶対値閾値へフォールバックする。"""
        char_id, _ = _make_character(sqlite_store)
        self._seed_meters(sqlite_store, char_id, "pressure_body", [0.1, 0.9, 0.5])
        th = compute_speech_thresholds(sqlite_store, char_id, now=self._NOW_AFTER_EPOCH)
        assert "body" not in th  # キーを置かない＝絶対値へ
        lines = pressure_plain_lines(self._neutral(body=0.85), th)
        assert len(lines) == 1 and lines[0] in _BODY_HIGH_LINES

    def test_thresholds_shift_what_gets_said(self, sqlite_store):
        """同じ圧の値でも、その子の分布次第で言うことが変わる。

        分位点化の眼目そのもの: 平均的に体調圧の高い子にとっての 0.5 は
        「普通の日」であり、低い子にとっては「重い日」になる。
        """
        heavy = {"body": (0.9, 0.75, 0.4)}   # 高めに分布している子
        light = {"body": (0.4, 0.3, 0.1)}    # 低めに分布している子
        assert pressure_plain_lines(self._neutral(body=0.5), heavy) == []
        assert pressure_plain_lines(self._neutral(body=0.5), light)[0] in _BODY_HIGH_LINES


class TestComputePressuresIntegration:
    """実 SQLiteStore（封筒 dual-write）に対する統合計算を検証するテストクラス。"""

    def test_compute_from_real_store(self, sqlite_store):
        """封筒ゼロのキャラは社会圧・退屈圧が最大、計算は保存を伴わない。"""
        char_id, _ = _make_character(sqlite_store)
        now = datetime.now()
        p = compute_pressures(sqlite_store, char_id, now=now)
        assert p["social"] == 1.0
        assert p["boredom"] == 1.0
        assert 0.0 <= p["body"] <= 1.0
        # 純関数: 同じ基準時刻なら2回目も完全に同じ（保存された状態がない）
        assert compute_pressures(sqlite_store, char_id, now=now) == p

    def test_relation_weight_from_wm_thread(self, sqlite_store):
        """WM relation スレッドの importance が相手別重みとして効く。"""
        char_id, char_name = _make_character(sqlite_store)
        sqlite_store.update_character(char_id, user_label="もわ")
        # 厚い関係スレッドを立てる
        sqlite_store.add_working_memory_thread(
            thread_id=str(uuid.uuid4()), character_id=char_id,
            type="relation", summary="もわとの関係", importance=0.9,
            relation_target="もわ",
        )
        sid = str(uuid.uuid4())
        sqlite_store.create_chat_session(session_id=sid, model_id=f"{char_name}@d")
        sqlite_store.create_chat_message(
            message_id=str(uuid.uuid4()), session_id=sid, role="user", content="やあ",
        )
        thick_only = compute_pressures(sqlite_store, char_id)["social"]
        assert thick_only < 1.0
        # もっと厚い関係が別にあると、ユーザは最厚でなくなり同じ接触の安らぎが減る
        sqlite_store.add_working_memory_thread(
            thread_id=str(uuid.uuid4()), character_id=char_id,
            type="relation", summary="別の人との関係", importance=1.0,
            relation_target="別の人",
        )
        assert compute_pressures(sqlite_store, char_id)["social"] > thick_only

    def test_record_pressure_meters(self, sqlite_store):
        """日次スナップショットが3変数×キャラ数ぶん記録される。"""
        _make_character(sqlite_store)
        count = record_pressure_meters(sqlite_store)
        assert count == 3
        rows = sqlite_store.list_meter_snapshots(meter_id="pressure_social")
        assert len(rows) == 1


class TestInterviewRubric:
    """体質インタビューのパース・ルーブリック写像を検証するテストクラス。

    LLM は呼ばず、返答テキストの揺れに対するパーサの堅牢性と、
    選択肢→係数の決定論写像だけを確認する。
    """

    def test_parse_standard_format(self):
        """「1: a」形式の標準回答をパースできる。"""
        text = "1: a\n2: c\n3: b\n4: a\n\n一人は苦手かな。"
        assert parse_interview_answers(text) == {1: "a", 2: "c", 3: "b", 4: "a"}

    def test_parse_variants(self):
        """「1. a」「2）b」全角などの揺れも許容する。"""
        text = "うーん…… 1. a で、2）ｂ かなあ。3:c。4 a だね"
        parsed = parse_interview_answers(text)
        assert parsed == {1: "a", 2: "b", 3: "c", 4: "a"}

    def test_parse_garbage_returns_partial(self):
        """選択肢が読み取れない返答は空 dict（欠損に寛容）。"""
        assert parse_interview_answers("難しい質問だね。どれも違う気がする。") == {}

    def test_rubric_mapping(self):
        """選択肢が係数へ決定論写像される。"""
        profile = answers_to_profile({1: "a", 2: "c", 3: "c", 4: "c"})
        assert profile["social"]["tau_days"] == 1.0       # すぐ人恋しい
        assert profile["social"]["sharpness"] == 0.9      # 特定の人派
        assert profile["boredom"]["sensitivity"] == 0.6   # 穏やか好き
        assert profile["body"]["fatigue_sensitivity"] == 1.4  # 引きずる

    def test_missing_answers_keep_defaults(self):
        """答えの無い設問は標準値のまま。"""
        profile = answers_to_profile({1: "b"})
        assert profile["social"]["tau_days"] == 2.5
        assert profile["social"]["sharpness"] == DEFAULT_PROFILE["social"]["sharpness"]


class TestMotiveBlock:
    """動機ブロック（話題権）のターン注釈への注入を検証するテストクラス。

    動機ブロック（圧力の一行＋active な意図）は毎ターン変動しうる情報のため、
    プロンプトキャッシュ対応（docs/spec/prompt_cache.md A案）でシステムプロンプト
    からターン注釈（build_turn_annotation）へ移設された。文言・見出しは移設前と
    同一であること（キャラクターに見える中身は変えない）も含めて検証する。
    """

    def test_block_appears_with_lines(self):
        """圧力の一行があれば動機ブロックと話題権の明文化が注釈に載る。"""
        annotation = build_turn_annotation(
            motive_lines=["ここ数日、体は重め。"],
        )
        assert "いまのあなた（体と意図）" in annotation
        assert "ここ数日、体は重め。" in annotation
        assert "話題に乗る義務はありません" in annotation

    def test_block_with_intents(self):
        """active な意図も動機ブロックに載る（Phase 4 接続点）。"""
        annotation = build_turn_annotation(
            motive_lines=[],
            active_intents=[{"description": "あの本の続きを読みたい", "target": "self"}],
        )
        assert "あの本の続きを読みたい" in annotation

    def test_block_shows_short_intent_id(self):
        """意図行に短縮8桁の ID が出る（1on1 の決着タグが参照するため）。

        ID が見えていないと、本人は会話の中で [INTENT_SETTLED:...] を書きようがない。
        ワーキングメモリのスレッド一覧と同じ短縮表記で、解決は前方一致。
        """
        annotation = build_turn_annotation(
            motive_lines=[],
            active_intents=[{
                "id": "1b86c1e9-2222-3333-4444-555555555555",
                "description": "もわの反応を見たい", "target": "user",
            }],
        )
        assert "[1b86c1e9]" in annotation
        assert "1b86c1e9-2222" not in annotation  # 完全 ID はトークンの無駄

    def test_block_absent_when_empty(self):
        """素材ゼロならブロック自体が出ない（毎ターンのノイズにしない）。"""
        annotation = build_turn_annotation(
            motive_lines=[],
        )
        assert "いまのあなた（体と意図）" not in annotation

    def test_block_not_in_system_prompt(self):
        """動機ブロックがシステムプロンプト側に紛れ込まないこと（移設の回帰防止）。

        build_system_prompt が motive_lines を受け取らないこと（TypeError）で、
        変動情報の混入によるキャッシュプレフィックス破壊を構造的に防ぐ。
        """
        import pytest
        with pytest.raises(TypeError):
            build_system_prompt(
                character_system_prompt="あなたは「はる」です。",
                motive_lines=["ここ数日、体は重め。"],
            )
