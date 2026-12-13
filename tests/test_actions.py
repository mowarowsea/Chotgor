"""会話外行動権（actions）のテスト — めぐり（巡り / Aliveness）Phase 6。

検証対象（docs/spec/aliveness.md §5.3）:
    1. jittered_slot_time: 評価タイミングのジッターが決定論（乱数は世界に置く）
    2. evaluate_action_urge: 閾値評価が純関数・無料（LLM 不使用）で候補を返す
    3. run_action_cycle: 本人の選択で実行/見送りが分かれ、
       - push が新規セッション＋キャラ発メッセージ＋chat.message 封筒になる
       - action.performed 封筒（intent_id 参照）が載る
       - 帰還宣言 [INTENT_FULFILLED] で意図が fulfilled になる
       - 見送り（タグなし）では何も実行されない
       - 見送りの返答でも一区切り／満ちたを宣言できる（実行した意図は帰還側）
       - コストガード（問い合わせ/実行の日次上限）が効く
    LLM（ask_character_with_tools）はモックする。
"""

import asyncio
import uuid
from datetime import datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

from backend.services.actions.runner import (
    _parse_action_choice,
    evaluate_action_urge,
    jittered_slot_time,
    push_session_title,
    run_action_cycle,
)


def _make_character(sqlite_store, name="はるテスト", action_menu=None):
    """テスト用キャラクター＋プリセットを作成して返すヘルパ。"""
    preset_id = str(uuid.uuid4())
    sqlite_store.create_model_preset(preset_id, "TestPreset", "anthropic", "claude-x")
    char_id = str(uuid.uuid4())
    sqlite_store.create_character(character_id=char_id, name=name, ghost_model=preset_id)
    if action_menu:
        sqlite_store.update_character(char_id, action_menu=action_menu)
    return char_id, name


def _make_hot_intent(sqlite_store, char_id, description="もわに話したい", target="user"):
    """意図圧が閾値を超える（古い×高圧源）active 意図を作るヘルパ。

    社会圧は封筒ゼロで 1.0（最大）なので、source_kind="social" の意図を
    10日前に巻き戻せば意図圧 ≈ 1.0 になる。
    """
    intent = sqlite_store.create_intent(
        char_id, description, target=target, source_kind="social",
    )
    from backend.repositories.sqlite.models import Intent
    with sqlite_store.get_session() as s:
        row = s.get(Intent, intent.id)
        row.created_at = datetime.now() - timedelta(days=10)
        s.commit()
    return intent


class TestJitter:
    """評価タイミングのジッター（世界の乱数）を検証するテストクラス。"""

    def test_deterministic_per_slot(self):
        """同じキャラ・同じスロットなら常に同じ時刻（決定論）。"""
        slot = datetime(2026, 7, 7, 12, 0)
        a = jittered_slot_time("char-1", slot)
        b = jittered_slot_time("char-1", slot)
        assert a == b
        assert slot <= a <= slot + timedelta(minutes=60)

    def test_differs_between_characters(self):
        """キャラが違えば（ほぼ確実に）別の時刻になる。"""
        slot = datetime(2026, 7, 7, 12, 0)
        values = {jittered_slot_time(f"char-{i}", slot) for i in range(10)}
        assert len(values) > 1


class TestEvaluateUrge:
    """閾値評価（純関数・無料）を検証するテストクラス。"""

    def test_no_intents_no_urge(self, sqlite_store):
        """active 意図が無ければ空リスト（LLM は呼ばれない）。"""
        char_id, _ = _make_character(sqlite_store)
        assert evaluate_action_urge(sqlite_store, char_id) == []

    def test_hot_intent_is_candidate(self, sqlite_store):
        """高圧の意図が候補として返る。"""
        char_id, _ = _make_character(sqlite_store)
        intent = _make_hot_intent(sqlite_store, char_id)
        candidates = evaluate_action_urge(sqlite_store, char_id)
        assert [i.id for i in candidates] == [intent.id]

    def test_fresh_intent_below_threshold(self, sqlite_store):
        """生まれたばかりの低圧意図は候補にならない。"""
        char_id, _ = _make_character(sqlite_store)
        sqlite_store.create_intent(char_id, "ふと思っただけ", source_kind="none")
        assert evaluate_action_urge(sqlite_store, char_id) == []

    def test_recently_acted_intent_is_on_cooldown(self, sqlite_store):
        """直近に実行済みの意図はクールダウン中で候補から外れる。

        意図圧は経過日数の単調増加なので、圧降順は実質「古い順」になる。完了条件を
        持たない「反応を見たい」型の意図は fulfilled 宣言が出にくく、最古のまま
        居座って毎日 push され続けていた（はるの実測で同一意図が3日で3回）。
        settled（§4.3）を打ち忘れたときの保険として、物理側でも連続実行を止める。
        """
        char_id, _ = _make_character(sqlite_store)
        intent = _make_hot_intent(sqlite_store, char_id)
        sqlite_store.record_timeline_event(
            character_id=char_id,
            event_type="action.performed",
            actor="character",
            intent_id=intent.id,
        )
        assert evaluate_action_urge(sqlite_store, char_id) == []

    def test_settled_intent_drops_below_threshold(self, sqlite_store):
        """一区切りを打たれた意図は圧が下限へ戻り、候補から外れる。"""
        char_id, _ = _make_character(sqlite_store)
        intent = _make_hot_intent(sqlite_store, char_id)
        assert [i.id for i in evaluate_action_urge(sqlite_store, char_id)] == [intent.id]
        sqlite_store.settle_intent(intent.id)
        assert evaluate_action_urge(sqlite_store, char_id) == []

    def test_candidates_are_capped(self, sqlite_store):
        """候補は上限件数まで（多すぎる選択肢は選択を薄める）。

        上限が2件だった頃は、閾値超えが10件あっても3位以下が行動権に一度も出ないまま
        14日の裁定へ流れていた。上限は残しつつ広げる。
        """
        char_id, _ = _make_character(sqlite_store)
        for i in range(8):
            _make_hot_intent(sqlite_store, char_id, description=f"意図{i}")
        assert len(evaluate_action_urge(sqlite_store, char_id)) == 4


class TestPushSessionTitle:
    """push セッションタイトルの自動生成（push_session_title）を検証するテストクラス。

    「{char_name}より」固定だった旧仕様では reach_out / 行動権 push の連絡が
    並んだとき区別できなかった（2026-07-18 改修）。本文冒頭を鍵括弧で添える
    新形式について、次を検証する:
        1. 冒頭が上限（15字）以内なら全文＋鍵括弧・省略記号なし
        2. 上限超過なら 15字で切って「…」を付ける
        3. 改行・連続空白は 1 スペースへ畳まれ、タイトルが 1 行に収まる
    """

    def test_short_body_no_ellipsis(self):
        """短い本文はそのまま鍵括弧に入り、省略記号は付かない。"""
        assert push_session_title("はる", "おはよ") == "はるより「おはよ」"

    def test_long_body_truncated_with_ellipsis(self):
        """15字を超える本文は冒頭15字＋「…」に切り詰められる。"""
        body = "ねえ、昨日話してた映画のことなんだけど、続き観たくなってさ"
        assert push_session_title("はる", body) == f"はるより「{body[:15]}…」"

    def test_whitespace_collapsed_to_single_line(self):
        """改行・連続空白は畳まれ、タイトルに改行が混入しない。"""
        title = push_session_title("はる", "おはよ。\n\nあのさ、  今いい？")
        assert title == "はるより「おはよ。 あのさ、 今いい？」"
        assert "\n" not in title


class TestParseChoice:
    """本人の選択タグのパースを検証するテストクラス。"""

    def test_parse_full_tag(self):
        """[ACTION: id | menu | 中身] をパースできる。"""
        iid = str(uuid.uuid4())
        choice = _parse_action_choice(
            f"うん、やる。\n[ACTION: {iid} | push | ねえ、いま何してる？]"
        )
        assert choice == {"intent_ref": iid, "menu": "push", "body": "ねえ、いま何してる？"}

    def test_parse_without_body(self):
        """中身なし（scene 等）もパースできる。"""
        iid = str(uuid.uuid4())
        choice = _parse_action_choice(f"[ACTION: {iid} | scene]")
        assert choice == {"intent_ref": iid, "menu": "scene", "body": ""}

    def test_no_tag_is_decline(self):
        """タグなし = 見送り（本人の選択として尊重）。"""
        assert _parse_action_choice("今はいいかな。そのまま心に置いておく。") is None


class TestRunActionCycle:
    """run_action_cycle の全経路を検証するテストクラス（LLM モック）。"""

    def _run(self, sqlite_store, char_id, responses, memory_manager=None, **kwargs):
        """ask_character_with_tools を応答列でモックしてサイクルを回すヘルパ。

        Args:
            responses: [選択応答, 帰還応答] の順で消費される文字列リスト。
        """
        mm = memory_manager or MagicMock()
        with patch(
            "backend.services.actions.runner.ask_character_with_tools",
            new=AsyncMock(side_effect=responses),
        ):
            return asyncio.run(run_action_cycle(
                char_id, sqlite_store, {},
                memory_manager=mm, **kwargs,
            ))

    def test_skips_when_menu_off(self, sqlite_store):
        """行動メニュー全 OFF（NULL）は評価対象外。"""
        char_id, _ = _make_character(sqlite_store)
        _make_hot_intent(sqlite_store, char_id)
        result = self._run(sqlite_store, char_id, [])
        assert result["status"] == "skipped"

    def test_skips_without_hot_intent(self, sqlite_store):
        """閾値超えの意図が無ければ LLM を呼ばずスキップ（閾値評価はゼロ円）。"""
        char_id, _ = _make_character(sqlite_store, action_menu={"push": True})
        result = self._run(sqlite_store, char_id, [])
        assert result["status"] == "skipped"

    def test_return_settles_without_terminating(self, sqlite_store):
        """帰還で [INTENT_SETTLED] を宣言すると、終端せず意図圧だけが落ちる。

        帰還の問いは「満ちた？　まだ？」の二値だったため、「だいぶ落ちたが完全ではない」が
        0%（何も起きない）へ丸められ、迷えば必ず保持側へ倒れていた。settled はその中間で、
        status は active のまま起点だけが今へ移る。
        """
        char_id, _ = _make_character(sqlite_store, action_menu={"push": True})
        intent = _make_hot_intent(sqlite_store, char_id)
        result = self._run(sqlite_store, char_id, [
            f"送ってみる。\n[ACTION: {intent.id} | push | 聞いてほしいことがある]",
            f"満ちてはいない。でも一区切り。\n[INTENT_SETTLED: {intent.id}]",
        ])
        assert result["status"] == "executed"
        assert result["fulfilled"] is False
        assert result["settled"] is True
        assert sqlite_store.get_intent(intent.id).status == "active"
        assert intent.id in sqlite_store.latest_settled_map(char_id)

    def test_decline_executes_nothing(self, sqlite_store):
        """本人がタグを書かなければ見送り — 何も実行されない。"""
        char_id, _ = _make_character(sqlite_store, action_menu={"push": True})
        _make_hot_intent(sqlite_store, char_id)
        result = self._run(sqlite_store, char_id, ["今日はやめておく。"])
        assert result["status"] == "declined"
        assert sqlite_store.list_timeline_events(
            char_id, event_type_prefixes=["action."]
        ) == []

    def test_decline_can_settle_and_fulfill(self, sqlite_store):
        """見送りの返答に書いた [INTENT_SETTLED] / [INTENT_FULFILLED] が候補へ適用される。

        問い合わせが「やる／やらない」の二値だったころは、見送った意図が閾値を超えたまま
        残り、2時間ごとに同じ問いが来て日次上限まで見送りが続いていた（2026-12-13）。
        settled は status を active のまま起点だけ今へ移し、次の評価では候補から外れる。
        候補外の id（取り違え）は無視する。
        """
        char_id, _ = _make_character(sqlite_store, action_menu={"push": True})
        waiting = _make_hot_intent(sqlite_store, char_id, description="言う気になるまで待ちたい")
        done = _make_hot_intent(sqlite_store, char_id, description="あの話をしたい")
        outsider = sqlite_store.create_intent(char_id, "候補外", target="self", source_kind="none")
        result = self._run(sqlite_store, char_id, [
            "今はどれもしない。\n"
            f"[INTENT_SETTLED: {waiting.id}]\n"
            f"[INTENT_FULFILLED: {done.id}]\n"
            f"[INTENT_SETTLED: {outsider.id}]",
        ])
        assert result["status"] == "declined"
        assert result["settled"] == [waiting.id]
        assert result["fulfilled"] == [done.id]
        assert sqlite_store.get_intent(waiting.id).status == "active"
        assert sqlite_store.get_intent(done.id).status == "fulfilled"
        settled_map = sqlite_store.latest_settled_map(char_id)
        assert waiting.id in settled_map and outsider.id not in settled_map
        # 一区切りした意図は次の閾値評価に乗らない
        assert evaluate_action_urge(sqlite_store, char_id) == []

    def test_chosen_intent_is_left_to_return(self, sqlite_store):
        """実行を選んだ意図は、問い合わせ側の settled では触らず帰還で決着させる。

        同じ返答に「やる」と「一区切り」が並んでも、実行前に起点を動かさない。
        ほかの候補への settled は適用される。
        """
        char_id, _ = _make_character(sqlite_store, action_menu={"push": True})
        chosen = _make_hot_intent(sqlite_store, char_id, description="声が聞きたい")
        other = _make_hot_intent(sqlite_store, char_id, description="いつか仕掛けたい")
        result = self._run(sqlite_store, char_id, [
            f"[ACTION: {chosen.id} | push | やあ]\n"
            f"[INTENT_SETTLED: {chosen.id}]\n[INTENT_SETTLED: {other.id}]",
            "まだ足りない。",
        ])
        assert result["status"] == "executed"
        assert result["settled"] is False
        settled_map = sqlite_store.latest_settled_map(char_id)
        assert chosen.id not in settled_map and other.id in settled_map

    def test_push_executes_and_fulfills(self, sqlite_store):
        """push 実行: 新規セッション＋キャラ発メッセージ＋封筒＋帰還で fulfilled。"""
        char_id, char_name = _make_character(
            sqlite_store, action_menu={"push": True},
        )
        intent = _make_hot_intent(sqlite_store, char_id)
        result = self._run(sqlite_store, char_id, [
            f"送ってみる。\n[ACTION: {intent.id} | push | ねえ、ふと声が聞きたくなった]",
            f"うん、満ちた。\n[INTENT_FULFILLED: {intent.id}]",
        ])
        assert result["status"] == "executed"
        assert result["fulfilled"] is True
        # 新規セッションにキャラ発メッセージが置かれている
        # （タイトルは「{char_name}より「本文冒頭…」」形式で本文から区別できる）
        sessions = sqlite_store.list_chat_sessions()
        push_session = next(s for s in sessions if s.title.startswith(f"{char_name}より"))
        msgs = sqlite_store.list_chat_messages(push_session.id)
        assert msgs[0].role == "character"
        assert "声が聞きたくなった" in msgs[0].content
        # chat.message（actor=character）封筒 → 社会圧の減衰源になる
        chat_events = sqlite_store.list_timeline_events(
            char_id, event_type_prefixes=["chat.message"],
        )
        assert chat_events and chat_events[-1].actor == "character"
        # action.performed 封筒（intent_id 参照）
        actions = sqlite_store.list_timeline_events(
            char_id, event_type_prefixes=["action.performed"],
        )
        assert actions[0].intent_id == intent.id
        assert actions[0].payload["menu"] == "push"
        # 意図は fulfilled ＋ intent.fulfilled 封筒
        assert sqlite_store.get_intent(intent.id).status == "fulfilled"

    def test_no_fulfilled_tag_keeps_intent_active(self, sqlite_store):
        """帰還でタグを書かなければ意図は active のまま（まだ続く）。"""
        char_id, _ = _make_character(sqlite_store, action_menu={"push": True})
        intent = _make_hot_intent(sqlite_store, char_id)
        result = self._run(sqlite_store, char_id, [
            f"[ACTION: {intent.id} | push | やあ]",
            "送ったけど、まだ足りない気がする。",
        ])
        assert result["status"] == "executed" and result["fulfilled"] is False
        assert sqlite_store.get_intent(intent.id).status == "active"

    def test_research_is_a_work_turn_that_also_returns(self, sqlite_store):
        """research 実行: 本人の作業ターンの返答が payload に残り、その返答で帰還も済む。

        以前はシステムが Tavily を1回だけ検索して結果を見せていた（調べる主体がシステム）。
        いまは本人にツール付きのターンを渡し、web_search / web_read で納得するまで調べさせる。
        作業ターンの返答が帰還を兼ねるので、LLM 呼び出しは問い合わせ＋作業の2回で終わる。
        """
        char_id, _ = _make_character(sqlite_store, action_menu={"research": True})
        intent = _make_hot_intent(sqlite_store, char_id, description="流星群のことを知りたい", target="self")
        mock = AsyncMock(side_effect=[
            f"[ACTION: {intent.id} | research | ペルセウス座流星群]",
            f"8月に極大らしい。見に行く場所はまだ決めてない。\n[INTENT_SETTLED: {intent.id}]",
        ])
        with patch("backend.services.actions.runner.ask_character_with_tools", new=mock):
            result = asyncio.run(run_action_cycle(
                char_id, sqlite_store, {}, memory_manager=MagicMock(),
            ))
        assert result["status"] == "executed"
        assert result["settled"] is True
        assert mock.await_count == 2
        work_prompt = mock.await_args_list[1].kwargs["messages"][-1]["content"]
        assert "web_read" in work_prompt and "ペルセウス座流星群" in work_prompt
        action_ev = sqlite_store.list_timeline_events(
            char_id, event_type_prefixes=["action.performed"],
        )[0]
        assert "8月に極大" in action_ev.payload["result_text"]

    def test_ponder_creates_intent_and_returns(self, sqlite_store):
        """ponder 実行: 外に出ない作業ターンで考え、生まれた [INTENT_NEW] が意図になる。

        意図の入口は拾い上げの2点だけだったが、考えた結果「これをやりたい」に至るのは
        行動に先行する欲求の発見なので、ponder を3つ目の入口にした（2026-12-13）。
        新規は born_from="ponder"、書式・「なし」除外は拾い上げと共有。返答は帰還も兼ね、
        自分の中で考えただけなので action.performed に相手（counterpart）は付けない。
        """
        char_id, _ = _make_character(sqlite_store, action_menu={"ponder": True})
        intent = _make_hot_intent(sqlite_store, char_id, description="あの発想を別の場面に転がしたい")
        mock = AsyncMock(side_effect=[
            f"[ACTION: {intent.id} | ponder | 否定形で定義する発想]",
            "料理の段取りにも使えそう。試してみたい。\n"
            "[INTENT_NEW: 献立を『作らないもの』から決めてみたい | self]\n"
            "[INTENT_NEW: なし]\n"
            f"[INTENT_FULFILLED: {intent.id}]",
        ])
        with patch("backend.services.actions.runner.ask_character_with_tools", new=mock):
            result = asyncio.run(run_action_cycle(
                char_id, sqlite_store, {}, memory_manager=MagicMock(),
            ))
        assert result["status"] == "executed" and result["menu"] == "ponder"
        assert result["fulfilled"] is True
        assert mock.await_count == 2
        assert "INTENT_NEW" in mock.await_args_list[1].kwargs["messages"][-1]["content"]
        born = [
            i for i in sqlite_store.list_intents(char_id, status="active")
            if i.born_from == "ponder"
        ]
        assert [i.description for i in born] == ["献立を『作らないもの』から決めてみたい"]
        assert born[0].target == "self"
        action_ev = sqlite_store.list_timeline_events(
            char_id, event_type_prefixes=["action.performed"],
        )[0]
        assert action_ev.counterpart is None
        assert action_ev.payload["created_intents"] == [born[0].id]

    def test_play_carries_shell_budget_only_in_work_turn(self, sqlite_store):
        """play 実行: 作業ターンにだけ shell の手数の予算（batch_context.shell_budget）が載り、終われば片付く。

        - 問い合わせ（1回目）には予算を載せない。作業ターン（2回目）には id と上限 30 が載る
        - 作業ターンが終わったら、その id の数え上げは playground から消える（溜まり続けない）
        - 自分の時間なので action.performed に相手は付かない。返答は帰還も兼ねる
        """
        from backend.character_actions import playground

        char_id, _ = _make_character(sqlite_store, action_menu={"play": True})
        intent = _make_hot_intent(sqlite_store, char_id, description="CTF をやってみたい", target="self")
        seen = {}

        async def fake_ask(**kwargs):
            seen.setdefault("contexts", []).append(kwargs.get("batch_context"))
            if len(seen["contexts"]) == 1:
                return f"[ACTION: {intent.id} | play | 練習用の pwn]"
            budget = kwargs["batch_context"]["shell_budget"]
            # 作業ターンの最中に shell を1手使った体にする
            playground._take_budget(budget)
            seen["in_turn"] = dict(playground._budget_used)
            return f"スタックの様子は見えた。続きは次回。\n[INTENT_SETTLED: {intent.id}]"

        with patch("backend.services.actions.runner.ask_character_with_tools", new=fake_ask):
            result = asyncio.run(run_action_cycle(
                char_id, sqlite_store, {}, memory_manager=MagicMock(),
            ))
        assert result["status"] == "executed" and result["menu"] == "play"
        assert result["settled"] is True
        first, second = seen["contexts"]
        assert first is None
        assert second["shell_budget"]["limit"] == 30
        budget_id = second["shell_budget"]["id"]
        assert seen["in_turn"].get(budget_id) == 1
        assert budget_id not in playground._budget_used
        action_ev = sqlite_store.list_timeline_events(
            char_id, event_type_prefixes=["action.performed"],
        )[0]
        assert action_ev.counterpart is None

    def test_research_has_no_shell_budget(self, sqlite_store):
        """play 以外の作業ターン（research）には予算を載せない（shell は数えずに使える）。"""
        char_id, _ = _make_character(sqlite_store, action_menu={"research": True})
        intent = _make_hot_intent(sqlite_store, char_id, description="流星群のことを知りたい", target="self")
        mock = AsyncMock(side_effect=[
            f"[ACTION: {intent.id} | research | 流星群]",
            f"わかった。\n[INTENT_SETTLED: {intent.id}]",
        ])
        with patch("backend.services.actions.runner.ask_character_with_tools", new=mock):
            asyncio.run(run_action_cycle(char_id, sqlite_store, {}, memory_manager=MagicMock()))
        assert mock.await_args_list[1].kwargs.get("batch_context") is None

    def test_ponder_hidden_when_menu_off(self, sqlite_store):
        """ponder が OFF なら設問に出さず、選んでも執行しない。"""
        char_id, _ = _make_character(sqlite_store, action_menu={"push": True})
        intent = _make_hot_intent(sqlite_store, char_id)
        mock = AsyncMock(side_effect=[f"[ACTION: {intent.id} | ponder | 考えたい]"])
        with patch("backend.services.actions.runner.ask_character_with_tools", new=mock):
            result = asyncio.run(run_action_cycle(
                char_id, sqlite_store, {}, memory_manager=MagicMock(),
            ))
        assert "- ponder:" not in mock.await_args_list[0].kwargs["messages"][0]["content"]
        assert result["status"] == "declined"

    def test_disabled_menu_choice_is_declined(self, sqlite_store):
        """OFF のメニューを選んでも執行されない（許可は設計者の領分）。"""
        char_id, _ = _make_character(sqlite_store, action_menu={"push": True})
        intent = _make_hot_intent(sqlite_store, char_id)
        result = self._run(sqlite_store, char_id, [
            f"[ACTION: {intent.id} | research | 検索したい]",
        ])
        assert result["status"] == "declined"

    def test_inquiry_cost_guard(self, sqlite_store):
        """問い合わせの日次上限に達したら LLM を呼ばずスキップ。"""
        char_id, _ = _make_character(sqlite_store, action_menu={"push": True})
        _make_hot_intent(sqlite_store, char_id)
        today = datetime.now().date().isoformat()
        sqlite_store.set_setting(f"action_inquiry_count_{today}", "6")
        result = self._run(sqlite_store, char_id, [])
        assert result["status"] == "skipped" and "上限" in result["reason"]

    def test_exec_cost_guard(self, sqlite_store):
        """実行の日次上限に達したら選択があっても執行しない。"""
        char_id, _ = _make_character(sqlite_store, action_menu={"push": True})
        intent = _make_hot_intent(sqlite_store, char_id)
        today = datetime.now().date().isoformat()
        sqlite_store.set_setting(f"action_exec_count_{today}", "3")
        result = self._run(sqlite_store, char_id, [
            f"[ACTION: {intent.id} | push | やあ]",
        ])
        assert result["status"] == "skipped" and "上限" in result["reason"]


class TestActionMenuLedger:
    """行動メニュー台帳（ACTION_MENUS）の整合を検証するテストクラス。

    メニューの定義はトグルキー・タグ・設問文・振り分け・相手・帰還の方式が7か所に散っていた
    （2026-12-13 に台帳化）。台帳に1件足せば設問・タグ書式・設定フォームまで揃うことと、
    設定画面のテンプレートにトグルが置かれていることを固定する。
    """

    def test_every_menu_is_in_question_and_tag(self):
        """全メニューが ON なら、設問の説明行・中身の説明・タグの書式に全部出る。"""
        from types import SimpleNamespace

        from backend.services.actions.runner import (
            ACTION_MENUS, _build_action_question, _enabled_menus,
        )

        char = SimpleNamespace(action_menu={m.toggle_key: True for m in ACTION_MENUS})
        menus = _enabled_menus(char)
        intent = SimpleNamespace(id=str(uuid.uuid4()), description="d", target=None)
        question = _build_action_question([intent], menus, "もわ")
        for m in ACTION_MENUS:
            assert f"- {m.tag}:" in question
            assert f"  - {m.tag} の中身 =" in question
            assert _parse_action_choice(f"[ACTION: {intent.id[:8]} | {m.tag}]")["menu"] == m.tag

    def test_settings_form_and_template_cover_all_toggles(self):
        """設定フォームの組み立てとテンプレートのトグルが台帳のキーを全部持つ。"""
        from pathlib import Path

        from backend.api.ui.characters import _build_action_menu
        from backend.services.actions import ACTION_MENU_KEYS

        form = {f"action_menu_{k}": "1" for k in ACTION_MENU_KEYS}
        assert _build_action_menu(form) == {k: True for k in ACTION_MENU_KEYS}
        html = Path("backend/templates/character_edit.html").read_text(encoding="utf-8")
        for k in ACTION_MENU_KEYS:
            assert f'name="action_menu_{k}"' in html


class TestCycleRouting:
    """台帳化・作業ターン共通化で決め直した経路を検証するテストクラス（2026-12-13）。

    - 意図 ID は短縮8桁で見せ、本人が8桁で書いても候補の中で解決される
    - scene は相手を付けない（ふらっと出かけただけで対人接触・GM への働きかけにしない）
    - research の作業ターンでも [INTENT_NEW] で意図を残せる（born_from はタグ値）
    - 作業ターンが途切れたら実行に数えない（封筒なし → クールダウンも掛からない）
    - 無効なメニューは実行上限を減らさず、決着の宣言は選んだ意図も含めて適用する
    """

    def _run(self, sqlite_store, char_id, responses, **kwargs):
        mock = AsyncMock(side_effect=responses)
        with patch("backend.services.actions.runner.ask_character_with_tools", new=mock):
            result = asyncio.run(run_action_cycle(
                char_id, sqlite_store, {}, memory_manager=MagicMock(), **kwargs,
            ))
        return result, mock

    def test_short_id_shown_and_resolved(self, sqlite_store):
        """設問には8桁だけが出て、8桁の ACTION / 帰還タグがそのまま通る。"""
        char_id, _ = _make_character(sqlite_store, action_menu={"push": True})
        intent = _make_hot_intent(sqlite_store, char_id)
        short = intent.id[:8]
        result, mock = self._run(sqlite_store, char_id, [
            f"[ACTION: {short} | push | やあ]",
            f"[INTENT_FULFILLED: {short}]",
        ])
        question = mock.await_args_list[0].kwargs["messages"][0]["content"]
        assert f"[{short}]" in question and intent.id not in question
        assert result["status"] == "executed" and result["fulfilled"] is True

    def test_scene_has_no_counterpart(self, sqlite_store):
        """相手が user の意図でも、scene の action.performed に相手は付かない。"""
        char_id, _ = _make_character(sqlite_store, action_menu={"impromptu_scene": True})
        intent = _make_hot_intent(sqlite_store, char_id, target="user")
        with patch(
            "backend.services.actions.runner._execute_scene",
            new=AsyncMock(return_value={"summary": "ふらっと出かけてきた（3場面）"}),
        ):
            result, _ = self._run(sqlite_store, char_id, [
                f"[ACTION: {intent.id} | scene]", "まだ。",
            ])
        assert result["status"] == "executed"
        ev = sqlite_store.list_timeline_events(char_id, event_type_prefixes=["action.performed"])[0]
        assert ev.counterpart is None

    def test_research_can_leave_new_intent(self, sqlite_store):
        """research の作業ターンに書いた [INTENT_NEW] が born_from="research" で意図になる。"""
        char_id, _ = _make_character(sqlite_store, action_menu={"research": True})
        intent = _make_hot_intent(sqlite_store, char_id, target="self")
        result, _ = self._run(sqlite_store, char_id, [
            f"[ACTION: {intent.id} | research | 石狩の朝市]",
            "日曜の朝だけらしい。\n[INTENT_NEW: 日曜の朝に朝市まで歩いてみたい | self]",
        ])
        assert result["status"] == "executed"
        born = [i for i in sqlite_store.list_intents(char_id) if i.born_from == "research"]
        assert [i.description for i in born] == ["日曜の朝に朝市まで歩いてみたい"]

    def test_interrupted_work_turn_is_not_counted(self, sqlite_store):
        """作業ターンの返答が取れなければ封筒を残さず、次の評価でまた候補に出る。"""
        char_id, _ = _make_character(sqlite_store, action_menu={"ponder": True})
        intent = _make_hot_intent(sqlite_store, char_id)
        result, mock = self._run(sqlite_store, char_id, [
            f"[ACTION: {intent.id} | ponder | あれ]", None,
        ])
        assert result["status"] == "failed"
        assert mock.await_count == 2  # 帰還は問わない
        assert sqlite_store.list_timeline_events(
            char_id, event_type_prefixes=["action.performed"],
        ) == []
        assert [i.id for i in evaluate_action_urge(sqlite_store, char_id)] == [intent.id]

    def test_invalid_menu_keeps_exec_cap_and_applies_marks(self, sqlite_store):
        """OFF のメニューを選ぶと見送り扱い。実行上限は減らず、選んだ意図の一区切りも効く。"""
        char_id, _ = _make_character(sqlite_store, action_menu={"push": True})
        intent = _make_hot_intent(sqlite_store, char_id)
        result, _ = self._run(sqlite_store, char_id, [
            f"[ACTION: {intent.id} | ponder | 考えたい]\n[INTENT_SETTLED: {intent.id}]",
        ])
        assert result["status"] == "declined"
        assert result["settled"] == [intent.id]
        today = datetime.now().date().isoformat()
        assert sqlite_store.get_setting(f"action_exec_count_{today}", "0") == "0"
