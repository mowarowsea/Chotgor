"""言葉を返さない `[no_reply]` の共通判定のテスト（docs/spec/character_resident_rules.md §7.14）。

判定（no_reply.is_no_reply / is_silent）は、1on1 の通常送信・単独配達・うつつ／シナリオの PC 発言が共有する。
ここでは判定そのものと、各経路がこの判定を通っていること（独自の判定に戻っていないこと）を固定する。
"""

import inspect

from backend.services.chat.no_reply import NO_REPLY_TAG_GUIDE, is_no_reply, is_silent


class TestJudgement:
    """is_no_reply / is_silent の判定のテスト。前後の空白・改行は無視し、他の言葉が混ざれば発言扱い。"""

    def test_marker_only_is_no_reply(self):
        assert is_no_reply("[no_reply]")
        assert is_no_reply("  [no_reply]\n")

    def test_marker_with_words_is_not_no_reply(self):
        assert not is_no_reply("うん [no_reply]")
        assert not is_no_reply("No reply.")

    def test_silent_covers_empty_and_marker(self):
        assert is_silent("")
        assert is_silent(None)
        assert is_silent(" \n")
        assert is_silent("[no_reply]")
        assert not is_silent("やあ")


class TestSharedAcrossModes:
    """各経路が共通の判定を使っていることのテスト（判定の二重定義を作らない）。"""

    def test_pc_turn_saving_uses_is_silent(self):
        """うつつ／シナリオの PC 発言の保存は is_silent で弾く（[no_reply] だけのターンは残さない）。"""
        from backend.services.scenario_chat import loop_strategies

        assert loop_strategies.is_silent is is_silent
        assert "if not is_silent(full_text):" in inspect.getsource(loop_strategies)

    def test_reaction_module_reuses_marker(self):
        """単独配達の注釈は同じ NO_REPLY_MARKER を使う。"""
        from backend.services.chat import no_reply, reactions

        assert reactions.NO_REPLY_MARKER == no_reply.NO_REPLY_MARKER

    def test_chat_guide_mentions_marker(self):
        """チャットのシステムプロンプトに載る操作ガイドに [no_reply] の書き方がある。"""
        assert "[no_reply]" in NO_REPLY_TAG_GUIDE
