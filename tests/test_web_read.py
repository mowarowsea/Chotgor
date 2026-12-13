"""web_read（ページ本文を読む）ツールのテスト。

検証対象（docs/spec/character_resident_rules.md §7.6.1）:
    - Tavily extract の結果本文を返す・長い本文は上限で切る
    - URL 不正・キー未設定・読めなかったページはエラー文で返す（例外で落ちない）
    - ToolExecutor から web_read として呼べる
Tavily クライアントはモックする。
"""

from unittest.mock import MagicMock, patch

from backend.character_actions.web_searcher import WebSearcher


def _searcher(api_key="k"):
    store = MagicMock()
    store.get_setting.return_value = api_key
    return WebSearcher(store)


class TestWebRead:
    """WebSearcher.read の正常系・異常系を検証するテストクラス。

    キャラが検索結果から開いたページを読む道具なので、どんな失敗でも
    例外ではなく「読めなかった」旨のテキストを返し、会話やバッチを止めないことを確かめる。
    """

    def test_returns_page_text(self):
        """extract の raw_content を本文として返す。"""
        client = MagicMock()
        client.extract.return_value = {"results": [{"url": "https://a", "raw_content": "本文です"}]}
        with patch("tavily.TavilyClient", return_value=client):
            text = _searcher().read("https://a")
        assert "本文です" in text and "https://a" in text

    def test_truncates_long_page(self):
        """上限を超える本文は先頭で切り、切ったことを書き添える。"""
        client = MagicMock()
        client.extract.return_value = {"results": [{"raw_content": "あ" * 20000}]}
        with patch("tavily.TavilyClient", return_value=client):
            text = _searcher().read("https://a")
        assert "切った" in text
        assert text.count("あ") == WebSearcher._READ_MAX_CHARS

    def test_failed_page_is_reported_not_raised(self):
        """読めなかったページは failed_results の理由を添えて返す。"""
        client = MagicMock()
        client.extract.return_value = {"results": [], "failed_results": [{"url": "https://a", "error": "403"}]}
        with patch("tavily.TavilyClient", return_value=client):
            text = _searcher().read("https://a")
        assert "読めませんでした" in text and "403" in text

    def test_rejects_non_http_url(self):
        """http(s) 以外は呼ばずにエラー文。"""
        assert "URL" in _searcher().read("file:///etc/passwd")

    def test_missing_api_key(self):
        """キー未設定はエラー文（error を含み、ツール記録で失敗扱いになる）。"""
        text = _searcher(api_key="").read("https://a")
        assert text.startswith("[web_read")

    def test_executor_dispatches_web_read(self):
        """ToolExecutor.execute("web_read") が WebSearcher.read に届く。"""
        from backend.character_actions.executor import ToolExecutor

        with patch.object(WebSearcher, "read", return_value="読んだ") as read:
            ex = ToolExecutor(
                character_id="c", session_id=None,
                memory_manager=MagicMock(), working_memory_manager=None,
            )
            assert ex.execute("web_read", {"url": "https://a"}) == "読んだ"
        read.assert_called_once_with(url="https://a")
