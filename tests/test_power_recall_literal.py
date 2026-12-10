"""power_recall の「言葉どおり検索」（引用符で囲んだ語句の文字列一致検索）のテスト。

背景（2026-12-10）:
    はるが意図「『ほら、ここ』のこと…笑い話にしたい」の出どころを power_recall で探したが、
    ベクトル検索は長い発言に埋もれた短い台詞を拾えず、出どころが書かれていた
    ワーキングメモリのポストはそもそも検索対象外だったため、見つけられなかった。
    そこで、クエリ中の引用符（「」『』【】""“”``）で囲んだ語句を、
    1on1 の会話・WM ポスト・保存記憶から文字列一致でも探すようにした
    （docs/current-spec/character_resident_rules.md §4.3.1）。

このファイルで検証すること:
    - extract_quoted_phrases: 6種の引用符・2文字未満の除外・重複除去・最大3件
    - InscribedMemoryManager.literal_recall（実 SQLite）:
        * 3ソース（会話・WM・保存記憶）を横断し、古い順に top_k 件・総件数つきで返す
        * 総数が top_k を超えたら最古側＋最新側の両端を返し、間の件数を omitted に入れる
          （頻出語で古いものばかり返り最新の文脈に届かない、というはるの指摘への対策）
        * 他キャラの会話/WM/記憶、システムメッセージ、論理削除記憶は拾わない
        * 閉じた WM スレッドのポストも拾う
        * LIKE のワイルドカード（% _）をリテラルとして扱う
        * 会話ヒットはヒット箇所周辺だけを切り出す
    - InscribedMemoryManager.power_recall:
        * literal キーが加わり、ベクトル側の重複会話ヒットが外れる
        * embedding 障害時、literal に結果があれば例外にせず vector_error つきで返す／無ければ送出
    - 表示整形（format_literal_hits / format_power_recall_turn / ToolExecutor._power_recall）
"""

from datetime import datetime
from unittest.mock import MagicMock, patch

import pytest
from sqlalchemy import text

from backend.character_actions.recaller import format_power_recall_turn
from backend.repositories.lance.store import EmbeddingError
from backend.services.memory.format import format_literal_hits
from backend.services.memory.manager import InscribedMemoryManager, extract_quoted_phrases

CHAR_ID = "char-haru"
OTHER_ID = "char-other"


def _set_created_at(store, table: str, row_id: str, when: datetime) -> None:
    """テスト用に created_at を固定する（古い順の並びを検証するため）。"""
    with store.engine.begin() as conn:
        conn.execute(
            text(f"UPDATE {table} SET created_at = :t WHERE id = :id"),
            {"t": when.strftime("%Y-%m-%d %H:%M:%S.%f"), "id": row_id},
        )


@pytest.fixture
def seeded(sqlite_store):
    """はる（本人）と別キャラの会話・WM・保存記憶を投入した SQLite。"""
    s = sqlite_store
    s.create_character(CHAR_ID, "はる")
    s.create_character(OTHER_ID, "べつ")

    s.create_chat_session("sess-haru", "はる@default")
    s.create_chat_session("sess-other", "べつ@default")
    long_text = "前置き" * 200 + "ほら、ここ。" + "後書き" * 200
    s.create_chat_message("m1", "sess-haru", "user", long_text)
    s.create_chat_message("m2", "sess-haru", "character", "……ここ……っ　ほら、ここ", character_name="はる")
    s.create_chat_message("m-sys", "sess-haru", "user", "ほら、ここ（通知）", is_system_message=True)
    s.create_chat_message("m-other", "sess-other", "user", "ほら、ここ（別キャラ）")
    s.create_chat_message("m-pct", "sess-haru", "user", "進捗は100%完了")
    _set_created_at(s, "chat_messages", "m1", datetime(2026, 11, 5, 23, 16))
    _set_created_at(s, "chat_messages", "m2", datetime(2026, 11, 5, 23, 17))

    s.add_working_memory_thread("th-open", CHAR_ID, "emotion", summary="平熱の機嫌")
    s.add_working_memory_post("p1", "th-open", "もわが「ほら、ここ」と言った。主語がなかった。")
    _set_created_at(s, "working_memory_posts", "p1", datetime(2026, 11, 5, 23, 20))
    s.add_working_memory_thread("th-closed", CHAR_ID, "topic", summary="閉じた話")
    s.add_working_memory_post("p2", "th-closed", "「ほら、ここ」は寝かせておく。")
    _set_created_at(s, "working_memory_posts", "p2", datetime(2026, 11, 29, 0, 31))
    s.update_working_memory_thread("th-closed", is_open=False)
    s.add_working_memory_thread("th-other", OTHER_ID, "emotion", summary="他人")
    s.add_working_memory_post("p-other", "th-other", "ほら、ここ（他人のWM）")

    s.create_inscribed_memory("mem1", CHAR_ID, "「ほら、ここ」は二人の主語だった", memory_category="user")
    _set_created_at(s, "inscribed_memories", "mem1", datetime(2026, 11, 6, 3, 0))
    s.create_inscribed_memory("mem-del", CHAR_ID, "ほら、ここ（忘れた記憶）")
    s.soft_delete_inscribed_memory("mem-del")
    return s


@pytest.fixture
def vector_store():
    """ベクトル検索はヒットなし（言葉どおり検索だけを見る）を既定にしたモック。"""
    vs = MagicMock()
    vs.recall_inscribed_memory.return_value = []
    vs.recall_chat_turns.return_value = []
    return vs


@pytest.fixture
def manager(seeded, vector_store):
    return InscribedMemoryManager(sqlite=seeded, vector_store=vector_store)


class TestExtractQuotedPhrases:
    """クエリから引用符で囲まれた語句を取り出す規則のテスト。"""

    def test_6種の引用符をすべて拾う(self):
        """「」『』【】""“”`` のどれで囲んでも語句として取り出されること（最大3件なので2回に分ける）。"""
        assert extract_quoted_phrases("「あい」『かき』【さし】") == ["あい", "かき", "さし"]
        assert extract_quoted_phrases('"たち" “なに” `はひ`') == ["たち", "なに", "はひ"]

    def test_引用符なしなら空(self):
        """引用符が無いクエリは従来どおりベクトル検索のみになるよう、空リストを返すこと。"""
        assert extract_quoted_phrases("もわが言ってた台詞") == []

    def test_1文字の語句と重複は捨てる(self):
        """1文字はノイズなので除外し、同じ語句は1回だけにすること。前後の空白は落とす。"""
        assert extract_quoted_phrases("「あ」「 ほら 」『ほら』") == ["ほら"]

    def test_最大3件まで(self):
        """引用符が大量に並んでも検索が暴走しないよう、先頭3件で打ち切ること。"""
        assert extract_quoted_phrases("「あい」「うえ」「おか」「きく」") == ["あい", "うえ", "おか"]


class TestLiteralRecall:
    """InscribedMemoryManager.literal_recall を実 SQLite で検証する。"""

    def test_3ソースを横断して古い順に返す(self, manager):
        """会話・WM（開閉とも）・保存記憶のヒットが created_at の古い順に並ぶこと。
        他キャラ・システムメッセージ・論理削除記憶は含まれないこと。"""
        groups = manager.literal_recall(CHAR_ID, "「ほら、ここ」の場面", top_k=10)
        assert len(groups) == 1
        g = groups[0]
        assert g["phrase"] == "ほら、ここ"
        assert g["total"] == 5
        kinds = [(h["kind"], h.get("message_id") or h.get("thread_id") or h["snippet"][:3]) for h in g["hits"]]
        assert kinds == [
            ("chat", "m1"), ("chat", "m2"), ("wm", "th-open"), ("memory", "「ほら"), ("wm", "th-closed"),
        ]

    def test_top_k超過時は最古1件と最新の残り_top_k3以下(self, manager):
        """top_k<=3 で溢れたら、最古1件＋最新 (top_k-1) 件を返すこと。
        全5件（m1, m2, p1, mem1, p2 の順）に top_k=2 → m1 と p2。間の3件は omitted に数える。
        total は全ヒット件数のまま。"""
        g = manager.literal_recall(CHAR_ID, "「ほら、ここ」", top_k=2)[0]
        assert g["total"] == 5
        ids = [h.get("message_id") or h.get("thread_id") for h in g["hits"]]
        assert ids == ["m1", "th-closed"]
        assert (g["omitted"], g["omitted_at"]) == (3, 1)

    def test_top_k超過時は最古2件と最新の残り_top_k4以上(self, manager):
        """top_k>=4 で溢れたら最古2件＋最新 (top_k-2) 件。ソースをまたいだ最新側
        （保存記憶 mem1 と閉じた WM p2）が正しく拾われること。"""
        g = manager.literal_recall(CHAR_ID, "「ほら、ここ」", top_k=4)[0]
        kinds = [(h["kind"], h.get("message_id") or h.get("thread_id")) for h in g["hits"]]
        assert kinds == [("chat", "m1"), ("chat", "m2"), ("memory", None), ("wm", "th-closed")]
        assert (g["omitted"], g["omitted_at"]) == (1, 2)

    def test_溢れなければ省略なし(self, manager):
        """総数が top_k 以内なら全件を古い順に返し、omitted は 0 であること。"""
        g = manager.literal_recall(CHAR_ID, "「ほら、ここ」", top_k=5)[0]
        assert len(g["hits"]) == 5
        assert g["omitted"] == 0

    def test_閉じたスレッドの印が付く(self, manager):
        """閉じたスレッドのポストは thread_open=False で返り、見出しも添えられること。"""
        hits = manager.literal_recall(CHAR_ID, "「ほら、ここ」", top_k=10)[0]["hits"]
        closed = [h for h in hits if h["kind"] == "wm" and h["thread_id"] == "th-closed"][0]
        assert closed["thread_open"] is False
        assert closed["thread_summary"] == "閉じた話"

    def test_長い会話はヒット周辺だけ切り出す(self, manager):
        """1200字超の発言でも、ヒット語句を含む前後だけが省略記号つきで返ること。"""
        hit = manager.literal_recall(CHAR_ID, "「ほら、ここ」", top_k=1)[0]["hits"][0]
        assert hit["message_id"] == "m1"
        assert "ほら、ここ" in hit["snippet"]
        assert hit["snippet"].startswith("…") and hit["snippet"].endswith("…")
        assert len(hit["snippet"]) < 400

    def test_LIKEのワイルドカードはリテラル扱い(self, manager):
        """「0%」で探しても % がワイルドカードにならず、文字どおり一致したものだけ返ること。"""
        g = manager.literal_recall(CHAR_ID, "「0%完」", top_k=10)[0]
        assert [h.get("message_id") for h in g["hits"]] == ["m-pct"]
        g2 = manager.literal_recall(CHAR_ID, "「0_完」", top_k=10)[0]
        assert g2["total"] == 0 and g2["hits"] == []

    def test_引用符なしなら何もしない(self, manager):
        """引用符が無ければ空リストを返し、SQLite を叩かないこと。"""
        assert manager.literal_recall(CHAR_ID, "ほら、ここ", top_k=5) == []


class TestPowerRecallWithLiteral:
    """power_recall への合流（重複除去・embedding 障害時の縮退）のテスト。"""

    def test_literalキーが加わりベクトル側の重複会話が外れる(self, manager, vector_store):
        """言葉どおり検索に出た会話（m2）は、ベクトル検索側の chat_turns から除かれること。"""
        vector_store.recall_chat_turns.return_value = [
            {"id": "m2", "content": "x", "metadata": {"session_id": "sess-haru"}},
            {"id": "m-pct", "content": "y", "metadata": {"session_id": "sess-haru"}},
        ]
        result = manager.power_recall(CHAR_ID, "「ほら、ここ」", top_k=5)
        assert result["literal"][0]["total"] == 5
        assert [t["id"] for t in result["chat_turns"]] == ["m-pct"]

    def test_embedding障害でもliteralがあれば返す(self, manager, vector_store):
        """ベクトル検索が EmbeddingError でも、言葉どおり検索の結果は vector_error つきで返ること。"""
        vector_store.recall_inscribed_memory.side_effect = EmbeddingError("down")
        result = manager.power_recall(CHAR_ID, "「ほら、ここ」", top_k=5)
        assert result["vector_error"] == "down"
        assert result["literal"][0]["hits"]
        assert result["inscribed_memories"] == [] and result["chat_turns"] == []

    def test_embedding障害でliteralが空なら送出(self, manager, vector_store):
        """言葉どおり検索に何も無いときは、従来どおり EmbeddingError を呼び出し側へ送ること
        （executor の縮退メッセージ「記憶が消えたわけではない」へ繋ぐため）。"""
        vector_store.recall_inscribed_memory.side_effect = EmbeddingError("down")
        with pytest.raises(EmbeddingError):
            manager.power_recall(CHAR_ID, "引用符なし", top_k=5)


class TestLiteralFormatting:
    """本人へ渡す表示の整形テスト。"""

    def _groups(self, manager):
        return manager.literal_recall(CHAR_ID, "「ほら、ここ」", top_k=10)

    def test_出どころが辿れる形で並ぶ(self, manager):
        """会話は日時と話し手、WM はスレッドID先頭8桁と見出し、閉じたスレッドはその旨が付くこと。"""
        lines = format_literal_hits(self._groups(manager))
        body = "\n".join(lines)
        assert lines[0] == "▼ 言葉どおりに見つかった箇所 「ほら、ここ」（全5件）"
        assert "23:16 会話 / ユーザ:" in body
        assert "23:17 会話 / はる:" in body
        assert "ワーキングメモリ [th-open]「平熱の機嫌」:" in body
        assert "[th-close]「閉じた話」（閉じたスレッド）" in body
        assert "保存記憶 [user]:" in body

    def test_切り詰め時は件数の内訳を出す(self, manager):
        """top_k で切った場合は見出しに内訳を出し、最古側と最新側の間に省略行を挟むこと。
        省略行は top_k の上げ方・語句の絞り方まで本人に伝える。"""
        groups = manager.literal_recall(CHAR_ID, "「ほら、ここ」", top_k=2)
        lines = format_literal_hits(groups)
        assert lines[0].endswith("（全5件中、いちばん古い1件といちばん新しい1件）")
        assert "23:16 会話" in lines[1]
        assert lines[2] == "  …（間の 3 件は省略。見たいときは top_k を上げるか、言葉を絞る）"
        assert "閉じたスレッド" in lines[3]

    def test_ヒットなしの語句はその旨を出す(self):
        """語句ごとの見出しの下に「見つからなかった」が出ること。"""
        lines = format_literal_hits([{"phrase": "ないもの", "total": 0, "hits": []}])
        assert lines == ["▼ 言葉どおりに見つかった箇所 「ないもの」（全0件）", "  （見つからなかった）"]

    def test_タグ経路のターンに含まれる(self, manager):
        """タグ方式の注入ターンにも言葉どおり検索の結果が入り、「見つかりませんでした」は出ないこと。"""
        turn = format_power_recall_turn(
            {"inscribed_memories": [], "chat_turns": [], "literal": self._groups(manager)},
            "「ほら、ここ」",
        )
        assert "言葉どおりに見つかった箇所" in turn
        assert "見つかりませんでした" not in turn

    def test_tool経路でvector_error時も結果と縮退注記を返す(self, manager, vector_store):
        """ToolExecutor._power_recall が、ベクトル不調時に注記＋言葉どおり結果を返し、計器を鳴らすこと。"""
        from backend.character_actions.executor import ToolExecutor

        vector_store.recall_inscribed_memory.side_effect = EmbeddingError("down")
        executor = ToolExecutor.__new__(ToolExecutor)
        executor.memory_manager = manager
        executor.character_id = CHAR_ID
        executor.logger = MagicMock()
        with patch("backend.lib.instrument_recorder.fire_alarm") as alarm:
            out = executor._power_recall("「ほら、ここ」", 5)
        assert "意味の近さでの検索はできなかった" in out
        assert "言葉どおりに見つかった箇所" in out
        alarm.assert_called_once()
