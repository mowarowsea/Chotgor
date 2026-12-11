"""部屋と体の書き留め（look / note、docs/spec/look_note.md）のテスト。"""

import pytest
from unittest.mock import MagicMock

from backend.character_actions import surroundings
from backend.character_actions.surroundings import delete_character_files, look, note


@pytest.fixture(autouse=True)
def files_dir(tmp_path, monkeypatch):
    """置き場を一時ディレクトリへ差し替える（実データ data/character_files を触らない）。"""
    monkeypatch.setenv("CHARACTER_FILES_DIR", str(tmp_path))
    return tmp_path


class TestLookNote:
    """look / note の読み書きを検証する。

    - 未作成は「まだ何も書き留めていない」で返す（エラーにしない）
    - note は全文上書き（前の内容は残らない）
    - 空で note すると中身が空になり、look は未作成と同じ返事になる
    - target は my_room / user_room / my_body の3つだけ。それ以外はエラー文
    - キャラごとに置き場が分かれ、他キャラの書き留めは見えない
    """

    def test_empty_then_write_then_overwrite(self, files_dir):
        assert "まだ何も書き留めていない" in look("c1", "my_room")
        note("c1", "my_room", "本棚と青いカーテン")
        assert look("c1", "my_room") == "【自分の部屋】\n本棚と青いカーテン"
        note("c1", "my_room", "カーペットに茶色の染み")
        out = look("c1", "my_room")
        assert "茶色の染み" in out and "本棚" not in out
        assert (files_dir / "c1" / "my_room.txt").read_text(encoding="utf-8") == "カーペットに茶色の染み"
        assert not (files_dir / "c1" / "my_room.txt.tmp").exists()

    def test_clear(self):
        note("c1", "my_body", "黒髪")
        assert "空にした" in note("c1", "my_body", "")
        assert "まだ何も書き留めていない" in look("c1", "my_body")

    def test_unknown_target(self, files_dir):
        assert "error" in look("c1", "kitchen")
        assert "error" in note("c1", "../evil", "x")
        assert not any(files_dir.rglob("*.txt"))

    def test_characters_are_separate(self):
        note("c1", "user_room", "猫がいる")
        assert "まだ何も書き留めていない" in look("c2", "user_room")


class TestExecutorAndDeletion:
    """ツール実行口からの呼び出しと、キャラ削除での後始末を検証する。

    executor の look / note は character_id を本人に固定して surroundings へ渡す。
    キャラ削除（delete_character_with_inscribed_memories）は置き場のディレクトリごと消す。
    """

    def test_executor_dispatch(self):
        from backend.character_actions.executor import ToolExecutor
        ex = ToolExecutor.__new__(ToolExecutor)
        ex.character_id = "c9"
        ex.logger = MagicMock()
        assert "書き留めた" in ex._dispatch("note", {"target": "my_room", "content": "机"})
        assert "机" in ex._dispatch("look", {"target": "my_room"})
        assert (surroundings.character_files_dir() / "c9" / "my_room.txt").exists()

    def test_character_delete_removes_files(self, sqlite_store, files_dir):
        import uuid
        from backend.services.memory.manager import InscribedMemoryManager
        cid = str(uuid.uuid4())
        sqlite_store.create_character(character_id=cid, name="はる")
        note(cid, "my_body", "黒髪")
        manager = InscribedMemoryManager(sqlite=sqlite_store, vector_store=MagicMock())
        assert manager.delete_character_with_inscribed_memories(cid)
        assert not (files_dir / cid).exists()

    def test_delete_missing_is_noop(self):
        delete_character_files("nobody")
        delete_character_files("")


class TestSwappableStore:
    """保存口（CharacterFileStore）を差し替えられることを検証する。

    look / note / キャラ削除は保存口だけを通るので、別の置き場の実装（ここではメモリ上の辞書）に
    差し替えると、ローカルのファイルには一切触らずに同じ振る舞いになる。
    """

    def test_memory_store(self, files_dir):
        class MemoryStore:
            def __init__(self):
                self.data = {}

            def read(self, cid, name):
                return self.data.get((cid, name))

            def write(self, cid, name, text):
                self.data[(cid, name)] = text

            def delete_all(self, cid):
                self.data = {k: v for k, v in self.data.items() if k[0] != cid}

        original = surroundings.get_store()
        mem = MemoryStore()
        surroundings.set_store(mem)
        try:
            note("c1", "my_room", "ソファ")
            assert "ソファ" in look("c1", "my_room")
            assert mem.data == {("c1", "my_room"): "ソファ"}
            delete_character_files("c1")
            assert mem.data == {}
            assert not any(files_dir.rglob("*"))
        finally:
            surroundings.set_store(original)
