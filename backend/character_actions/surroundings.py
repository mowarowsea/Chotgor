"""部屋と体の書き留め — look / note ツールの実装。

docs/spec/look_note.md。キャラ本人が、自分の部屋・相手の部屋・自分の体について
変わらない事実を書き留め、読み返す。

置き場は保存口（CharacterFileStore）の向こうに隔離している。look / note / キャラ削除は
保存口だけを呼ぶので、Google Drive 等へ移すときは保存口の実装を差し替えればよい（set_store）。
既定はローカルの data/character_files/{character_id}/{name}.txt。
"""

import logging
import os
import shutil
from pathlib import Path
from typing import Protocol

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parents[2]

TARGETS: tuple[str, ...] = ("my_room", "user_room", "my_body")

_TARGET_LABELS = {
    "my_room": "自分の部屋",
    "user_room": "相手の部屋",
    "my_body": "自分の体",
}


class CharacterFileStore(Protocol):
    """キャラ単位のテキストの保存口。name はキャラ内で一意な名前（拡張子なし）。"""

    def read(self, character_id: str, name: str) -> str | None:
        """無ければ None。読めないときは OSError を投げる。"""
        ...

    def write(self, character_id: str, name: str, text: str) -> None:
        """全文を置き換える。書けないときは OSError を投げる。"""
        ...

    def delete_all(self, character_id: str) -> None:
        """そのキャラの分をすべて消す（無ければ何もしない）。"""
        ...


def character_files_dir() -> Path:
    """ローカル保存のルート。テストは環境変数 CHARACTER_FILES_DIR で差し替える。"""
    return Path(os.getenv("CHARACTER_FILES_DIR", str(_PROJECT_ROOT / "data" / "character_files")))


class LocalCharacterFileStore:
    """data/character_files/{character_id}/{name}.txt に置く既定の実装。

    ルートは呼び出しのたびに解決する（環境変数の差し替えをテストで効かせるため）。
    """

    def _path(self, character_id: str, name: str) -> Path:
        return character_files_dir() / character_id / f"{name}.txt"

    def read(self, character_id: str, name: str) -> str | None:
        try:
            return self._path(character_id, name).read_text(encoding="utf-8")
        except FileNotFoundError:
            return None

    def write(self, character_id: str, name: str, text: str) -> None:
        # 一時ファイル→置き換えで、書き込み途中に止まっても半端なファイルを残さない
        path = self._path(character_id, name)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".txt.tmp")
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)

    def delete_all(self, character_id: str) -> None:
        if not character_id:
            return
        shutil.rmtree(character_files_dir() / character_id, ignore_errors=True)


_store: CharacterFileStore = LocalCharacterFileStore()


def get_store() -> CharacterFileStore:
    return _store


def set_store(store: CharacterFileStore) -> None:
    """保存口を差し替える（別の置き場へ移すとき・テスト用）。"""
    global _store
    _store = store


_TARGET_SCHEMA = {
    "type": "string",
    "enum": list(TARGETS),
    "description": "my_room = 自分の部屋 / user_room = 相手の部屋 / my_body = 自分の体",
}

LOOK_SCHEMA: dict = {
    "type": "object",
    "properties": {"target": _TARGET_SCHEMA},
    "required": ["target"],
}

LOOK_TOOL_DESCRIPTION: str = (
    "自分の部屋・相手の部屋・自分の体について、あなたが書き留めておいたことを見る。"
    "部屋に何があるか、体つきや髪型はどうだったかを話す前に確かめれば、その場で作らずに済む。"
)

NOTE_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "target": _TARGET_SCHEMA,
        "content": {
            "type": "string",
            "description": "書き留める全文。前の内容はすべてこれに置き換わる",
        },
    },
    "required": ["target", "content"],
}

NOTE_TOOL_DESCRIPTION: str = (
    "自分の部屋・相手の部屋・自分の体について、変わらないことを書き留める（全文を上書きする）。"
    "書くのは体の特徴やスタイル、部屋に何があるか、ちょっとした歴史"
    "（例: カーペットに茶色の染み。相手がコーヒーをこぼしたやつ）。"
    "いま眠い・いま散らかっている、のような一時的な様子は書かない。"
    "前の内容は消えるので、残したいところは look で見てから書き直す。"
)


def look(character_id: str, target: str) -> str:
    if target not in TARGETS:
        return f"[look error: target は {' / '.join(TARGETS)} のどれか]"
    label = _TARGET_LABELS[target]
    try:
        text = get_store().read(character_id, target)
    except OSError as e:
        logger.exception("look 読み込み失敗 char=%s target=%s", character_id, target)
        return f"[look error: 開けませんでした ({e})]"
    if not text or not text.strip():
        return f"{label}について、まだ何も書き留めていない。"
    return f"【{label}】\n{text}"


def note(character_id: str, target: str, content: str) -> str:
    if target not in TARGETS:
        return f"[note error: target は {' / '.join(TARGETS)} のどれか]"
    try:
        get_store().write(character_id, target, content)
    except OSError as e:
        logger.exception("note 書き込み失敗 char=%s target=%s", character_id, target)
        return f"[note error: 書き込めませんでした ({e})]"
    label = _TARGET_LABELS[target]
    if not content.strip():
        return f"{label}の書き留めを空にした。"
    return f"{label}について書き留めた（{len(content)}文字）。"


def delete_character_files(character_id: str) -> None:
    """キャラ削除時にそのキャラの分を消す。"""
    get_store().delete_all(character_id)
