"""部屋と体の書き留め — look / note ツールの実装。

docs/spec/look_note.md。キャラ本人が、自分の部屋・相手の部屋・自分の体について
変わらない事実を書き留め、読み返す。保存は data/character_files/{character_id}/{target}.txt。
"""

import logging
import os
import shutil
from pathlib import Path

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parents[2]

TARGETS: tuple[str, ...] = ("my_room", "user_room", "my_body")

_TARGET_LABELS = {
    "my_room": "自分の部屋",
    "user_room": "相手の部屋",
    "my_body": "自分の体",
}


def character_files_dir() -> Path:
    """置き場のルート。テストは環境変数 CHARACTER_FILES_DIR で差し替える。"""
    return Path(os.getenv("CHARACTER_FILES_DIR", str(_PROJECT_ROOT / "data" / "character_files")))


def _path(character_id: str, target: str) -> Path:
    return character_files_dir() / character_id / f"{target}.txt"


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
        text = _path(character_id, target).read_text(encoding="utf-8")
    except FileNotFoundError:
        return f"{label}について、まだ何も書き留めていない。"
    except OSError as e:
        logger.exception("look 読み込み失敗 char=%s target=%s", character_id, target)
        return f"[look error: 開けませんでした ({e})]"
    if not text.strip():
        return f"{label}について、まだ何も書き留めていない。"
    return f"【{label}】\n{text}"


def note(character_id: str, target: str, content: str) -> str:
    if target not in TARGETS:
        return f"[note error: target は {' / '.join(TARGETS)} のどれか]"
    path = _path(character_id, target)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".txt.tmp")
        tmp.write_text(content, encoding="utf-8")
        os.replace(tmp, path)
    except OSError as e:
        logger.exception("note 書き込み失敗 char=%s target=%s", character_id, target)
        return f"[note error: 書き込めませんでした ({e})]"
    label = _TARGET_LABELS[target]
    if not content.strip():
        return f"{label}の書き留めを空にした。"
    return f"{label}について書き留めた（{len(content)}文字）。"


def delete_character_files(character_id: str) -> None:
    """キャラ削除時に置き場ごと消す（無ければ何もしない）。"""
    if not character_id:
        return
    shutil.rmtree(character_files_dir() / character_id, ignore_errors=True)
