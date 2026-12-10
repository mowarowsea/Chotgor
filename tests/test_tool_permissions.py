"""キャラクター用ツールが claude CLI の許可リストに漏れなく載っていることの検査。

背景（2026-12-10 棚卸し #4）:
    claude_cli は非対話（--print）モードで動くため、`.claude/settings.json` の
    permissions.allow に無い MCP ツールは呼んでも拒否される。wake_up を追加したとき
    許可リストへの追記が漏れ、眠ったまま対面している本人が起きられない状態になっていた。
    ツールを足すたびに手で追記する運用なので、ツール定義と許可リストの突き合わせを
    テストで固定する。

`.claude/` は .gitignore 対象のため、ファイルが無い環境（新規クローン等）ではスキップする。
"""

import json
from pathlib import Path

import pytest

from backend.character_actions.tool_specs import BASE_TOOL_SPECS, CONTEXT_TOOL_SPECS

_SETTINGS = Path(__file__).resolve().parent.parent / ".claude" / "settings.json"


class TestCharacterToolsAreAllowedForClaudeCli:
    """全キャラクター用ツール（常設＋文脈別）が `mcp__chotgor__<名前>` で許可されていること。"""

    def test_every_tool_spec_is_in_allow_list(self):
        if not _SETTINGS.is_file():
            pytest.skip(".claude/settings.json が無い環境")
        allow = set(json.loads(_SETTINGS.read_text(encoding="utf-8"))["permissions"]["allow"])
        names = [s.name for s in BASE_TOOL_SPECS] + list(CONTEXT_TOOL_SPECS)
        missing = [n for n in names if f"mcp__chotgor__{n}" not in allow]
        assert missing == [], f"permissions.allow に無いツール: {missing}"
