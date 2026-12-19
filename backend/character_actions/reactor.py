"""Reactor — react ツール（キャラ本人が相手の発言に絵文字のリアクションを付ける）の実装。

docs/spec/message_reactions.md:
    - 1on1 専用（origin=="real" かつ session_id あり）。対面中は露出しない
      （context_tools.py が出し分ける。ここは実行側の二重ガード）。
    - 付ける先は、この会話の最新の相手の発言（いま返事をしようとしている発言）。
    - 本文を書かずにリアクションだけで返してもよい（その場合バブルは増えない）。
    - 付け直すと置き換わる（1つの発言に1つ）。
"""

import logging

from backend.services.chat.reactions import REACTION_PALETTE, normalize_emoji

logger = logging.getLogger(__name__)

_PALETTE_TEXT = " ".join(REACTION_PALETTE)

REACT_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "emoji": {
            "type": "string",
            "enum": list(REACTION_PALETTE),
            "description": f"付ける絵文字。次のどれか1つ: {_PALETTE_TEXT}",
        },
    },
    "required": ["emoji"],
}

REACT_TOOL_DESCRIPTION: str = (
    "相手のいちばん新しい発言に、絵文字のリアクションを1つ付ける。"
    "言葉にするまでもないときは、本文を書かずにリアクションだけで返してもいい"
    "（そのときは何も書かずにこのツールだけを呼ぶ）。"
    f"使える絵文字: {_PALETTE_TEXT}"
)

REACT_TOOLS_HINT: str = f"""\
### 相手の発言にリアクションを付ける (react)
相手のいちばん新しい発言に、絵文字を1つ付けられます（{_PALETTE_TEXT}）。
- 言葉で返すまでもないときは、`react` を呼んで本文には `[no_reply]` とだけ書けば、それが返事になります。言葉と一緒に付けてもかまいません。
- 付け直すと前のリアクションと置き換わります。
- 相手もあなたの発言に絵文字を付けることがあります。それに返事をするかどうかも、あなたの自由です。\
"""


class Reactor:
    """react の実書き込みを担うクラス。記録（tool_call_events）は ToolExecutor.execute() が集約する。"""

    def __init__(
        self,
        character_id: str,
        session_id: str | None,
        sqlite_store,
        default_origin: str = "real",
    ) -> None:
        self.character_id = character_id
        self.session_id = session_id
        self.sqlite_store = sqlite_store
        self.default_origin = default_origin

    def react(self, emoji: str) -> str:
        if self.sqlite_store is None:
            return "[react error: この文脈ではリアクションを付けられません]"
        if self.default_origin != "real" or not self.session_id:
            return "[react error: このツールは相手との1on1の会話の中でのみ使えます]"
        char = self.sqlite_store.get_character(self.character_id)
        if char is None:
            return "[react error: キャラクターが見つかりません]"
        if int(getattr(char, "face_to_face_mode", 0) or 0):
            return "[react error: 向かい合っているあいだは使えません]"
        normalized = normalize_emoji(emoji)
        if normalized is None:
            return f"[react error: {emoji!r} は使えません。次から選んでください: {_PALETTE_TEXT}]"

        target = self.sqlite_store.get_last_chat_message(self.session_id, role="user")
        if target is None:
            return "[react error: リアクションを付ける相手の発言がありません]"

        self.sqlite_store.set_reaction(
            session_id=self.session_id,
            message_id=target.id,
            reactor="character",
            emoji=normalized,
        )
        logger.info(
            "react 執行 char=%s session=%s message=%s emoji=%s",
            self.character_id, self.session_id, target.id, normalized,
        )
        return f"相手の発言に {normalized} を付けた。"
