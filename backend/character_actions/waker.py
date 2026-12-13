"""Waker — wake_up ツール（対面中に眠っている本人が目を覚ます）の実装。

寝ているところへ対面で行き、起こす（docs/spec/schedule.md「寝ているところを対面で起こす」）:
    - 就寝中に対面が始まると、本人は眠ったまま話しかけられる。眠り続けるか目を覚ますかは
      通常の 1on1 ターンの中で本人が決め、目を覚ますときだけこのツールを呼ぶ。
    - 判断の基準は「頼みに応えるか」ではなく「この場面で目を覚ますのが自然か」。
      その旨はターン注釈（request_builder の {block_sleep}）で伝える。
    - 呼ぶと眠りマーカーが外れ、そこから対面の聖域（OnTime 強制）が効く。
    - 1on1・対面中・眠っている間だけ露出する（context_tools.py が出し分ける）。
"""

import logging

logger = logging.getLogger(__name__)

# --- ツール呼び出し方式: パラメータスキーマ ---
# 引数は任意の1つだけ（空 properties を嫌うプロバイダーがあるため、記録用の欄を置く）
WAKE_UP_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "feeling": {
            "type": "string",
            "description": "目覚めたときの感じ（ぼんやり・びっくり・不機嫌など。任意。記録に残る）。",
        },
    },
    "required": [],
}

# --- ツール呼び出し方式: ツール説明文 ---
WAKE_UP_TOOL_DESCRIPTION: str = (
    "眠りから目を覚ます。いま、あなたは眠っていて、そばで誰かが話しかけたり揺すったり"
    "している。この場面で、あなたが目を覚ますのが自然だと感じたときだけ呼ぶ。"
    "呼ばなければ眠ったまま。"
)

# --- システムプロンプト向けの使い方ヒント（context_tools.py が文脈に応じて注入）---
WAKE_UP_TOOLS_HINT: str = """\
### 目を覚ます (wake_up)
いま、あなたは眠っています。目を覚ますなら `wake_up` を呼んでください。呼ばない限り、あなたは眠ったままです。
- 起きるかどうかは、頼まれたから応えるのではなく、この場面であなたが目を覚ますのが自然かどうかで決めてください。
- 眠り続けるなら、寝息・寝言・寝返りくらいの反応で十分です。\
"""

# 起きたターンにツール結果として返す寝起きの手助け（起きた直後のターンの注釈と同じ趣旨）
WAKE_UP_RESULT: str = (
    "目を覚ました。寝ているところを起こされたばかりです。"
    "寝ぼけたり、不機嫌になったり、混乱したり、声がうまく出なかったりするのも、"
    "ごく自然な反応です。ここからは起きて、同じ空間に居合わせている時間として続く。"
)


class Waker:
    """wake_up の実書き込みを担うクラス（眠りマーカーを外し、起床マーカーを立てる）。

    記録（tool_call_events）は ToolExecutor.execute() で集約管理される。
    """

    def __init__(self, character_id: str, session_id: str | None, sqlite_store) -> None:
        self.character_id = character_id
        self.session_id = session_id
        self.sqlite_store = sqlite_store

    def wake_up(self, feeling: str = "") -> str:
        """目を覚ます（呼ばれたら必ず執行される）。眠っていなければその旨を返す。"""
        # gate パッケージは executor 経由で character_actions を読むため遅延 import（循環回避）
        from backend.services.gate.face_to_face_sleep import (
            asleep_in_face_to_face,
            mark_woken,
        )

        if self.sqlite_store is None:
            return "[wake_up error: この文脈では目を覚ます処理を執行できません]"
        char = self.sqlite_store.get_character(self.character_id)
        if char is None:
            return "[wake_up error: キャラクターが見つかりません]"
        if asleep_in_face_to_face(char, self.sqlite_store) is None:
            return "いまは眠っていません（もう起きています）。"

        mark_woken(self.sqlite_store, self.character_id, self.session_id)
        logger.info(
            "wake_up 執行 char=%s session=%s feeling=%.50s",
            self.character_id, self.session_id, feeling,
        )
        return WAKE_UP_RESULT
