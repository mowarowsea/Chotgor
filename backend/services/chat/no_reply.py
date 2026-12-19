"""言葉を返さない `[no_reply]` の判定（全モード共通）。

docs/spec/character_resident_rules.md §7.14。本文がこれだけ（または空）の応答は発言として残さない。
書き方を決めておかないと、モデルは返さなかったこと自体を本文に書く（例: "No reply."）。
1on1（通常の送信・単独配達）とうつつ／シナリオの PC 発言が、この判定を共有する。
"""

NO_REPLY_MARKER = "[no_reply]"

NO_REPLY_TAG_GUIDE: str = f"""\
### 言葉を返さないとき
言葉を返さないと決めたときは、本文に `{NO_REPLY_MARKER}` とだけ書いてください。何も表示されず、発言としても残りません。"""


def is_no_reply(text: str) -> bool:
    return (text or "").strip() == NO_REPLY_MARKER


def is_silent(text: str) -> bool:
    """本文が空、または `[no_reply]` だけなら True（発言として残さない応答）。"""
    return not (text or "").strip() or is_no_reply(text)
