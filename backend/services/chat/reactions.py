"""メッセージへのリアクション — パレット・配達注釈・会話履歴への注記。

docs/spec/message_reactions.md。API・配達・react ツール・履歴整形・Chronicle が
共通で使う定義をここに集める（パレットの二重定義を作らない）。
"""

# 固定パレット。ハートは異体字セレクタ付き（U+2764 U+FE0F）で持つ — 単体の U+2764 は
# 環境によって白黒の記号で表示されるため。フロントは API からこの並びを受け取る。
REACTION_PALETTE: tuple[str, ...] = ("👍", "😁", "😭", "😡", "❤️", "😲", "🎉", "👀", "🤔")

# 最後にユーザがリアクションを付けてから、単独で届ける（問い合わせる）までの待ち時間。
# この間にユーザがメッセージを送れば、送信のターンに併合して1回で届く
# （「とりあえずバッジを付けてから返事を書く」で、はるの返事と行き違わないように）。
REACTION_SETTLE_SECONDS = 120

# 配達注釈に引用する発言の長さ（文字数）
_QUOTE_MAX_CHARS = 40

_FALLBACK_USER_LABEL = "相手"


def normalize_emoji(raw: str) -> str | None:
    """パレットの絵文字に正規化する。パレット外なら None。

    ハートは異体字セレクタの有無を吸収する（モデルが U+2764 単体で書くことがあるため）。
    """
    text = (raw or "").strip()
    if text in REACTION_PALETTE:
        return text
    if text == "❤":
        return "❤️"
    return None


def resolve_user_label(char, sqlite) -> str:
    """相手（ユーザ）の呼称。キャラ別 user_label > 設定の user_name > 「相手」。"""
    label = (getattr(char, "user_label", "") or "").strip() if char is not None else ""
    if not label and sqlite is not None:
        label = (sqlite.get_setting("user_name", "") or "").strip()
    return label or _FALLBACK_USER_LABEL


def _quote(content: str) -> str:
    text = " ".join((content or "").split())
    if len(text) > _QUOTE_MAX_CHARS:
        text = text[:_QUOTE_MAX_CHARS] + "…"
    return text


# 単独配達のターンで「言葉を返さない」を表す本文。これだけの本文は保存しない。
# 書き方を決めておかないと、モデルは返さなかったこと自体を本文に書く（例: "No reply."）。
NO_REPLY_MARKER = "[no_reply]"


def is_no_reply(text: str) -> bool:
    return (text or "").strip() == NO_REPLY_MARKER


def build_reaction_delivery_annotation(
    reactions: list, messages_by_id: dict, user_label: str, *, standalone: bool = False
) -> str:
    """届けるユーザのリアクションを、キャラ本人へ伝える注釈文に組む。

    返事を書く癖を抑えるため、返さない選択肢を明示する（確率の指示は書かない）。
    standalone=True（それだけを知らせる単独配達のターン）では、言葉を返さないときの
    本文 ``NO_REPLY_MARKER`` も添える。送信に併合するターンは返事を書く前提なので添えない。
    対象の発言が消えているリアクションは載せない。載せるものが無ければ空文字列。
    """
    lines = []
    for r in reactions:
        msg = messages_by_id.get(r.message_id)
        if msg is None:
            continue
        lines.append(
            f"- {user_label}が、あなたの「{_quote(msg.content)}」に {r.emoji} を付けた"
        )
    if not lines:
        return ""
    return (
        "【リアクション】\n"
        + "\n".join(lines)
        + "\n返事はしてもいいし、しなくてもいい。リアクションを返すだけでも、何もしなくてもいい。"
        + (f"\n言葉を返さないなら、本文には {NO_REPLY_MARKER} とだけ書く。" if standalone else "")
    )


def reaction_markers_by_message(reactions: list, user_label: str) -> dict[str, str]:
    """会話履歴・Chronicle で発言の末尾に添える注記を、message_id ごとに組む。

    キャラ本人の視点で書く（ユーザの発言に付けたのは「あなた」）。
    """
    markers: dict[str, list[str]] = {}
    for r in reactions:
        who = "あなた" if r.reactor == "character" else user_label
        markers.setdefault(r.message_id, []).append(f"（{who}が {r.emoji} を付けた）")
    return {mid: " ".join(parts) for mid, parts in markers.items()}
