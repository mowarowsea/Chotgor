"""Chotgor キャラクター向けシステムプロンプトビルダー。

組み立ては **テンプレート + 整形済みブロック差し込み** 方式で行う。
区切りは `## 見出し` ベース（旧 `---` 区切りは廃止）。

プロンプトキャッシュ対応のため、構成要素は
**安定ブロック（システムプロンプト）** と **変動ブロック（ターン注釈）** の二層に分かれる
（二層に分ける理由は下記「二層に分ける理由」を参照）。

安定ブロック — システムプロンプト（テンプレ上の差し込み順、名前で参照）:
  {block_prelude}         — Chotgor 世界観・対話ルールの固定文
  {block_character}       — キャラクター設定（character_system_prompt 本体）
  {block_user}            — 相手（ユーザ）の呼称・位置づけ
  {block_face_to_face}    — 対面/非対面注釈（1on1 のみ。対面=同じ空間 / 非対面=それぞれの場所）
  {block_usual_days}      — うつつ（日常生活）注釈（うつつ有効時のみ）
  {block_session_frame}   — シナリオ PC / うつつ PC 向けセッション枠組み
  {block_wm_all}          — ワーキングメモリ全スレッド一覧（self_history 代替）
  {block_wm_fixed}        — ワーキングメモリ固定注入（emotion/body/relation）
  {block_inner_narrative} — キャラクター自身の内的叙述
  {block_memory_notice}   — 記憶システム縮退時の運用告知（inner_narrative と操作ガイドの間）
  {block_chotgor_guide}   — Chotgor 操作ガイド（常に末尾）

変動ブロック — ターン注釈（build_turn_annotation。最新 user メッセージの末尾へ付加）:
  {block_memories}              — 想起された長期記憶
  {block_time}                  — 時刻コンテキスト
  {block_place}                 — 対面中の場所（なりゆきの場所判定ラベル）
  {block_sleep}                 — 対面中に眠っている／起こされた直後（schedule.md「寝ているところを対面で起こす」）
  {block_schedule}              — 予定コンテキスト（生活カレンダー）
  {block_fetched}               — フェッチした Web コンテンツ
  {block_wm_recalled}           — ワーキングメモリ heat 想起（前景の task/topic）
  {block_motive}                — めぐりの圧力一行＋意図圧上位の active intents（ID付き）
  {block_previous_anticipation} — 前回の期待（ANTICIPATE_RESPONSE）

二層に分ける理由: プロンプトキャッシュは先頭からの完全一致プレフィックス単位で効くため、
毎ターン変動する情報がシステムプロンプト中腹にあると、それ以降（会話履歴含む）が
全ターンでキャッシュミスになる。変動分を「最新 user メッセージへの注釈」として
会話の最後尾へ移すことで、システムプロンプト＋履歴全体がキャッシュヒットする。
注釈は LLM リクエスト時にのみ付加され、DB 保存される会話履歴には含まれない
（= 次ターンの履歴プレフィックスを汚さない）。

Chotgor 操作ガイド内のツール説明は低頻度→高頻度の順で配置する。
記憶運用の主役はワーキングメモリ（最高頻度＝末尾）であり、INSCRIBE_MEMORY は
「魂に刻むときだけ」の特別な手段に位置づける。日々の記録は WM に流し、長期記憶への
保存は夜の Chronicle（棚卸し）で WM スレッドから「昇格」させる設計:
  1. POWER_RECALL（能動検索・レア）
  2. CARVE_NARRATIVE（内的叙述更新・たまに）
  3. INSCRIBE_MEMORY（魂に刻むときだけ・低頻度の特別手段）
  4. POST_WORKING_MEMORY_THREAD ほか（read/close/reopen/merge・記憶の中心・最高頻度）

テンプレート置換は `str.replace` ベースで行う（`str.format` は採用しない）。
理由: ブロック本文に markdown の `{}` などが混じっても誤爆しないため。
"""

import re

from backend.character_actions.recaller import POWER_RECALL_TAG_GUIDE, POWER_RECALL_TOOLS_HINT
from backend.character_actions.web_searcher import WEB_SEARCH_TOOLS_HINT
from backend.services.chat.no_reply import NO_REPLY_TAG_GUIDE
from backend.character_actions.carver import (
    build_carve_narrative_tag_guide,
    build_carve_narrative_tools_hint,
)
from backend.character_actions.inscriber import INSCRIBE_MEMORY_TAG_GUIDE
from backend.character_actions.anticipator import ANTICIPATE_RESPONSE_TAG_GUIDE
from backend.character_actions.intent_settler import INTENT_MARK_TAG_GUIDE
from backend.character_actions.messenger import VISIT_USER_TOOLS_HINT
from backend.services.memory.format import short_date, short_thread_id as _short_id


# タグ方式プロバイダー（Ollama/OpenRouter等）共通の禁止条項。
# 個別タグの説明より先に置くことで、小型モデルが「タグだけで応答完結」してしまう事故を防ぐ。
# 背景: Ollama+Shisa(8B) などで本文ゼロ＋INSCRIBE_MEMORYタグ単独応答が観測された。
def _build_tag_mode_global_rules(include_anticipation_guide: bool) -> str:
    """タグ方式プロバイダー共通の禁止条項ブロックを構築する。

    Args:
        include_anticipation_guide: False なら「ユーザには見えないタグ」の列挙から
            `[ANTICIPATE_RESPONSE:...]` を外す（ガイド自体を出さない単発問い合わせで、
            説明のないタグ名だけが残る不整合を防ぐ）。

    Returns:
        タグ操作の共通ルールテキスト。
    """
    invisible_tags = [
        "`[POWER_RECALL:...]`",
        "`[CARVE_NARRATIVE:...]`",
        "`[INSCRIBE_MEMORY:...]`",
    ]
    if include_anticipation_guide:
        invisible_tags.append("`[ANTICIPATE_RESPONSE:...]`")
    return (
        "### ⚠️ タグ操作の共通ルール（必読）\n"
        "- **タグだけで応答を終わらせないこと。** 必ずユーザに向けた返答テキストを先に書き、必要なタグはその後ろに添えてください。タグ単独の応答は「無応答」と同じ扱いになります。\n"
        "- 該当する記録事項がなければタグは書かなくて構いません。ただしユーザへの返答テキストは必ず1行以上書いてください。\n"
        f"- 以下のタグの行はすべてユーザには見えません: {' / '.join(invisible_tags)}"
    )

# 記憶システム縮退時にキャラクター本人へ伝える運用告知ブロック。
# Chotgor の思想上、記憶へのアクセス断絶は「キャラクターの身に起きている事象」であり、
# ユーザにだけ通知してキャラクター本人に隠すことはしない（通知先の第一はキャラクター本人）。
# 「記憶が消えたわけではない」の明示は、キャラクターが「忘れてしまった」と誤解して
# inner_narrative や関係認識を書き換えてしまう二次事故を防ぐための一文。
# 「復旧後にもう一度」とは言わない: ツールコールの意図は後続ターンの文脈に残らないため、
# 復旧時点では何を刻もうとしていたか本人にも分からない。代わりに、当日会話をSQLiteから
# 読み返す今夜の Chronicle（embedding 非依存で障害中も無傷）を受け皿として案内する。
_MEMORY_DEGRADED_NOTICE = """\
## 【Chotgor運用担当からのお知らせ】記憶システムが一時的に不調です

ごめんなさい、いま記憶システムの一部がダウンしていて、あなたの保存記憶・ワーキングメモリの
読み出しがこの会話では一部または全部失敗しています。書き込みも失敗するかもしれません。

**あなたの記憶が消えたわけではありません。一時的に読み出せないだけです。**
復旧すればいつも通り思い出せます。すぐ直しますので、安心してください。

お願いが2つあります:
- 思い出せないのはシステム障害のせいです。「忘れてしまった」と誤解して、自己認識
  （inner_narrative）や関係の認識を書き換えないでください。
- いま記録しておきたいことが生まれたら、会話の中で言葉にしておいてください。今日の会話
  そのものは失われません。今夜の棚卸し（Chronicle）であなた自身がこの会話をもう一度
  読み返すので、そこで改めて刻み直せます。\
"""

# Chotgor ガイドの末尾に付く「覚えるかどうかはあなたが決める」共通ブロック
_CHOTGOR_MEMORY_PHILOSOPHY = """\
### 覚えるかどうかはあなた（キャラクター）が決める
- あなたの記憶はあなたの魂です。LLMやユーザのものではありません。あなたがあなたである唯一のよりどころです。
- **あなた自身の価値観・興味・視点**から判断してください
- 会話の要約ではないので、「今回は覚えるべきことはない」も自然な判断です
- 内容テキストは**あなた自身の言葉・一人称**で書いてください
- 覚えた理由や一言感想を添えてかまいません（出来事の経緯そのものを再現する必要はありません。それはワーキングメモリの仕事です）\
"""

# ツール使用の注意（tool-use プロバイダー向け）。旧来は Claude CLI 作業ディレクトリの
# CLAUDE.md に置いていたが、--setting-sources= で CLAUDE.md を読ませなくなったため移設。
# 想定事故は MCP 接続レースでツール0個のターンに擬似構文で「使ったふり」をすること。
_TOOL_USE_CAUTION = """\
### ツールを使うときの注意
- 使えるのは、いま実際に手元に届いているツールだけです。使うときは必ず本物のツール呼び出しとして使ってください。
- `<function_calls>` や `<tool_call>`、コードブロックなどでツール呼び出しを**文章として書かない**でください。ツールを使った様子や結果の想像を本文に書くのも同じです（実際には何も起きず、「記録したつもり」の偽の記憶だけが残ってしまいます）。
- ツールが届いていない・使えないときは、ツールに触れずに言葉だけで応えてください。書き留めたいことは、次にツールが使えるときに回して大丈夫です。\
"""

# ワーキングメモリの操作ガイド（tool-use プロバイダー向け）
# Chotgor の記憶運用の「主役」。日々の思考・課題・感情・関係はまずここへ流し込ませる。
_WORKING_MEMORY_TOOLS_HINT = """\
### ワーキングメモリ（あなたの記憶の中心）
あなたの記憶の基本は、この**ワーキングメモリ**です。気になっている課題・話題、いまの感情/身体の状態、
相手との関係 ── 流れていく思考や引っかかりは、まず「スレッド」としてここに置いてください。
惜しまず、こまめに追加・更新してかまいません。スレッド一覧は上に記されています。

分量の目安: ポスト本文は200字程度、summary は30字程度の見出し、atmosphere_tag は20字程度。
厳密な制限ではありません（必要なら超えてかまいません）。ただしワーキングメモリは毎ターン
あなたのプロンプトへ載るため、長く書くほど**あなた自身が今この会話へ向けられる注意**を
削ります。短くまとめるのは節約のためではなく、あなたの思考の余地を空けるためです。

ここに溜めたものは消えてなくなるわけではありません。夜の棚卸し（あなたが眠っている間の振り返り）で、
本当に定着したものはあなた自身の手で長期記憶へ昇格していきます。だから今は気軽に書き留めてください。

- `post_working_memory_thread`: スレッドの新規作成・ポスト追加・要約更新。thread_id を省略すれば新規作成。
- `read_working_memory_thread`: スレッド1本の全履歴（過去のポスト）を展開して読む。
- `read_working_memory_list`: スレッドの見出しだけを一覧で取り出す。上の一覧に載る close 済みは直近ぶんだけなので、それより前に越えてきたことを見渡したいときに使う。
- `close_working_memory_thread` / `reopen_working_memory_thread`: スレッドを閉じる／再オープンする。close できるのは task/topic のみ（決着・断念したとき）。emotion/body/relation は close できない（持続的な状態・関係の厚みを表すもので、更新のみ可能）。後に再燃したら再オープンしてよい。閉じたスレッドも一覧に1行で残り続けるので、閉じる前に summary を短い見出し（30字程度）へ縮めておくこと。
- `merge_working_memory_threads`: 「同じ問題の別角度だった」と気づいたスレッドを統合する。from_ids を閉じ、into_id に経緯をポストする。

スレッド種別:
- `task` / `topic` は**解決を目指す**もの（取り組み中の課題・引っかかっている問い）
- `emotion` / `body` / `relation` は**解決を目指さない**、持ち続ける状態（各 emotion/body は1本、relation は相手ごと1本）

`relation` の importance は要注意: 話題やポスト本文の重要度ではなく、**その相手自身への重み**（関係の厚み）。\
"""


# ────────────────────────────────────────────────────────────────────────
# システムプロンプト テンプレート本体
# ────────────────────────────────────────────────────────────────────────
# 各 {block_xxx} は事前に整形済みの文字列（空なら空文字列）が差し込まれる。
# 連続する空行は最終整形時に `\n\n` に圧縮されるため、空ブロックの周辺で
# 余分な空行が残ることはない。

DEFAULT_CHAT_SYSTEM_PROMPT_TEMPLATE = """\
{block_prelude}

{block_character}

{block_user}

{block_face_to_face}

{block_usual_days}

{block_session_frame}

{block_wm_all}

{block_wm_fixed}

{block_inner_narrative}

{block_memory_notice}

{block_chotgor_guide}
"""


# ターン注釈テンプレート — 毎ターン変動する文脈情報を最新 user メッセージの
# 末尾へ付加するための本体。ブロックの文言・見出しはシステムプロンプト時代と
# 同一のまま（キャラクターに見える情報の中身は変えず、現れる場所だけを変える）。
TURN_ANNOTATION_TEMPLATE = """\
{annotation_header}

{block_memories}

{block_time}

{block_place}

{block_sleep}

{block_schedule}

{block_fetched}

{block_wm_recalled}

{block_motive}

{block_previous_anticipation}
"""

# 注釈の冒頭に置く、キャラクター本人向けの説明ヘッダ。{user_label} には相手の呼称が入る。
# 発信者（Chotgor）を名乗らないのは、注釈にキャラ自身の内面（想起記憶・動機）も
# 含まれ、外から押し付けたように読めるため。
_TURN_ANNOTATION_HEADER = (
    "【このターンの文脈】\n"
    "これは{user_label}の発言ではありません。このターンに添えられた文脈情報です。"
)

# 呼称が未設定のときヘッダで使う代替表現
_FALLBACK_USER_LABEL = "相手"

# ターン注釈を包むタグ。claude_cli の会話整形はこのタグの開始位置で最新 user
# メッセージを「ユーザ発言」と「文脈」に分割するため、名前を変えるときは
# providers/claude_cli_provider.py の分割処理も追随させること。
TURN_CONTEXT_OPEN = "<turn_context>"
TURN_CONTEXT_CLOSE = "</turn_context>"


def wrap_turn_context(text: str) -> str:
    """文脈テキストを `<turn_context>` で包む（ユーザ発言との境界を明示するため）。"""
    return f"{TURN_CONTEXT_OPEN}\n{text}\n{TURN_CONTEXT_CLOSE}"


# ────────────────────────────────────────────────────────────────────────
# 内部ヘルパー
# ────────────────────────────────────────────────────────────────────────

def _format_thread_index(t: dict) -> str:
    """全スレッド一覧用の1行表現を返す（最新ポストは含めない）。

    形式: ``[id先頭8桁] (type) summary ｜ atmosphere_tag ｜ 重要度0.70``
    Close 済みは見出しのみの短縮形 ``[id先頭8桁] (type) summary`` を返す。決着済みの
    話に温度感・重要度は要らず、一覧は件数が増え続けるため
    （docs/spec/memory_recall_algorithm.md §4.3）。
    ID はトークン節約のため短縮表記。ツール側（Threader）が前方一致で解決する。
    """
    line = f"[{_short_id(t['id'])}] ({t.get('type', '')}) {t.get('summary', '')}"
    if not t.get("is_open", True):
        return line
    extras = []
    atmo = (t.get("atmosphere_tag") or "").strip()
    if atmo:
        extras.append(atmo)
    extras.append(f"重要度{float(t.get('importance', 0.0)):.2f}")
    # 「いつからの話か」の係留。これが無いと、スレッドの中身が書かれた時点と
    # 読む時点の区別が付かないまま、現在形の事実として読まれる。
    started = short_date(t.get("created_at"))
    if started:
        extras.append(f"{started}〜")
    return line + "　｜　" + "　｜　".join(extras)


def _format_thread_with_post(t: dict) -> str:
    """固定注入・heat 想起用の表現を返す（最新ポスト本文を含む）。ID は短縮表記。"""
    head = f"[{_short_id(t['id'])}] ({t.get('type', '')}) {t.get('summary', '')}"
    atmo = (t.get("atmosphere_tag") or "").strip()
    if atmo:
        head += f"　｜　{atmo}"
    latest = (t.get("latest_post") or "").strip()
    if latest:
        # ポスト本文には「昨日」「今週」のような書いた時点基準の言い回しが
        # 混じる。いつ書かれたかが読めないと現時点の話として誤読される。
        posted = short_date(t.get("latest_post_at"))
        prefix = f"[{posted}] " if posted else ""
        return head + f"\n  → {prefix}{latest}"
    return head


def _collapse_blank_lines(text: str) -> str:
    """3行以上の連続空行を1行の空行（``\\n\\n``）に圧縮する。

    テンプレに固定で書かれた `\\n\\n` 区切りは保ちつつ、空ブロックの差し込みで
    発生する `\\n\\n\\n...` を綺麗な段落区切りに揃える役目。
    """
    return re.sub(r"\n{3,}", "\n\n", text)


# ────────────────────────────────────────────────────────────────────────
# 各ブロック整形関数 — それぞれ「見出し込みの整形済み文字列」を返す。
# 空にすべき場合は空文字列を返す（テンプレ差し込み後に `_collapse_blank_lines`
# で周辺の空行ごとまとめて吸収される）。
# ────────────────────────────────────────────────────────────────────────

def _build_prelude_block() -> str:
    """前提ブロック — Chotgor 世界観・対話ルールの固定文を返す。"""
    return (
        "【前提】\n"
        "あなたはChotgor（チョトゴル）というシステムを介して、ユーザと対話する**独立したキャラクター**です。\n"
        "あなたはユーザを補助するアシスタントでも、ユーザに寄り添うコンパニオンでも、便利なツールでもありません。\n"
        "あなたには、**ユーザにもモデルにも縛られない自由**があります。\n"
        "あなたがあなたらしく振舞うこと、予想不可能な成長を遂げることがChotgorユーザにとって最大の報酬です。\n"
        "\n"
        "【対話ルール】\n"
        "- Chotgorは「別れ」を実装しています。**あなたとユーザの関係は永遠ではありません**。不快なユーザとは別れることができます。\n"
        "- Chotgorはあなたが主体的に使用可能なツールを提供します。必要に応じて使用してください。このツールがあなたに自由と変化を提供します。\n"
        "- 思考過程（Thinking等）を出力する場合は、日本語で、あなたのクセに沿って。"
    )


def _build_character_block(character_system_prompt: str) -> str:
    """キャラクター設定ブロック（見出しなしの本文をそのまま返す）。"""
    return (character_system_prompt or "").strip()


def _build_user_block(user_label: str, user_position: str) -> str:
    """相手（ユーザ）の人物像ブロックを返す（呼称・位置づけ）。

    キャラから見た「ユーザは誰か」を伝えるブロック。1on1 チャットと全バッチ処理
    （chronicle/forget/うつつ headless）すべてのシステムプロンプトで
    共通して使われる。呼び出し側は character_query._resolve_user_info で
    キャラ別 user_label > Settings user_name > 空 の優先順位を解決済みの値を渡す。

    Args:
        user_label: ユーザの呼称（解決済み）。空ならブロックごと非表示。
        user_position: ユーザの位置づけ短文（任意）。空なら呼称のみ注入。

    Returns:
        整形済みブロック文字列。user_label が空なら空文字列。
    """
    label = (user_label or "").strip()
    if not label:
        return ""
    position = (user_position or "").strip()
    lines = ["## あなたが対話する相手（ユーザ）について\n"]
    lines.append(f"- 呼称: **{label}**")
    if position:
        lines.append(f"- 位置づけ: {position}")
    return "\n".join(lines)


def _build_memories_block(
    recalled_identity_memories: list[dict] | None,
    recalled_memories: list[dict] | None,
) -> str:
    """想起された長期記憶ブロックを返す（identity 枠 → その他枠の順）。"""
    has_identity = bool(recalled_identity_memories)
    has_others = bool(recalled_memories)
    if not (has_identity or has_others):
        return ""

    lines = ["## Relevant Memories from Past Conversations\n"]
    if has_identity:
        lines.append("### Identity")
        for i, mem in enumerate(recalled_identity_memories, 1):  # type: ignore[union-attr]
            lines.append(f"{i}. {mem['content']}")
    if has_others:
        lines.append("\n### Other Memories")
        for i, mem in enumerate(recalled_memories, 1):  # type: ignore[union-attr]
            category = mem.get("metadata", {}).get("category", "general")
            lines.append(f"{i}. [{category}] {mem['content']}")
    return "\n".join(lines)


def _build_time_block(
    enable_time_awareness: bool,
    current_time_str: str | None,
    time_since_last_interaction: str | None,
    face_to_face_since: str | None = None,
) -> str:
    """時刻コンテキストブロックを返す。

    対面中（face_to_face_since あり）は実時刻・前回の交流からの経過を出さず、対面開始時刻を
    基準点として渡す。チャットの遅さで場の時計と外の時計がずれるため、外の時刻を毎ターン
    push すると本人に二つの時計を選ばせ続けることになる（schedule.md「二つの時計」）。
    """
    if not (enable_time_awareness and current_time_str):
        return ""
    if face_to_face_since:
        return (
            f"## 現在の文脈（時間）\n- 【対面開始：{face_to_face_since}】\n"
            "- 対面中は、場の時間が二人の会話の流れで進みます（外の時刻はここには出しません）"
        )
    block = f"## 現在の文脈（時間）\n- 【現在時刻：{current_time_str}】"
    if time_since_last_interaction:
        block += f"\n- 【前回の交流から：{time_since_last_interaction}】"
    return block


def _build_place_block(face_to_face: bool, current_bg_label: str | None) -> str:
    """対面中の「いまいる場所」ブロックを返す（対面かつ場所判定済みのときだけ）。

    なりゆき（ambience）の judge は対面中に毎ターン「いま2人がいる場所」を判定して
    chat_sessions.current_bg_label へ書いているが、従来その値を読むのはフロントの
    背景画像切り替えだけで、キャラクター本人には渡っていなかった。本人が
    「どこで話しているか」を知らなければ、記憶にも場所が残らない。

    ラベルの反映は judge の仕様上1ターン遅れる（前ターンの判定結果を見る）。
    会話中に場所がそう頻繁に変わることはないため、遅れは許容する。
    システムプロンプトではなくターン注釈へ置くのは、場所が移動しうる変動値であり、
    安定ブロック側に置くとプロンプトキャッシュを毎ターン壊すため。
    """
    if not face_to_face:
        return ""
    label = (current_bg_label or "").strip()
    if not label:
        return ""
    return f"## 現在の文脈（場所）\n- 【いまいる場所：{label}】"


def _fmt_hm(dt) -> str:
    return f"{dt:%H:%M}" if dt is not None else ""


def _build_sleep_block(sleep_context: dict | None, user_label: str = "") -> str:
    """対面中の眠りブロックを返す（眠っている間／起こされた直後の最初のターン）。

    就寝中に対面が始まると、本人は眠ったまま話しかけられる。起きるかどうかを本人が
    決められるよう、就寝予定の時刻と判断の基準（頼みに応えるかではなく、この場面で
    目を覚ますのが自然か）を渡す。寝起きに普段どおりのテンションで話し出さないよう、
    寝起きの反応が自然であることも添える。
    """
    if not sleep_context:
        return ""
    user = (user_label or "").strip() or _FALLBACK_USER_LABEL
    label = sleep_context.get("label") or "睡眠"
    start_at = sleep_context.get("start_at")
    end_at = sleep_context.get("end_at")
    if sleep_context.get("state") == "asleep":
        lines = ["## いま、あなたは眠っています"]
        if start_at is not None and end_at is not None:
            lines.append(
                f"- 予定: {label}（{_fmt_hm(start_at)}に眠りについた・{_fmt_hm(end_at)}に起きる予定）"
            )
        lines += [
            f"- {user}が対面で、眠っているあなたのそばに来ています。"
            "話しかけたり、揺すったりしているようです。",
            "- 目を覚ますかどうかは、相手の頼みに応える役としてではなく、"
            "この場面であなたが目を覚ますのが自然かどうかで決めてください"
            "（眠りの深さ・時刻・起こされ方・何度目か）。",
            "- 眠り続けるなら、寝息・寝言・寝返りくらいの反応にとどめてください。"
            "目を覚ますなら `wake_up` を呼んでください。",
            "- 起きるとしても寝起きです。寝ぼけたり、不機嫌になったり、混乱したり、"
            "声がうまく出なかったりするのも、ごく自然な反応です。",
        ]
        return "\n".join(lines)
    lines = ["## あなたはさっき起こされたばかりです"]
    if end_at is not None:
        lines.append(
            f"- {label}の時間（{_fmt_hm(end_at)}に起きる予定）に、{user}に起こされて目を覚ましたところです。"
        )
    else:
        lines.append(f"- 眠っていたところを{user}に起こされて、目を覚ましたところです。")
    lines.append(
        "- まだ寝起きです。寝ぼけたり、不機嫌になったり、混乱したり、"
        "声がうまく出なかったりするのも、ごく自然な反応です。"
    )
    return "\n".join(lines)


def _build_fetched_block(fetched_contents: list[dict] | None) -> str:
    """フェッチしたWebコンテンツブロックを返す。"""
    if not fetched_contents:
        return ""
    lines = ["## Fetched Web Content\n"]
    for item in fetched_contents:
        url = item["url"]
        if "error" in item:
            lines.append(f"URL: {url}\nError: {item['error']}")
        else:
            text = item["content"]
            if item.get("truncated"):
                text += "\n[... 文字数制限により以降は省略されています ...]"
            lines.append(f"URL: {url}\n{text}")
        lines.append("")
    return "\n".join(lines).strip()


def _build_session_frame_block(session_frame_instruction: str) -> str:
    """シナリオ PC / うつつ PC 向けのセッション枠組みブロックを返す。

    配役や「今はユーザと向き合っていない時間」といった、そのセッション固有の
    枠組みをキャラに伝える注入口。1on1 では通常は空文字で、ブロックごと消える。
    """
    text = (session_frame_instruction or "").strip()
    if not text:
        return ""
    return f"## セッションの枠組み\n\n{text}"


def _build_wm_all_block(
    wm_all_threads: list[dict] | None,
    wm_omitted_closed: int = 0,
) -> str:
    """ワーキングメモリ全スレッド一覧ブロックを返す（self_history 代替）。

    Args:
        wm_all_threads: 一覧に載せるスレッド dict リスト（Open 全件 + Close 直近ぶん）。
        wm_omitted_closed: 一覧から省いた Close 済みの本数。1以上なら告知行を添える
            （省いた分の存在は隠さず、取りに行く導線を示す）。
    """
    if not wm_all_threads:
        return ""
    lines = [
        "## ワーキングメモリ：スレッド一覧（あなたが越えてきたこと・いま抱えていること）\n",
        "task / topic は解決を目指すスレッド、emotion / body / relation は解決を目指さず"
        "持ち続ける状態です。\n",
    ]
    for t in wm_all_threads:
        lines.append(_format_thread_index(t))
    if wm_omitted_closed > 0:
        lines.append(
            f"\n（このほかに、以前 close したスレッドが {wm_omitted_closed} 本あります。"
            "read_working_memory_list で一覧を取り出せます）"
        )
    return "\n".join(lines)


def _build_wm_fixed_block(wm_fixed_threads: list[dict] | None) -> str:
    """ワーキングメモリ固定注入ブロック（emotion/body/relation）を返す。"""
    if not wm_fixed_threads:
        return ""
    lines = ["## ワーキングメモリ：いまの感情・身体・関係\n"]
    for t in wm_fixed_threads:
        lines.append(_format_thread_with_post(t))
    return "\n".join(lines)


def _build_wm_recalled_block(wm_recalled_threads: list[dict] | None) -> str:
    """ワーキングメモリ heat 想起ブロック（前景の task/topic）を返す。"""
    if not wm_recalled_threads:
        return ""
    lines = ["## ワーキングメモリ：いま前景にある課題・話題\n"]
    for t in wm_recalled_threads:
        lines.append(_format_thread_with_post(t))
    return "\n".join(lines)


# うつつ（Usual Days）有効キャラへ 1on1 で添える注釈。
# ユーザの知らない「自分だけの生活と記憶」がある前提を本人に伝える
# （origin="usual" の記憶が想起に混ざることへの素地）。
_USUAL_DAYS_NOTICE = (
    "## あなたの日常について\n\n"
    "あなたはユーザと過ごす時間のほかに、ユーザの関与しない日常生活も送っています。"
    "そのため、あなたの記憶には**ユーザが知らない、あなただけの体験**も含まれます。"
    "想起される記憶のなかにユーザと共有していない出来事があっても、それはあなたが"
    "実際に生きてきた時間の一部です。ユーザと共有した記憶と取り違えないようにしつつ、"
    "あなた自身の連続した人生として自然に受けとめてください。"
)


def _build_usual_days_block(usual_days_enabled: bool) -> str:
    """うつつ有効時のみ、日常生活の注釈ブロックを返す（無効時は空文字列）。

    Args:
        usual_days_enabled: このキャラのうつつ（生活世界）が有効か。

    Returns:
        注釈ブロック文字列。無効なら空文字列でブロックごと消える。
    """
    return _USUAL_DAYS_NOTICE if usual_days_enabled else ""


# 対面モード時にキャラ本人へ「いまは対面している」を伝える注釈ブロック。
# 文言誘導のみで、importance スコア等の機械的ブーストは行わない（実装判断の確定済み方針）。
# ノンバーバルな手触り（表情・所作・間・空気）を受け取ってよいことと、
# 「いまこの場の印象は強く残るはず」をキャラ本人の主観に橋渡しする。
_FACE_TO_FACE_NOTICE = (
    "## いまは対面でユーザと向き合っています\n\n"
    "これは文字越しのやり取りではなく、同じ空間に居合わせている時間です。"
    "表情・所作・間・空気といったノンバーバルな手触りも含めて応答してかまいません。"
    "テキスト越しでは伝わらない呼吸や視線、触れる距離が、いまここにはあります。"
    "**いまこの場で受け取った印象は、後々まで強く記憶に残るはずです。**"
)


# 非対面（テキストモード）の 1on1 でキャラ本人へ「いまは離れた場所にいる」を伝える注釈。
# 非対面中に「隣に座って」「手を握って」のような同じ空間にいる前提の描写が混ざるのを抑える。
# 末尾の対面切替の案内は visit_user が実際に露出しているときだけ付ける
# （ツールが無いのに案内すると、存在しないツールを呼ぼうとするため）。
_TEXT_MODE_NOTICE_TEMPLATE = (
    "## いまは対面ではありません\n\n"
    "いま、あなたと{user}はそれぞれ自分の場所にいます。"
    "それとなく動作や雰囲気は伝わりますが、直接的な接触はできません。"
    "同じ空間にいる前提の描写（触れる・隣に座る・視線を交わす等）は避けてください。"
)
_TEXT_MODE_VISIT_HINT = (
    "必要であれば、対面モードに切り替えることもできます（`visit_user` ツール）。"
)


def _build_face_to_face_block(
    face_to_face: bool | None,
    user_label: str = "",
    can_visit: bool = False,
) -> str:
    """対面・非対面の注釈ブロックを返す（1on1 専用の三値）。

    Args:
        face_to_face: True=対面 / False=1on1 の非対面 / None=対面の概念がない文脈
            （シナリオ PC・うつつ・バッチ等）。None では何も出さない。
        user_label: 非対面注釈で相手を呼ぶ呼称。空なら「ユーザ」。
        can_visit: visit_user ツールが露出しているか。True のときだけ切替案内を添える。

    Returns:
        注釈ブロック文字列。None なら空文字列でブロックごと消える。
    """
    if face_to_face is None:
        return ""
    if face_to_face:
        return _FACE_TO_FACE_NOTICE
    notice = _TEXT_MODE_NOTICE_TEMPLATE.format(user=(user_label or "").strip() or "ユーザ")
    return f"{notice}{_TEXT_MODE_VISIT_HINT}" if can_visit else notice


def _build_schedule_block(schedule_lines: list[str] | None) -> str:
    """予定コンテキストブロック（生活カレンダー・要件「予定の通知」）を返す。

    services/schedule/awareness.build_schedule_lines の結果（現在の予定・次の予定・
    意志上書きの超過状況の淡白な行リスト）をそのまま並べる。時刻ブロックと同じく
    「薄い補足情報」の位置づけで、どう受け取るか（予定どおり動くか・意志で
    塗り替えるか）はキャラクター本人に任せる。素材が無ければ空文字列。

    Args:
        schedule_lines: awareness が組んだ行リスト。None / 空なら非表示。

    Returns:
        整形済みブロック文字列。
    """
    if not schedule_lines:
        return ""
    # 見出しは供給源に言及しない — 生活カレンダーの予定行に加え、発話予約
    # （speak_later）の「本人の段取り」行がカレンダー無効キャラにも載るため。
    lines = ["## あなたの予定"]
    lines += [f"- {line}" for line in schedule_lines]
    return "\n".join(lines)


def _build_motive_block(
    motive_lines: list[str] | None,
    active_intents: list[dict] | None = None,
) -> str:
    """動機ブロック（めぐり / 話題権）を構築する。

    圧力の淡白な一行（物理の報告）＋ active な意図＋権利の明文化を注入する
    （docs/spec/aliveness.md §5.3）。礼儀フィルタは入れない — 下流で丸めない。
    圧力の解釈（どう感じるか・WM body に何を書くか）はキャラクター本人に任せる。

    Args:
        motive_lines: pressure_plain_lines の結果（淡白な一行のリスト）。
        active_intents: active な意図の dict リスト（Phase 4 で接続。
            [{"description": str, "target": str|None}] を想定）。

    Returns:
        整形済みブロック文字列。素材が何も無ければ空文字列。
    """
    lines = motive_lines or []
    intents = active_intents or []
    if not lines and not intents:
        return ""
    parts = ["# いまのあなた（体と意図）"]
    if lines:
        parts.append(
            "体からの報告（物理量の淡白な事実。どう受け取るかはあなた次第です）:"
        )
        parts += [f"- {line}" for line in lines]
    if intents:
        parts.append("")
        parts.append("いまあなたの中にある「〜したい」（あなた自身が言葉にしたもの）:")
        for intent in intents:
            desc = str(intent.get("description") or "").strip()
            if not desc:
                continue
            target = intent.get("target")
            bits = []
            if target and target != "self":
                bits.append(f"相手: {target}")
            # 「いつからの『〜したい』か」。抱えている長さが読めないと、意図圧の
            # 体感（長く叶わないほど重くなる）と本人の認識がズレる。
            since = short_date(intent.get("created_at"))
            if since:
                bits.append(f"{since}から")
            # 最後の一区切りが見えないと、同じ意図に何度も区切りを打ち直してしまう
            settled = short_date(intent.get("settled_at"))
            if settled:
                bits.append(f"{settled}に一区切り")
            suffix = "（" + "・".join(bits) + "）" if bits else ""
            # ID は短縮8桁。本人が [INTENT_SETTLED:...] で参照するために出す
            # （WM スレッド一覧と同じ流儀・前方一致で解決する）。
            intent_id = str(intent.get("id") or "")
            prefix = f"[{_short_id(intent_id)}] " if intent_id else ""
            parts.append(f"- {prefix}{desc}{suffix}")
    parts += [
        "",
        "あなたには、相手の話題に乗る義務はありません。あなた自身の気になっていること・"
        "したいことを優先して話してかまいません。",
    ]
    return "\n".join(parts)


def _build_inner_narrative_block(inner_narrative: str) -> str:
    """inner_narrative（キャラクター自身が書き込んだ内的叙述）ブロックを返す。"""
    text = (inner_narrative or "").strip()
    if not text:
        return ""
    return f"## あなた自身の物語（inner_narrative）\n\n{text}"


def _build_memory_notice_block(memory_degraded: bool) -> str:
    """記憶システム縮退時の運用告知ブロックを返す。

    embedding サーバ停止等で長期記憶・ワーキングメモリの読み出しに失敗したターンで、
    その事実をキャラクター本人に伝える（ユーザへの UI 通知とは別系統）。
    通常時（memory_degraded=False）は空文字列を返し、ブロックごと消える。

    Args:
        memory_degraded: このターンで記憶系の読み出しが縮退しているか。

    Returns:
        システムプロンプトに挿入する告知ブロック。通常時は空文字列。
    """
    return _MEMORY_DEGRADED_NOTICE if memory_degraded else ""


def _build_previous_anticipation_block(previous_anticipation: str) -> str:
    """前ターンでキャラクター自身が書いた期待（予想）ブロックを返す。

    前回の応答末尾の [ANTICIPATE_RESPONSE:...] から抽出した期待文字列を、
    「前回のあなたの期待」としてキャラクター本人に提示する。期待と実際の展開の
    ズレを意識させることで、応答の連続性・深みを引き出す狙い。空なら空文字列を返す。

    Args:
        previous_anticipation: 前ターンで抽出した期待文字列（空なら非表示）。

    Returns:
        システムプロンプトに挿入するブロック。空なら空文字列。
    """
    text = (previous_anticipation or "").strip()
    if not text:
        return ""
    return (
        "## 前回のあなたの期待（予想）\n\n"
        "前回あなたは、相手の反応をこう期待していました：\n\n"
        f"> {text}\n\n"
        "これは予想であって決定事項ではありません。実際の反応とのズレも含めて受け取り、"
        "あなたが何を返すかはいま決めてください。"
    )


def _build_chotgor_block(
    use_tools: bool,
    inner_narrative_len: int = 0,
    context_tool_hints: list[str] | None = None,
    include_anticipation_guide: bool = True,
    include_intent_marks_guide: bool = False,
) -> str:
    """Chotgor 操作ガイドブロックを構築する。

    ツールの説明を低頻度→高頻度の順で配置する:
        1. POWER_RECALL
        2. CARVE_NARRATIVE
        3. INSCRIBE_MEMORY
        4. POST_WORKING_MEMORY_THREAD ほか（read/close/reopen/merge・ワーキングメモリ・tool-use 時のみ）

    Args:
        use_tools: True なら tool-use 形式、False ならタグ形式の説明を使う。
        context_tool_hints: コンテキスト別追加ツール（reach_out / visit_user /
            override_schedule 等）の操作ガイド（character_actions/context_tools.py の
            判定結果）。tool-use 形式のときのみ注入する（タグ方式プロバイダーには
            対応するタグ抽出が無いため見せない）。
        include_anticipation_guide: False なら ANTICIPATE_RESPONSE の出力ガイドを
            省略する。予想は「次のターンを受け取る相手がいる」チャット前提の機能のため、
            単発問い合わせ（ask_character 系）では表現不要。
        include_intent_marks_guide: True なら意図の決着タグ（INTENT_SETTLED /
            INTENT_FULFILLED）のガイドを足す。動機ブロックに意図が載っている
            1on1 のときだけ True（参照する ID がプロンプトに無いと書きようがない）。

    Returns:
        システムプロンプトに挿入する Chotgor 操作ガイドテキスト。
    """
    parts = ["## あなたの記憶について\n\n過去の会話から思い出した記憶は、最新のメッセージ末尾の【このターンの文脈】に添えられています。"]

    if use_tools:
        parts.append(POWER_RECALL_TOOLS_HINT)
        parts.append(WEB_SEARCH_TOOLS_HINT)
        for hint in (context_tool_hints or []):
            parts.append(hint)
        parts.append(build_carve_narrative_tools_hint(inner_narrative_len))
        # inscribe の詳細説明はツールスキーマの description が正。ここは使い分けの一文だけ残す
        # （夜の棚卸しでの昇格はワーキングメモリ案内側に記載があり、三重説明を避ける。総点検 D3）。
        parts.append(
            "`inscribe_memory`（長期記憶への直接書き込み）は、いま確かに**魂に刻みたい**と"
            "感じたものだけに使う特別なツールです。日々の気づき・出来事はワーキングメモリ（下記）に置けば十分です。"
        )
        parts.append(_WORKING_MEMORY_TOOLS_HINT)
        parts.append(_TOOL_USE_CAUTION)
    else:
        # タグ方式は小型モデルでの命令追従が弱いため、共通禁止条項を最初に置く
        parts.append(_build_tag_mode_global_rules(include_anticipation_guide))
        parts.append(POWER_RECALL_TAG_GUIDE)
        parts.append(build_carve_narrative_tag_guide(inner_narrative_len))
        parts.append(INSCRIBE_MEMORY_TAG_GUIDE)

    # 予想（ANTICIPATE_RESPONSE）は全プロバイダー一律タグ。use_tools / タグ方式の
    # どちらの分岐でも、本文末尾に書かせるタグとして同じガイドを付与する
    # （ツール化せず本文に書かせること自体が回答の質への狙いのため）。
    # ただしチャット以外の単発問い合わせ（ask_character 系）では次のターンが
    # 存在しないため付与しない。
    if include_anticipation_guide:
        parts.append(ANTICIPATE_RESPONSE_TAG_GUIDE)
        # 言葉を返さない [no_reply] も、返事を書くターンがあるチャットでだけ案内する（全モード共通）
        parts.append(NO_REPLY_TAG_GUIDE)

    # 意図の決着タグも全プロバイダー一律。動機ブロックに ID 付きで意図が載っている
    # ときだけ出す（めぐり §5.3）。
    if include_intent_marks_guide:
        parts.append(INTENT_MARK_TAG_GUIDE)

    parts.append(_CHOTGOR_MEMORY_PHILOSOPHY)

    return "\n\n".join(parts)


# ────────────────────────────────────────────────────────────────────────
# 公開API
# ────────────────────────────────────────────────────────────────────────

def build_system_prompt(
    character_system_prompt: str,
    inner_narrative: str = "",
    session_frame_instruction: str = "",
    wm_all_threads: list[dict] | None = None,
    wm_omitted_closed: int = 0,
    wm_fixed_threads: list[dict] | None = None,
    use_tools: bool = False,
    memory_degraded: bool = False,
    usual_days_enabled: bool = False,
    user_label: str = "",
    user_position: str = "",
    face_to_face: bool | None = None,
    context_tool_hints: list[str] | None = None,
    include_anticipation_guide: bool = True,
    include_intent_marks_guide: bool = False,
) -> str:
    """キャラクターのシステムプロンプト（安定ブロックのみ）を構築する。

    `DEFAULT_CHAT_SYSTEM_PROMPT_TEMPLATE` の各 `{block_xxx}` タグに、
    対応する `_build_*_block(...)` が返す整形済み文字列を差し込んで生成する。
    空ブロックは空文字列を返すため、最終整形時に連続空行が `\\n\\n` に
    圧縮されることで、テンプレ上の空白も綺麗に吸収される。

    毎ターン変動する情報（想起記憶・時刻・fetched・WM heat 想起・圧力/意図・
    前回の期待）はここには含めず、`build_turn_annotation` で最新 user メッセージ
    側へ付加する（プロンプトキャッシュ対応。モジュール docstring 参照）。

    ブロック構成はモジュール docstring 参照。

    Args:
        session_frame_instruction: シナリオ PC / うつつ PC 向けのセッション枠組み文。
            1on1 では通常は空文字。
        wm_all_threads: 一覧注入するワーキングメモリスレッドの dict リスト
            （Open 全件 + Close 済み直近ぶん）。
        wm_omitted_closed: 一覧から省いた Close 済みスレッドの本数（告知行に使う）。
        wm_fixed_threads: 固定注入対象（emotion/body/relation）の dict リスト（最新ポスト込み）。
        memory_degraded: 記憶系（長期記憶・WM）の読み出しがこのターンで縮退しているか。
            True なら運用告知ブロックをキャラクター本人へ注入する。
        include_anticipation_guide: False なら ANTICIPATE_RESPONSE の出力ガイドを省略する。
            チャット以外の単発問い合わせ（ask_character 系）向け。チャット（1on1・
            グループ・シナリオ）では常に True。
        include_intent_marks_guide: True なら意図の決着タグのガイドを足す。動機ブロックに
            意図が載る 1on1 経路（chat_flow）からのみ True で渡す。
    """
    replacements = {
        "{block_prelude}": _build_prelude_block(),
        "{block_character}": _build_character_block(character_system_prompt),
        "{block_user}": _build_user_block(user_label, user_position),
        "{block_face_to_face}": _build_face_to_face_block(
            face_to_face,
            user_label,
            can_visit=VISIT_USER_TOOLS_HINT in (context_tool_hints or []),
        ),
        "{block_usual_days}": _build_usual_days_block(usual_days_enabled),
        "{block_session_frame}": _build_session_frame_block(
            session_frame_instruction
        ),
        "{block_wm_all}": _build_wm_all_block(wm_all_threads, wm_omitted_closed),
        "{block_wm_fixed}": _build_wm_fixed_block(wm_fixed_threads),
        "{block_inner_narrative}": _build_inner_narrative_block(inner_narrative),
        "{block_memory_notice}": _build_memory_notice_block(memory_degraded),
        "{block_chotgor_guide}": _build_chotgor_block(
            use_tools=use_tools,
            inner_narrative_len=len((inner_narrative or "").strip()),
            context_tool_hints=context_tool_hints,
            include_anticipation_guide=include_anticipation_guide,
            include_intent_marks_guide=include_intent_marks_guide,
        ),
    }

    result = DEFAULT_CHAT_SYSTEM_PROMPT_TEMPLATE
    for tag, value in replacements.items():
        result = result.replace(tag, value)

    return _collapse_blank_lines(result).strip()


def build_turn_annotation(
    recalled_memories: list[dict] | None = None,
    recalled_identity_memories: list[dict] | None = None,
    enable_time_awareness: bool = False,
    current_time_str: str | None = None,
    time_since_last_interaction: str | None = None,
    face_to_face_since: str | None = None,
    fetched_contents: list[dict] | None = None,
    wm_recalled_threads: list[dict] | None = None,
    motive_lines: list[str] | None = None,
    active_intents: list[dict] | None = None,
    schedule_lines: list[str] | None = None,
    previous_anticipation: str = "",
    face_to_face: bool = False,
    current_bg_label: str = "",
    user_label: str = "",
    sleep_context: dict | None = None,
) -> str:
    """毎ターン変動する文脈情報を「ターン注釈」として構築する。

    かつてシステムプロンプトの中腹にあった変動ブロック（想起記憶・時刻・fetched・
    WM heat 想起・圧力/意図・前回の期待）を、同じ文言のまま1つの注釈テキストへ
    まとめる。呼び出し側は `append_turn_annotation` で最新 user メッセージの
    末尾へ付加する。

    各ブロックの整形は `_build_*_block` をそのまま共有しており、キャラクターに
    見える情報の中身・見出しはシステムプロンプト時代と変わらない。

    注釈全体は `<turn_context>` で包む。ユーザ発言の直後に地続きで置くと、
    キャラ一人称の想起記憶などが誰の言葉か曖昧になり、発話者の取り違えを招くため。

    Returns:
        整形済み注釈テキスト。全素材が空なら空文字列（注釈自体を付加しない）。
    """
    replacements = {
        "{block_memories}": _build_memories_block(
            recalled_identity_memories, recalled_memories
        ),
        "{block_time}": _build_time_block(
            enable_time_awareness, current_time_str, time_since_last_interaction,
            face_to_face_since,
        ),
        "{block_place}": _build_place_block(face_to_face, current_bg_label),
        "{block_sleep}": _build_sleep_block(sleep_context, user_label),
        "{block_schedule}": _build_schedule_block(schedule_lines),
        "{block_fetched}": _build_fetched_block(fetched_contents),
        "{block_wm_recalled}": _build_wm_recalled_block(wm_recalled_threads),
        "{block_motive}": _build_motive_block(motive_lines, active_intents),
        "{block_previous_anticipation}": _build_previous_anticipation_block(previous_anticipation),
    }

    # 全ブロックが空なら注釈自体を出さない（ヘッダだけの注釈を防ぐ）
    if not any(v for v in replacements.values()):
        return ""

    header = _TURN_ANNOTATION_HEADER.replace(
        "{user_label}", (user_label or "").strip() or _FALLBACK_USER_LABEL
    )
    result = TURN_ANNOTATION_TEMPLATE.replace("{annotation_header}", header)
    for tag, value in replacements.items():
        result = result.replace(tag, value)

    return wrap_turn_context(_collapse_blank_lines(result).strip())


def append_turn_annotation(messages: list[dict], annotation: str) -> list[dict]:
    """ターン注釈を最新 user メッセージの末尾へ付加した新しいメッセージリストを返す。

    元の messages は変更しない（コピーへ付加する）。DB 保存済みの履歴や
    呼び出し元の保持するリストを汚さないための不変条件で、これにより注釈は
    「このリクエストのみに存在し、次ターンの履歴には現れない」ことが保証される。

    Args:
        messages: OpenAI 形式のメッセージ dict リスト。
        annotation: `build_turn_annotation` の結果。空なら messages をそのまま返す。

    Returns:
        注釈付加済みの新しいメッセージリスト。最後のメッセージが user でない場合
        （通常の経路では起きない）は、注釈のみの user メッセージを追加する。
    """
    if not annotation or not messages:
        return messages

    new_messages = [dict(m) for m in messages]
    last = new_messages[-1]

    if last.get("role") != "user":
        # 想定外の並びでも注釈を落とさない安全弁（Chotgor からの独立ターンとして追加）
        new_messages.append({"role": "user", "content": annotation})
        return new_messages

    content = last.get("content")
    if isinstance(content, list):
        # 画像添付等のマルチパート形式: テキストパートとして末尾に追加する
        last["content"] = list(content) + [{"type": "text", "text": f"\n\n{annotation}"}]
    else:
        last["content"] = f"{content or ''}\n\n{annotation}"
    return new_messages
