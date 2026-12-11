"""ログ用コンテキスト変数とロギング設定。

アプリケーション全体で使用するログフォーマット・ハンドラを一元管理する。
リクエストごとに message_id をセットして、ログ行にトレース情報を付与する。
"""

import logging
import logging.handlers
import os
import uuid as _uuid_mod
from contextvars import ContextVar

# 未採番を表すデフォルト ID。この値のままログが書かれると debug/--------/ へ堆積するため、
# debug_logger は ensure_message_id() で書き込み直前に検出・lazy 採番する。
UNSET_MESSAGE_ID = "--------"

# Chotgor 側が起点の 1on1 応答生成（ユーザのリクエストではない）の source_type。
# 1on1 と同じくメイン行（発話・応答・reasoning を持つ行）として記録し、
# logs 画面では Chat タブに出し、発信元を system と表示する。
#   escrow_delivery   : 預かり分の能動配達（遅配）
#   speech_reservation: 発話予約（speak_later）の発火
#   reaction_delivery : ユーザが付けたリアクションの単独配達
SYSTEM_MAIN_SOURCE_TYPES = frozenset({"escrow_delivery", "speech_reservation", "reaction_delivery"})

# リクエスト識別子（チャット1回ごと、chronicle/forgetキャラごとにセット）
# 再生成時は旧 request_id を引き継ぐためにここだけ上書きされる。
current_message_id: ContextVar[str] = ContextVar("current_message_id", default=UNSET_MESSAGE_ID)

# ファイルログフォルダ用 ID — new_message_id() で常に fresh な値にリセット。
# current_message_id が再利用される再生成でも、ファイルは別フォルダに書き出せる。
current_log_dir_id: ContextVar[str] = ContextVar("current_log_dir_id", default=UNSET_MESSAGE_ID)

# 現在のLLM呼び出し機能名（chat / power_recall / farewell / forget / chronicle / scenario_chat / usual_days / usual_days_pc / action）
current_log_feature: ContextVar[str] = ContextVar("current_log_feature", default="chat")

# デバッグログファイルの通し番号（リクエストごとに new_message_id() でリセット）
_log_call_counter: ContextVar[int] = ContextVar("_log_call_counter", default=0)

# --- DB書き込み用コンテキスト変数 ---

# セッション ID（chat_sessions.id / scenario_sessions.id）
current_log_session_id: ContextVar[str | None] = ContextVar("current_log_session_id", default=None)

# リクエスト先の識別名（キャラ名 / シナリオ名 / バッチ対象名）
current_log_target: ContextVar[str | None] = ContextVar("current_log_target", default=None)

# セッション内ターン番号（シナリオ等で使用）
current_log_turn_sequence: ContextVar[int | None] = ContextVar("current_log_turn_sequence", default=None)

# ユーザー発言テキスト本文（log_front_input で設定）
current_log_user_message: ContextVar[str | None] = ContextVar("current_log_user_message", default=None)

# 現在作成中のメインDB行の id（log_front_input で INSERT 後に設定、log_front_output で UPDATE に使用）
current_log_db_entry_id: ContextVar[int | None] = ContextVar("current_log_db_entry_id", default=None)

# --- シナリオ枝分かれ（レスポンスガチャ）用コンテキスト変数 ---
# docs/spec/scenario_turn_variants.md 参照。
# _save_turn の呼び出し元（service / loop_strategies / pc_runner / usual_days）が多く、
# 引数リレーだと改修点が広がるため ContextVar で引き回す。
# scenario stream のエントリポイントで設定し、_save_turn が読んで行へ焼き付ける。

# 1 ストリームリクエストで生成された GM/PC 応答群を束ねる枝キー。
# ユーザ発話・intro は枝を持たないので None のまま。
current_generation_id: ContextVar[str | None] = ContextVar("current_generation_id", default=None)

# 現リクエストの応答が生える分岐点（開始時点の最後の活性ターンの turn_index）。
current_branch_point_index: ContextVar[int] = ContextVar("current_branch_point_index", default=-1)


def new_message_id() -> str:
    """ログ追跡用の短縮IDを生成して current_message_id にセットして返す。

    チャットリクエスト開始時・chronicle/forget の各キャラ処理開始時に呼び出す。
    デバッグログの通し番号と DB 書き込み用コンテキスト変数もここでリセットする。

    Returns:
        生成した8文字の16進数ID。
    """
    msg_id = _uuid_mod.uuid4().hex[:8]
    current_message_id.set(msg_id)
    current_log_dir_id.set(msg_id)  # ファイルフォルダ用 ID も同時にリセット
    _log_call_counter.set(0)
    current_log_session_id.set(None)
    current_log_target.set(None)
    current_log_turn_sequence.set(None)
    current_log_user_message.set(None)
    current_log_db_entry_id.set(None)
    current_generation_id.set(None)
    current_branch_point_index.set(-1)
    return msg_id


def new_log_row_id() -> str:
    """同一リクエストの途中で、独立したログ行（MAIN 行）用の ID を採番する。

    シナリオは 1 リクエスト中に GM・PC が複数回 LLM を叩くため、レスポンスごとに
    別の request_id を振らないと provider_request/response が直前のレスポンスの行へ
    相乗りする（フロントのバブル下ログで別話者のログが混ざる原因）。

    `new_message_id()` との違いは**枝分かれ（レスポンスガチャ）のコンテキストを
    持ち越す**こと。generation / branch_point は「1 リクエスト = 1 枝」の単位なので、
    ログ行を切るたびにリセットしてしまうと保存ターンが枝から外れる。

    Returns:
        生成した8文字の16進数ID。
    """
    gen_id = current_generation_id.get()
    branch_index = current_branch_point_index.get()
    msg_id = new_message_id()
    current_generation_id.set(gen_id)
    current_branch_point_index.set(branch_index)
    return msg_id


def ensure_message_id() -> str:
    """未採番のままログ出力が始まった場合の防御網 — lazy 採番して警告する。

    エントリポイントでの new_message_id() 呼び忘れがあっても、debug/--------/ への
    堆積と debug_log_entries.request_id="--------" を構造的に防ぐ。
    採番済みならそのまま返す（冪等・警告なし）。

    new_message_id() と違い session_id 等の DB 用 ContextVar には触れない
    （呼び忘れコンテキストで先にセット済みの値を巻き添えにしないため）。

    Returns:
        現在の（または lazy 採番した）ファイルログフォルダ用 ID。
    """
    dir_id = current_log_dir_id.get()
    if dir_id != UNSET_MESSAGE_ID:
        return dir_id
    msg_id = _uuid_mod.uuid4().hex[:8]
    current_message_id.set(msg_id)
    current_log_dir_id.set(msg_id)
    _log_call_counter.set(0)
    logging.getLogger(__name__).warning(
        "log_context 未採番のままログ出力が開始された（feature=%s）— %s を lazy 採番。"
        "このコードパスのエントリポイントに new_message_id() を追加してください",
        current_log_feature.get(), msg_id,
    )
    return msg_id


def next_log_index() -> int:
    """デバッグログファイルの通し番号を1増やして返す。

    _write_log() から呼び出すことで、リクエスト内の全ログが時系列順に並ぶ。

    Returns:
        インクリメント後の番号（1始まり）。
    """
    n = _log_call_counter.get() + 1
    _log_call_counter.set(n)
    return n


class _ChotgorFormatter(logging.Formatter):
    """message_id を自動付与し、backend. プレフィックスを除去するカスタムフォーマッタ。

    ContextVar から現在の message_id を取得して %(msg_id)s に埋め込む。
    logger 名の "backend." プレフィックスを除去して %(short_name)s に格納する。
    """

    def format(self, record: logging.LogRecord) -> str:
        """レコードに msg_id と short_name を付与してフォーマットする。

        Args:
            record: ロギングレコード。

        Returns:
            フォーマット済み文字列。
        """
        record.msg_id = current_message_id.get()
        record.short_name = record.name.removeprefix("backend.")
        return super().format(record)


def setup_logging() -> None:
    """アプリケーション起動時に一度だけ呼び出すロギング設定。

    以下の2つのハンドラを root ロガーに追加する:
    - コンソール出力 (INFO以上): stdout に常時出力
    - ファイル出力 (DEBUG以上): logs/chotgor.log に RotatingFileHandler で出力

    uvicorn / httpx / lance の過剰な DEBUG ログは WARNING レベルに制限する。
    """
    fmt = _ChotgorFormatter(
        "%(asctime)s %(levelname)-7s [%(msg_id)8s] %(short_name)s:%(funcName)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    root = logging.getLogger()
    root.setLevel(logging.DEBUG)

    # コンソール出力（INFO以上）
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(fmt)
    root.addHandler(console_handler)

    # ファイル出力（DEBUG以上、RotatingFileHandler: 10MB × 10世代）
    os.makedirs("logs", exist_ok=True)
    file_handler = logging.handlers.RotatingFileHandler(
        "logs/chotgor.log",
        maxBytes=10 * 1024 * 1024,
        backupCount=10,
        encoding="utf-8",
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(fmt)
    root.addHandler(file_handler)

    # uvicorn/fastapi/httpx/lance の過剰なDEBUGログを抑制
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("lance").setLevel(logging.WARNING)
