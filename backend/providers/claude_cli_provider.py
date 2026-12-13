"""Claude Code CLI プロバイダー。

`claude` CLI を asyncio.to_thread 経由のサブプロセスとして呼び出す（Windows 対応）。
"""

import asyncio
import contextvars
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile

from backend.lib.log_context import (
    current_log_dir_id,
    current_log_feature,
    current_log_target,
    current_message_id,
)
from backend.lib.stream_json import iter_stream_json_events
from backend.providers.base import BaseLLMProvider, safe_loop_call

logger = logging.getLogger(__name__)


def _find_claude() -> str:
    for name in ("claude", "claude.cmd", "claude.ps1"):
        path = shutil.which(name)
        if path:
            return path
    return "claude"


CLAUDE_BIN = _find_claude()


# 実行時 claude CLI を動かす作業ディレクトリ。
# Chotgor リポジトリの外（親ディレクトリ直下）の専用ディレクトリで CLI を起動することで、
# リポジトリの CLAUDE.md と自動生成 MEMORY.md を読み込ませず、呼び出しごとのトークン消費を
# 削減する（キャラクター応答の生成に CLAUDE.md / MEMORY.md は不要なため）。
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
_CLAUDE_CWD = os.path.join(os.path.dirname(_REPO_ROOT), "Chotgor_ClaudeCodeWorkDir")


_MCP_CONFIG_NAME = "chotgor_mcp.json"


def _write_mcp_config(path: str) -> None:
    """chotgor MCP サーバーだけを定義した --mcp-config 用ファイルを書く。

    --setting-sources= で user スコープを止めると、``~/.claude.json`` に
    ``claude mcp add -s user`` で登録した chotgor MCP も読まれなくなる。そのため
    backend 自身が接続先を宣言する。python は backend と同じインタプリタを使う
    （mcp_server.py の依存が確実に入っているため）。
    """
    config = {
        "mcpServers": {
            "chotgor": {
                "type": "stdio",
                "command": sys.executable,
                "args": [os.path.join(_REPO_ROOT, "backend", "mcp_server.py")],
            }
        }
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False)


def _ensure_claude_cwd() -> str | None:
    """実行時 claude CLI 用の作業ディレクトリを冪等に用意し、その絶対パスを返す。

    非対話（``--print``）モードでは未許可ツールが拒否されてしまうため、リポジトリ側
    ``.claude/settings.json``（MCP ツール許可 permissions.allow）をこの作業ディレクトリへ
    複製し、``--settings`` で明示的に読ませる（settings の自動読み込みは
    ``--setting-sources=`` で止めているため、自動では読まれない）。リポジトリ側を source of truth として毎起動時に複製するため、
    許可の二重管理（追加し忘れ）が起きない。

    ディレクトリ準備に失敗した場合は None を返す。呼び出し側は cwd 指定なし
    （親プロセスのカレントディレクトリ継承）へフォールバックして従来どおり動作する。
    """
    try:
        claude_dir = os.path.join(_CLAUDE_CWD, ".claude")
        os.makedirs(claude_dir, exist_ok=True)
        repo_settings = os.path.join(_REPO_ROOT, ".claude", "settings.json")
        if os.path.isfile(repo_settings):
            shutil.copyfile(repo_settings, os.path.join(claude_dir, "settings.json"))
        _write_mcp_config(os.path.join(claude_dir, _MCP_CONFIG_NAME))
        return _CLAUDE_CWD
    except Exception:
        return None


# モジュールロード時に1回だけ作業ディレクトリを用意する（None ならフォールバック）。
_CLAUDE_CWD_READY = _ensure_claude_cwd()

# --settings で渡す許可リスト。作業ディレクトリへの複製に失敗したときはリポジトリ側を直接読む。
_CLI_SETTINGS_PATH = (
    os.path.join(_CLAUDE_CWD_READY, ".claude", "settings.json")
    if _CLAUDE_CWD_READY
    else os.path.join(_REPO_ROOT, ".claude", "settings.json")
)
# --mcp-config で渡す接続先。作業ディレクトリが無ければ一時ディレクトリへ書く。
if _CLAUDE_CWD_READY:
    _CLI_MCP_CONFIG_PATH = os.path.join(_CLAUDE_CWD_READY, ".claude", _MCP_CONFIG_NAME)
else:
    _CLI_MCP_CONFIG_PATH = os.path.join(tempfile.gettempdir(), _MCP_CONFIG_NAME)
    _write_mcp_config(_CLI_MCP_CONFIG_PATH)


def _build_tools_flag(allowed_tools: dict) -> str:
    """allowed_tools 設定から --tools フラグ文字列を組み立てる。

    現状、組み込みツール（WebSearch/WebFetch 等）は一切有効化しない方針のため
    常に空文字列を返す。外部情報の取得は Chotgor MCP の web_search ツール
    （Tavily 経由）に一本化されている。Google 系ツールは MCP 経由で
    --tools フラグでは制御されないため、ここでは何も加算しない。
    """
    return ""


def _build_cli_args(
    system_prompt_path: str,
    model: str = "",
    effort: str = "default",
    allowed_tools: dict | None = None,
    mcp_enabled: bool = True,
) -> list[str]:
    """claude CLI 呼び出しの共通フラグ列を組み立てる。

    model が空文字列の場合は --model フラグを付けない（CLIデフォルトを使用）。
    effort が "default" の場合は --effort フラグを付けない。
    allowed_tools が None または空の場合は --tools "" で全組み込みツールを無効化する。

    入力は常に ``--input-format stream-json``（stdin へ NDJSON 1行）で渡す。
    テキスト入力では添付画像を送る手段がないため、画像の有無で経路を分けず
    stream-json に一本化している（_build_stdin_payload 参照）。

    system_prompt はテキストではなく一時ファイルの絶対パスで受け取り、
    --system-prompt-file 経由で渡す。Windows の CreateProcess はコマンドライン長に
    約32,767文字の上限があり、GM の system prompt（シナリオ・履歴等を含み肥大化しやすい）
    を直接 --system-prompt <text> の引数に載せると上限超過時に WinError 206 が発生する。
    このエラーは Python 上で FileNotFoundError として送出されるため、
    「claude CLI が見つからない」という誤った原因に見えてしまう罠がある。

    Args:
        mcp_enabled: True なら --mcp-config で chotgor MCP だけを明示接続する。
            False なら --mcp-config 無しの --strict-mcp-config で MCP を0本にする。
            ツール無しのはずの問い合わせ（generate()）にツール一覧が見えると、その経路は character_id を env へ渡していないので、
            キャラクターがツールへ手を伸ばしても必ず
            ``[Error: CHOTGOR_CHARACTER_ID が設定されていません]`` になる
            （debug/2a46c2cb）。「使えない手を見せない」ために閉じる。
    """
    tools_str = _build_tools_flag(allowed_tools or {})
    args = [
        CLAUDE_BIN,
        "--output-format", "stream-json",
        "--verbose",
        "--print",
        "--input-format", "stream-json",
        "--tools", tools_str,
        "--no-session-persistence",
        "--system-prompt-file", system_prompt_path,
        "--thinking", "adaptive", # thinking blockが出ない問題対応。効かないかも。（ClaudeCodeCLI Issueに記載あり）
        "--thinking-display", "summarized", # thinking blockが出ない問題対応。効かないかも。（ClaudeCodeCLI Issueに記載あり）
        "--include-partial-messages", # stream_event（トークン差分）を出させる。読むのは _StreamChunkParser
        # settings / CLAUDE.md の自動読み込みを止める。ユーザ設定は開発用 Claude Code と共有で、
        # 英文の言語指示・hooks・effortLevel 等がキャラクター応答へ漏れていた（ARCHITECTURE.md）。
        "--setting-sources=",
        # 上で止めた settings のうち、MCP ツールの許可リストだけは --print で必須なので明示的に読ませる
        "--settings", _CLI_SETTINGS_PATH,
        "--disable-slash-commands",
    ]
    if mcp_enabled:
        # user スコープ（~/.claude.json）の登録は --setting-sources= で読まれないため、
        # 接続先を明示する。strict で他の MCP 設定（claude.ai コネクタ等）は一切混ぜない。
        args.extend(["--mcp-config", _CLI_MCP_CONFIG_PATH, "--strict-mcp-config"])
    else:
        # --mcp-config を渡さずに --strict-mcp-config を付けると、参照する MCP 設定が
        # 「指定なし」に確定し、接続されるサーバーが 0 本になる。
        args.append("--strict-mcp-config")
    if model:
        args.extend(["--model", model])
    if effort and effort != "default":
        args.extend(["--effort", effort])
    return args


# MCP 接続レースガードの総起動回数（初回含む）。
# pending 起動は実測で約2割のため、3回で残存率は 1% 未満に落ちる。
_MCP_GUARD_MAX_ATTEMPTS = 3


def _mcp_pending_in_init(event: dict) -> bool:
    """stream-json の init イベントが「MCP サーバー未接続」を示しているか判定する。

    未接続のままリクエストが走ると、そのターンはツールが一切提供されず、
    キャラクターが「ツール使用の演技」（擬似構文のテキスト出力）に流れる
    事故が起きる（debug/cfd5bf43）。init 以外のイベントには常に False。

    --strict-mcp-config で MCP を意図的に閉じた起動（mcp_enabled=False）では
    mcp_servers が空リストになるため、判定は自然に False になりリトライも走らない。
    """
    if event.get("type") != "system" or event.get("subtype") != "init":
        return False
    servers = event.get("mcp_servers") or []
    return any(s.get("status") != "connected" for s in servers)


def _spawn_cli_mcp_guarded(
    args: list[str], stdin_bytes: bytes, env: dict
) -> tuple[subprocess.Popen, list[str]]:
    """CLI を起動し、init イベントが MCP 未接続を示したらプロセスを作り直す。

    stream-json の最初の1行（通常 init イベント）だけを先読みして判定する。
    最終試行では未接続でもそのまま続行する（ターン全損よりツール無しの方がまし）。

    Returns:
        (プロセス, 先読み済み行リスト)。先読み行には破棄した試行の init 行も
        含める（debug ログで再試行の痕跡を追えるようにするため）。呼び出し側は
        先読み行を処理してから残りの stdout を読み進めること（`_cli_output_lines`）。
    """
    consumed: list[str] = []
    proc: subprocess.Popen | None = None
    for attempt in range(1, _MCP_GUARD_MAX_ATTEMPTS + 1):
        proc = subprocess.Popen(
            args,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            cwd=_CLAUDE_CWD_READY,
        )
        proc.stdin.write(stdin_bytes)
        proc.stdin.close()

        first = proc.stdout.readline().decode("utf-8", errors="replace").strip()
        if first:
            consumed.append(first)
        pending = False
        try:
            pending = _mcp_pending_in_init(json.loads(first)) if first else False
        except json.JSONDecodeError:
            pass

        if not pending:
            return proc, consumed
        if attempt < _MCP_GUARD_MAX_ATTEMPTS:
            logger.warning(
                "MCP サーバー未接続を init で検知 (attempt %d/%d) — CLI を再起動します",
                attempt, _MCP_GUARD_MAX_ATTEMPTS,
            )
            proc.kill()
            proc.wait()
            proc.stdout.close()
            proc.stderr.close()
        else:
            logger.warning(
                "MCP サーバー未接続のまま続行します（リトライ上限 %d 回到達）。"
                "このターンはツール無しになる可能性があります", _MCP_GUARD_MAX_ATTEMPTS,
            )
    return proc, consumed


def _cli_output_lines(proc: subprocess.Popen, pre_lines: list[str]):
    """先読み済み行→残り stdout の順で、空行を除いた NDJSON 行を逐次 yield する。"""
    yield from pre_lines
    for line_bytes in iter(proc.stdout.readline, b""):
        line = line_bytes.decode("utf-8", errors="replace").strip()
        if line:
            yield line


# Claude サブプロセス起動前に除去すべき環境変数。
# CLAUDECODE          : ネストされたセッションエラーを防ぐ。
# ANTHROPIC_API_KEY   : 無効なキーによるOAuth迂回を防ぎ、OAuth認証を優先させる。
_CLAUDE_ENV_EXCLUDES = {"CLAUDECODE", "ANTHROPIC_API_KEY"}


def _clean_env() -> dict:
    """グローバル環境変数からClaudeネスト検出・誤認証キーを除き、コスト削減フラグを注入した dict を返す。"""
    env = {k: v for k, v in os.environ.items() if k not in _CLAUDE_ENV_EXCLUDES}
    # プロンプトキャッシュは有効のまま使う（docs/spec/prompt_cache.md「仕様」、経緯は docs/adr/2026-12-13_prompt_cache_legacy.md）。
    # サブスク（OAuth）運用ではキャッシュ読出がレート枠の節約に直結するため、
    # 旧実装にあった DISABLE_PROMPT_CACHING=1 の注入は撤去した。
    # 自動メモリ（~/.claude/projects/.../memory/MEMORY.md）の読み込みを無効化し、
    # システムプロンプトへの不要な注入を防いでトークン消費を削減する。
    env["CLAUDE_CODE_DISABLE_AUTO_MEMORY"] = "1"
    # claude.ai アカウント側のコネクタ（Claude Docs / Gmail / Calendar / Drive 等）の
    # 自動同期を止める。これらは --strict-mcp-config 無しの起動だと chotgor MCP と一緒に
    # 接続され、開発者向けの命令口調なサーバ指示がキャラクターの system prompt に毎ターン
    # 混入する。未認証コネクタは init の mcp_servers に connected 以外で並ぶため、
    # MCP 接続レースガード（_mcp_pending_in_init）の誤リトライ要因にもなりうる。
    env["ENABLE_CLAUDEAI_MCP_SERVERS"] = "false"
    return env


def _parse_stream_json(raw: str) -> str:
    """Claude CLI stream-json 出力から本文テキストを抽出する。

    催促後の書き直しの除去を逐次表示と揃えるため、_StreamChunkParser を通す。
    """
    parser = _StreamChunkParser()
    collected = ""
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        for ctype, text in parser.feed(event):
            if ctype == "text":
                collected += text
    return collected


def _extract_usage_from_stream_json(raw: str) -> dict | None:
    """Claude CLI stream-json 出力からトークン使用量を抽出する。

    type == "result" イベントの usage（実行全体の合計）と total_cost_usd、
    および assistant イベントの message.model（実際に使われたモデルID）を集める。
    result イベントが存在しない（途中エラー等）場合は None を返す。

    Returns:
        {"model", "input_tokens", "output_tokens", "cache_read_input_tokens",
         "cache_creation_input_tokens", "total_cost_usd"} の辞書、または None。
    """
    model = ""
    usage: dict | None = None
    cost: float | None = None
    # CLI の生 stdout は1行1イベントだが、複数行またがり・非 JSON 行混在にも
    # 対応できるよう iter_stream_json_events（backend/lib/stream_json.py）で走査する。
    for event in iter_stream_json_events(raw):
        etype = event.get("type")
        if etype == "assistant" and not model:
            model = (event.get("message") or {}).get("model", "") or ""
        elif etype == "result":
            u = event.get("usage")
            if isinstance(u, dict):
                usage = u
            c = event.get("total_cost_usd")
            if isinstance(c, (int, float)):
                cost = float(c)
    if usage is None:
        return None
    return {
        "model": model,
        "input_tokens": int(usage.get("input_tokens") or 0),
        "output_tokens": int(usage.get("output_tokens") or 0),
        "cache_read_input_tokens": int(usage.get("cache_read_input_tokens") or 0),
        "cache_creation_input_tokens": int(usage.get("cache_creation_input_tokens") or 0),
        "total_cost_usd": cost,
    }


def _extract_thinking_from_stream_json(raw: str) -> str:
    """Claude CLI stream-json 出力から thinking ブロックのテキストを抽出する。"""
    collected = ""
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get("type") == "assistant":
            for block in event.get("message", {}).get("content", []):
                if block.get("type") == "thinking":
                    collected += block.get("thinking", "")
    return collected


def _is_no_visible_output_nudge(event: dict) -> bool:
    """CLI が差し込む「可視出力が無かった」催促の合成 user メッセージかを判定する。

    isSynthetic は他の合成メッセージ（出力上限での続行指示等）にも付き得るため、
    文言でも絞る。文言が変わったら判定が外れ、従来どおり本文が二重になるだけ。
    """
    if not event.get("isSynthetic"):
        return False
    content = (event.get("message") or {}).get("content")
    return "no visible output" in _content_text(content)


class _StreamChunkParser:
    """stream-json のイベント列から表示用の型付きチャンク（"text" / "thinking"）を切り出す。

    ``--include-partial-messages`` 下では同じ内容が stream_event の差分
    （text_delta / thinking_delta）と完成版の assistant イベントの二重に届く。
    差分を流したメッセージの assistant イベントは捨て、差分が来なかったメッセージ
    （partial 非対応の CLI 等）だけ assistant イベントから拾う。判定は message.id 単位
    （content_block_delta 自体は id を持たないため、直前の message_start の id に紐付ける）。

    CLI は「本文 → ツール → thinking だけで終了」のとき、ターン全体では本文を出していても
    最終メッセージに可視出力が無いと見なし、合成 user メッセージで催促する。催促を受けた
    キャラは本文を丸ごと書き直すため、本文が出た後の催促以降の text は捨てる
    （最初に書いた本文を正とする。thinking はログ用に残す）。
    """

    def __init__(self) -> None:
        self._current_id: str | None = None
        self._streamed_ids: set[str] = set()
        self._text_emitted = False
        self._suppress_text = False

    def feed(self, event: dict) -> list[tuple[str, str]]:
        chunks = self._feed(event)
        if self._suppress_text:
            chunks = [c for c in chunks if c[0] != "text"]
        if any(c[0] == "text" for c in chunks):
            self._text_emitted = True
        return chunks

    def _feed(self, event: dict) -> list[tuple[str, str]]:
        etype = event.get("type")
        if etype == "user":
            if self._text_emitted and _is_no_visible_output_nudge(event):
                self._suppress_text = True
            return []
        if etype == "stream_event":
            inner = event.get("event") or {}
            itype = inner.get("type")
            if itype == "message_start":
                self._current_id = (inner.get("message") or {}).get("id")
                return []
            if itype != "content_block_delta":
                return []
            delta = inner.get("delta") or {}
            dtype = delta.get("type")
            if dtype == "text_delta" and delta.get("text"):
                chunk = ("text", delta["text"])
            elif dtype == "thinking_delta" and delta.get("thinking"):
                chunk = ("thinking", delta["thinking"])
            else:
                return []
            if self._current_id:
                self._streamed_ids.add(self._current_id)
            return [chunk]
        if etype == "assistant":
            message = event.get("message") or {}
            if message.get("id") in self._streamed_ids:
                return []
            chunks: list[tuple[str, str]] = []
            for block in message.get("content", []):
                btype = block.get("type")
                if btype == "thinking" and block.get("thinking"):
                    chunks.append(("thinking", block["thinking"]))
                elif btype == "text" and block.get("text"):
                    chunks.append(("text", block["text"]))
            return chunks
        return []


class ClaudeCliProvider(BaseLLMProvider):
    PROVIDER_ID = "claude_cli"
    DEFAULT_MODEL = ""
    REQUIRES_API_KEY = False
    # MCP サーバー経由でtool-useを実現するため True に設定する。
    # generate_with_tools() をオーバーライドしてClaude CLI内部のMCPループに委譲する。
    SUPPORTS_TOOLS = True
    STREAMS_TOOL_TURNS = True

    @classmethod
    async def list_models(cls, settings: dict) -> list[dict]:
        """Claude CLIで指定可能なモデル一覧を静的リストで返す。

        CLIはOAuth認証のためAPIキー不要。モデル一覧取得用サブコマンドも
        存在しないため、既知のモデルIDとエイリアスを静的に定義する。
        エイリアス（opus/sonnet/haiku）はCLIが常に最新モデルへ自動解決する。
        """
        return [
            {"id": "opus",                     "name": "Claude Opus（最新エイリアス）"},
            {"id": "sonnet",                   "name": "Claude Sonnet（最新エイリアス）"},
            {"id": "haiku",                    "name": "Claude Haiku（最新エイリアス）"},
            {"id": "claude-opus-4-7",          "name": "Claude Opus 4.7"},
            {"id": "claude-sonnet-4-6",        "name": "Claude Sonnet 4.6"},
            {"id": "claude-haiku-4-5-20251001","name": "Claude Haiku 4.5"},
        ]

    def __init__(
        self,
        model: str = "",
        character_name: str = "",
        thinking_level: str = "default",
        character_id: str = "",
        session_id: str = "",
        allowed_tools: dict | None = None,
        user_label: str = "",
    ):
        self.model = model  # 空文字列の場合はCLIのデフォルトモデルを使用
        self.character_name = character_name
        # 1on1 でだけ渡される。空なら会話整形は旧形式（<human>）のまま
        # （バッチ問い合わせの user ロールはユーザ本人ではないため）。
        self.user_label = user_label
        self.thinking_level = thinking_level
        # MCP サーバーへのコンテキスト注入に使用
        self.character_id = character_id
        self.session_id = session_id
        # キャラクターごとの外部ツール許可設定
        self.allowed_tools: dict = allowed_tools or {}

    @classmethod
    def from_config(
        cls,
        model: str,
        settings: dict,
        character_name: str = "",
        thinking_level: str = "default",
        character_id: str = "",
        session_id: str = "",
        allowed_tools: dict | None = None,
        user_label: str = "",
        **kwargs,
    ):
        return cls(
            model=model,
            character_name=character_name,
            thinking_level=thinking_level,
            character_id=character_id,
            session_id=session_id,
            allowed_tools=allowed_tools,
            user_label=user_label,
        )

    def _record_usage_from_raw(self, raw: str) -> None:
        """raw stream-json から使用量を抽出して llm_usage_events へ記録する。

        result イベントが無い（エラー中断等）場合は何もしない。
        記録失敗はチャット本流に影響しない（usage_recorder 側で握り潰す）。
        """
        from backend.lib.usage_recorder import record_usage

        usage = _extract_usage_from_stream_json(raw)
        if usage is None:
            return
        record_usage(
            provider=self.PROVIDER_ID,
            model=usage["model"] or self.model,
            preset_name=self.preset_name,
            input_tokens=usage["input_tokens"],
            output_tokens=usage["output_tokens"],
            cache_read_input_tokens=usage["cache_read_input_tokens"],
            cache_creation_input_tokens=usage["cache_creation_input_tokens"],
            total_cost_usd=usage["total_cost_usd"],
        )

    def _make_env(
        self,
        batch_context: dict | None = None,
        default_origin: str = "real",
    ) -> dict:
        """Claude CLI サブプロセス用の環境変数 dict を返す。

        _clean_env() をベースに、MCP サーバーが必要とするキャラクターコンテキストを追加する。

        Args:
            batch_context: バッチ処理が ToolExecutor の挙動を切り替えるためのフラグ群。
                指定された場合は ``CHOTGOR_BATCH_CONTEXT`` 環境変数として JSON 文字列で渡し、
                MCP サーバー（別プロセス）が backend への HTTP リクエストに乗せて伝搬する。
                None / 空 dict なら設定しない（通常チャットと同じ挙動）。
            default_origin: inscribe_memory / post_working_memory_thread の保存時に
                付与する origin（"real" / "usual" / "interlude" の3値）。"real" 以外なら
                ``CHOTGOR_DEFAULT_ORIGIN`` env として MCP サーバーへ渡す。
                in-process プロバイダーと挙動差を出さないための経路。
        """
        env = _clean_env()
        if self.character_id:
            env["CHOTGOR_CHARACTER_ID"] = self.character_id
        if self.session_id:
            env["CHOTGOR_SESSION_ID"] = self.session_id
        if batch_context:
            env["CHOTGOR_BATCH_CONTEXT"] = json.dumps(batch_context, ensure_ascii=False)
        if default_origin and default_origin != "real":
            env["CHOTGOR_DEFAULT_ORIGIN"] = default_origin
        # ログ文脈（request_id 等）の env→HTTP リレー:
        # Claude CLI が叩く MCP サーバー（mcp_server.py）は別プロセスのため、
        # backend 側 ContextVar（current_message_id 等）は届かない。ツール実行イベント
        # （tool_call_events）を元リクエストに紐付けるため、ここで env に積み、
        # mcp_server.py → /api/mcp/tools/call → ContextVar 復元の経路で伝搬する
        # （batch_context / default_origin と同じリレー思想）。
        env["CHOTGOR_LOG_CONTEXT"] = json.dumps(
            {
                "request_id": current_message_id.get(),
                "dir_id": current_log_dir_id.get(),
                "feature": current_log_feature.get(),
                "target": current_log_target.get() or "",
            },
            ensure_ascii=False,
        )
        return env

    async def generate_with_tools(
        self,
        system_prompt: str,
        messages: list[dict],
        tool_executor,
    ) -> tuple[str, str]:
        """Claude CLI 内部の MCP ループに委譲する。

        tool_executor（Python 側）の execute は MCP サーバー経由で実行されるため、
        ここでは記憶系ツール（inscribe_memory 等）の結果反映には使われない。

        ``tool_executor.batch_context``（例: ``{"force_insert_memory": True}``）は
        env 経由で MCP サーバーへ渡し、HTTP ペイロードに乗せて backend 側 ToolExecutor へ
        再構築する。in-process プロバイダー（Ollama 等）との挙動差を埋めるための経路。

        Returns:
            (text, thinking): thinking は思考ブロックが存在する場合その内容、なければ空文字列。
        """
        from backend.providers.base import LLMApiError

        batch_context = getattr(tool_executor, "batch_context", None) if tool_executor else None
        default_origin = getattr(tool_executor, "default_origin", "real") if tool_executor else "real"
        raw = await self._run_generate_raw(
            system_prompt, messages,
            batch_context=batch_context,
            default_origin=default_origin,
        )
        # _run_generate_raw はエラーを例外ではなく "[Error: ...]" 文字列で返す設計。
        # バッチ処理（ask_character_with_tools 等）が正しくフォールバックできるよう
        # ここで LLMApiError に変換して送出する。
        if raw.startswith("[Error:"):
            raise LLMApiError(raw)
        text = _parse_stream_json(raw)
        thinking = _extract_thinking_from_stream_json(raw)
        return text, thinking

    async def _run_generate_raw(
        self,
        system_prompt: str,
        messages: list[dict],
        batch_context: dict | None = None,
        default_origin: str = "real",
        mcp_enabled: bool = True,
    ) -> str:
        """Claude CLI を呼び出して raw stdout 文字列を返す内部メソッド。

        エラー時はエラーメッセージ文字列を返す（例外は送出しない）。

        Args:
            batch_context: ToolExecutor の挙動切り替えフラグ。指定すると CHOTGOR_BATCH_CONTEXT
                環境変数として MCP サーバーへ渡る（generate_with_tools 経由のみ使用）。
            default_origin: 記憶/スレッド保存時の origin ラベル（"real" / "usual" / "interlude"）。
                "real" 以外なら CHOTGOR_DEFAULT_ORIGIN として MCP サーバーへ伝搬される。
            mcp_enabled: False なら Chotgor MCP を接続せずに起動する（_build_cli_args 参照）。
        """
        conversation = _format_conversation(messages, self.character_name, self.user_label)
        image_blocks = _extract_latest_images(messages)
        stdin_bytes = _build_stdin_payload(conversation, image_blocks)

        sys_file = tempfile.NamedTemporaryFile(
            mode="w", suffix=".txt", delete=False, encoding="utf-8"
        )
        sys_file.write(system_prompt)
        sys_file.close()

        self._log_request({
            "system_prompt": system_prompt,
            "conversation": conversation,
            "images": len(image_blocks),
        })

        try:
            result = await _run_claude(sys_file.name, stdin_bytes, model=self.model, effort=self.thinking_level, env=self._make_env(batch_context=batch_context, default_origin=default_origin), allowed_tools=self.allowed_tools, mcp_enabled=mcp_enabled)

            if result.returncode != 0:
                err_msg = result.stderr.decode("utf-8", errors="replace")
                out_msg = result.stdout.decode("utf-8", errors="replace")
                # generate_with_tools が `raw.startswith("[Error:")` で LLMApiError へ
                # 変換するため、プレフィクスを必ず `[Error:` に揃える。
                # stdout の先頭は起動時の init 行（数 KB）で埋まり、失敗理由が載る result 行は
                # 末尾に来る。先頭だけ残すと理由が読めないので末尾を残す。
                err = (
                    f"[Error: Claude Code exited with code {result.returncode}\n"
                    f"STDERR: {err_msg[-1000:]}\nSTDOUT(末尾): {out_msg[-3000:]}]"
                )
                self._log_error(err)
                return err

            raw_stdout = result.stdout.decode("utf-8", errors="replace")
            self._log_response(raw_stdout)
            self._record_usage_from_raw(raw_stdout)
            return raw_stdout

        except FileNotFoundError:
            err = (
                "[Error: claude CLI が見つかりません。"
                "Claude Code がインストール・認証済みか確認してください]"
            )
            self._log_error(err)
            return err
        except Exception as e:
            import traceback
            err = f"[Error: {type(e).__name__}: {e}\n{traceback.format_exc()}]"
            self._log_error(err)
            return err
        finally:
            try:
                os.unlink(sys_file.name)
            except Exception:
                pass

    async def generate(self, system_prompt: str, messages: list[dict]) -> str:
        """Claude CLI を呼び出してテキスト応答を返す（ツール無しの単発問い合わせ）。

        generate() は「ツールを使わせない問い合わせ」の契約であり、呼び出し側
        （ask_character・ambience judge・計器判定・GM 予定生成・翻訳）はいずれも
        応答テキストのパース結果だけを使う。それらの経路は provider へ character_id を
        渡さないため MCP ツールを呼んでも必ず失敗する。使えない手を見せて空振らせない
        よう、MCP を閉じて起動する（mcp_enabled=False）。
        ツールが要る問い合わせは ask_character_with_tools → generate_with_tools を使う。
        """
        from backend.providers.base import LLMApiError

        raw = await self._run_generate_raw(system_prompt, messages, mcp_enabled=False)
        # エラー文字列を _parse_stream_json に通すと空文字になり、呼び出し側が「空の応答」と
        # 取り違える（Chronicle が null＝変更なしと読み、当日会話を処理済みにした実例 2026-12-10）。
        if raw.startswith("[Error:"):
            raise LLMApiError(raw)
        return _parse_stream_json(raw)

    async def generate_stream(self, system_prompt: str, messages: list[dict]):
        """Claude CLI からテキストチャンクをストリーミングで取得する（MCP ツール付き）。"""
        async for chunk_type, content in self._stream_typed(system_prompt, messages, self._make_env()):
            if chunk_type == "text":
                yield content
            elif chunk_type == "error":
                yield content
                break

    async def generate_stream_typed(self, system_prompt: str, messages: list[dict]):
        """Claude CLIからthinkingブロックを含む型付きチャンクをストリーミングで取得する。

        ("thinking", text) / ("text", text) をトークン差分単位で yield する。
        プロセス起動失敗・非ゼロ終了などのエラーは ("error", msg) として yield する。
        呼び出し側は ("error", ...) を出力に積まず、状況に応じて UI 表示・蒸留スキップ
        などの分岐を行う。

        ツールを渡さない契約なので generate() と同じく MCP を閉じて起動する。
        閉じないとシナリオ GM・あらすじ生成にも Chotgor MCP のツール一覧が見え、
        character_id 不在で必ず失敗する手を見せてしまう（_build_cli_args 参照）。
        """
        async for item in self._stream_typed(system_prompt, messages, self._make_env(), mcp_enabled=False):
            yield item

    async def generate_with_tools_stream(
        self,
        system_prompt: str,
        messages: list[dict],
        tool_executor,
    ):
        """generate_with_tools のストリーミング版（1on1 の逐次表示用）。

        ツールは CLI 内部の MCP ループが回すため、Python 側でやることは
        generate_with_tools と同じく env（batch_context / origin）の受け渡しだけ。
        戻り値の代わりに generate_stream_typed と同形式の型付きチャンクを yield する。
        エラーは例外ではなく ("error", msg) で通知する。
        """
        batch_context = getattr(tool_executor, "batch_context", None) if tool_executor else None
        default_origin = getattr(tool_executor, "default_origin", "real") if tool_executor else "real"
        env = self._make_env(batch_context=batch_context, default_origin=default_origin)
        async for item in self._stream_typed(system_prompt, messages, env):
            yield item

    async def _stream_typed(
        self, system_prompt: str, messages: list[dict], env: dict, mcp_enabled: bool = True,
    ):
        """CLI を Popen で起動し、stream-json を行単位で読んで型付きチャンクを yield する。

        stream 系3メソッドの共通実装。チャンクの切り出しは _StreamChunkParser 参照。
        """
        conversation = _format_conversation(messages, self.character_name, self.user_label)
        image_blocks = _extract_latest_images(messages)
        stdin_bytes = _build_stdin_payload(conversation, image_blocks)

        # system_prompt はコマンドライン引数ではなく一時ファイル経由で渡す
        # （_build_cli_args docstring 参照。長大な GM プロンプトが Windows の
        # コマンドライン長上限に達すると FileNotFoundError に化ける罠がある）。
        sys_file = tempfile.NamedTemporaryFile(
            mode="w", suffix=".txt", delete=False, encoding="utf-8"
        )
        sys_file.write(system_prompt)
        sys_file.close()

        import threading

        queue: asyncio.Queue = asyncio.Queue()
        loop = asyncio.get_running_loop()

        self._log_request({
            "system_prompt": system_prompt,
            "conversation": conversation,
            "images": len(image_blocks),
        })

        def run():
            """subprocess.Popenでstream-json出力を行単位で読み、型付きチャンクをキューへ送信する。"""
            raw_lines: list[str] = []  # 全NDJSONイベント行（ツール呼び出し含む、ログ用）
            parser = _StreamChunkParser()
            try:
                proc, pre_lines = _spawn_cli_mcp_guarded(
                    _build_cli_args(sys_file.name, self.model, self.thinking_level, self.allowed_tools, mcp_enabled),
                    stdin_bytes,
                    env,
                )

                for line in _cli_output_lines(proc, pre_lines):
                    raw_lines.append(line)
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    for chunk in parser.feed(event):
                        safe_loop_call(loop, queue.put_nowait, chunk)

                proc.wait()
                if proc.returncode != 0:
                    err = proc.stderr.read().decode("utf-8", errors="replace")
                    # stderr が空で終わることが多い。失敗理由は stdout 最後の result 行に載るので添える
                    tail = raw_lines[-1][-1500:] if raw_lines else ""
                    safe_loop_call(
                        loop, queue.put_nowait,
                        RuntimeError(
                            f"Claude CLI exited with code {proc.returncode}: {err[-500:]}"
                            + (f" / last_event: {tail}" if tail else "")
                        )
                    )
            except FileNotFoundError:
                safe_loop_call(
                    loop, queue.put_nowait,
                    RuntimeError("claude CLI が見つかりません。Claude Code がインストール・認証済みか確認してください")
                )
            except Exception as e:
                safe_loop_call(loop, queue.put_nowait, RuntimeError(str(e)))
            finally:
                # ツール呼び出しを含む全NDJSONイベント行をログに記録する。
                # テキストのみだとtool_useブロックが欠落してログUIにバッジが表示されない。
                raw_joined = "\n".join(raw_lines)
                self._log_response(raw_joined)
                # contextvars は ctx.run でコピー済みのため、このスレッドからの記録でも
                # feature / target / request_id が正しく付く。
                self._record_usage_from_raw(raw_joined)
                try:
                    os.unlink(sys_file.name)
                except Exception:
                    pass
                safe_loop_call(loop, queue.put_nowait, None)

        ctx = contextvars.copy_context()
        threading.Thread(target=lambda: ctx.run(run), daemon=True).start()

        while True:
            item = await queue.get()
            if item is None:
                break
            if isinstance(item, RuntimeError):
                # CLI 非ゼロ終了・claude 不在・想定外例外を「エラー」型 chunk として通知する。
                # synopsis 蒸留や履歴蓄積に混入させず、呼び出し側が個別に表示・記録する。
                yield ("error", f"[Claude CLI error: {item}]")
                break
            yield item


async def _run_claude(
    sys_path: str,
    stdin_bytes: bytes,
    model: str = "",
    effort: str = "default",
    env: dict | None = None,
    allowed_tools: dict | None = None,
    mcp_enabled: bool = True,
) -> subprocess.CompletedProcess:
    """Run claude CLI in a thread (Windows asyncio SelectorEventLoop workaround).

    env が None の場合は _clean_env() をフォールバックとして使用する。
    mcp_enabled=False なら Chotgor MCP を接続せずに起動する（_build_cli_args 参照）。
    sys_path は既に system prompt を書き込み済みの一時ファイルなので、内容を
    読み込み直さずそのまま --system-prompt-file へ渡す（_build_cli_args 参照）。
    stdin_bytes は _build_stdin_payload が組み立てた stream-json（NDJSON 1行）。
    """
    if env is None:
        env = _clean_env()

    def run():
        import threading

        proc, pre_lines = _spawn_cli_mcp_guarded(
            _build_cli_args(sys_path, model, effort, allowed_tools, mcp_enabled),
            stdin_bytes,
            env,
        )
        # stderr は別スレッドで並行に読み切る（stdout 全読み中のパイプ詰まり防止）
        stderr_chunks: list[bytes] = []
        drainer = threading.Thread(
            target=lambda: stderr_chunks.append(proc.stderr.read()), daemon=True
        )
        drainer.start()
        rest = proc.stdout.read().decode("utf-8", errors="replace")
        proc.wait()
        drainer.join()
        stdout_text = "\n".join(pre_lines + ([rest] if rest else []))
        return subprocess.CompletedProcess(
            proc.args,
            proc.returncode,
            stdout_text.encode("utf-8"),
            b"".join(stderr_chunks),
        )

    return await asyncio.to_thread(run)


# ターン注釈を包むタグ。request_builder.TURN_CONTEXT_OPEN/CLOSE と同じ値でなければならない
# （providers から services を import すると依存が逆流するため複製している。
# 一致は tests/test_claude_cli_format.py で検証）。
_TURN_CONTEXT_OPEN = "<turn_context>"
_TURN_CONTEXT_CLOSE = "</turn_context>"


def _content_text(content) -> str:
    """OpenAI 形式の content（文字列 or マルチパート）からテキストだけを連結して返す。"""
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(item.get("text", ""))
        return "".join(parts)
    return str(content or "")


def _format_latest_turn(text: str, user_tag: str) -> str:
    """最新 user メッセージをユーザ発言部分と `<turn_context>` 部分に分けて整形する。

    ターン注釈は append_turn_annotation で本文末尾へ連結されて届くため、最後の
    `<turn_context>` の手前だけをユーザ発言として `<user_tag>` で包む。手前が空
    （発話予約の単独発火など Chotgor 由来の文脈だけのターン）ならユーザタグは付けない。

    落とし穴: ユーザ発言そのもの（ガイド文書の貼り付け・テキスト添付等）に
    `<turn_context>` という文字列が含まれうる。最初の出現で切ると発言の後半が
    文脈ブロック扱いになり誤帰属するため、末尾が `</turn_context>` で閉じている
    ときだけ、末尾から連続する注釈ブロック（合成注釈＋通常注釈の2連など）の
    先頭で分割する。
    """
    idx = -1
    if text.rstrip().endswith(_TURN_CONTEXT_CLOSE):
        idx = text.rfind(_TURN_CONTEXT_OPEN)
        while idx > 0 and text[:idx].rstrip().endswith(_TURN_CONTEXT_CLOSE):
            prev = text.rfind(_TURN_CONTEXT_OPEN, 0, idx)
            if prev == -1:
                break
            idx = prev
    if idx == -1:
        spoken, context = text, ""
    else:
        spoken, context = text[:idx], text[idx:]
    spoken = spoken.strip()
    parts = []
    if spoken:
        parts.append(f"<{user_tag}>{spoken}</{user_tag}>")
    if context.strip():
        parts.append(context.strip())
    return "\n\n".join(parts)


def _format_conversation(
    messages: list[dict], character_name: str = "", user_label: str = ""
) -> str:
    """Convert OpenAI-format messages to a text prompt for the Claude CLI.

    XMLタグ形式を使う。"User: / Assistant:" のようなプレーンテキスト形式だと
    LLMがそのパターンを応答の中で継続してしまうため。
    キャラクターのロールはキャラクター名（なければ 'character'）で表現し、
    'assistant' という汎用ロール名をLLMに見せない（Chotgor哲学）。

    user_label を渡すと（1on1）、ユーザ側もその呼称のタグで包み、最新発言も
    タグ付けして `<turn_context>` と分ける。タグ＝話者で揃えて発話者の取り違えを防ぐ
    （docs/spec/ARCHITECTURE.md「会話テキストは『タグ＝話者』で揃える」）。
    空なら旧形式（履歴は `<human>`・最新は素通し）。バッチ問い合わせの user ロールは
    ユーザ本人ではなく Chotgor なので、ユーザ名で包むと逆に誤帰属になるため。
    """
    char_tag = character_name.strip() if character_name.strip() else "character"
    user_tag = (user_label or "").strip()

    if not messages:
        return ""

    history_parts = []
    for msg in messages[:-1]:
        role = msg.get("role", "")
        text_content = _content_text(msg.get("content"))
        if role == "system":
            continue
        if role == "user":
            tag = user_tag or "human"
            history_parts.append(f"<{tag}>{text_content}</{tag}>")
        elif role == "assistant":
            history_parts.append(f"<{char_tag}>{text_content}</{char_tag}>")

    last_text = _content_text(messages[-1].get("content", ""))
    if user_tag:
        last_text = _format_latest_turn(last_text, user_tag)

    if history_parts:
        history = "\n".join(history_parts)
        return f"<history>\n{history}\n</history>\n\n{last_text}"
    return last_text


# Anthropic API が受け付ける画像 media_type。これ以外（image/bmp 等）は
# ブロック化せず捨てる（送っても API 側で弾かれ、ターンごと失敗するため）。
_SUPPORTED_IMAGE_MEDIA_TYPES = {"image/jpeg", "image/png", "image/gif", "image/webp"}

# services/chat/content.py が組み立てる OpenAI vision 形式の data URL。
_DATA_URL_RE = re.compile(r"^data:(image/[\w.+-]+);base64,(.+)$", re.S)


def _extract_latest_images(messages: list[dict]) -> list[dict]:
    """最新ターンの添付画像を Anthropic の image ブロック列へ変換する。

    走査対象は末尾メッセージのみ。過去ターンの画像まで毎回載せるとターンごとの
    再送になり、画像トークン（おおよそ 幅×高さ÷750）でサブスクのレート枠を
    急速に食う。「今見せられたもの」だけを渡す方針。

    data URL 以外・Anthropic 非対応の media_type は黙って捨てる。
    """
    if not messages:
        return []
    content = messages[-1].get("content")
    if not isinstance(content, list):
        return []

    blocks: list[dict] = []
    for item in content:
        if not isinstance(item, dict) or item.get("type") != "image_url":
            continue
        matched = _DATA_URL_RE.match((item.get("image_url") or {}).get("url", ""))
        if not matched or matched.group(1) not in _SUPPORTED_IMAGE_MEDIA_TYPES:
            continue
        blocks.append({
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": matched.group(1),
                "data": matched.group(2),
            },
        })
    return blocks


def _build_stdin_payload(conversation: str, image_blocks: list[dict]) -> bytes:
    """CLI の stdin へ流す stream-json（NDJSON 1行）を組み立てる。

    ``--input-format stream-json`` が受け付けるのは user メッセージのみで、
    キャラクター側のターンをイベントとして流し込むことはできない。よって会話履歴は
    従来どおり _format_conversation で1本のテキストにまとめて text ブロックへ入れ、
    その後ろに最新ターンの画像ブロックを並べる。
    """
    content: list[dict] = [{"type": "text", "text": conversation}]
    content.extend(image_blocks)
    event = {"type": "user", "message": {"role": "user", "content": content}}
    return (json.dumps(event, ensure_ascii=False) + "\n").encode("utf-8")
