"""LLMプロバイダーの基底クラスと共通デコレータ。"""

from __future__ import annotations

import functools
import inspect
from typing import TYPE_CHECKING, Any

from backend.lib.debug_logger import logger

if TYPE_CHECKING:
    from backend.character_actions.executor import ToolExecutor, ToolTurnResult


class LLMApiError(Exception):
    """プロバイダーのAPI呼び出しが失敗したことを示す例外。

    str(e) はそのままユーザ向けに表示できる形式（"[Error: ...]"）で格納される。
    バッチ処理（ask_character_with_tools など）ではこの例外をキャッチして
    フォールバック処理へ分岐する。
    チャットサービスでは except LLMApiError として個別にハンドリングすること。
    """


def safe_loop_call(loop, callback, *args) -> None:
    """asyncio イベントループへスレッドセーフに callback をスケジュールする防御版。

    本番では asyncio ループが close されるのはプロセス終了時のみだが、pytest では
    各テストごとに event loop が作り直されて閉じられる。ストリーミングプロバイダの
    子スレッドが run() の finally まで生き残ると、すでに close された loop へ
    `call_soon_threadsafe` を呼んで RuntimeError を吐き、
    PytestUnhandledThreadExceptionWarning が出る。テスト内容としては成功している
    にも関わらず warning だけが残るのを避けるため、close 済み loop への呼び出しは
    黙って捨てる。
    """
    try:
        loop.call_soon_threadsafe(callback, *args)
    except RuntimeError:
        # loop が既に閉じている（テストteardownでメインが先に終了したケース）
        return


def _api_guard(package: str):
    """パッケージのインポートとAPIキーの確認を行うデコレータ。

    - async generator → エラーを ("error", msg) でyieldしてreturn
      （typed stream 規約。type=="error" は呼び出し側が「出力に含めない／
        synopsis などへ書き込まない」と扱える明示シグナル）
    - 通常のasync関数 → エラー文字列を返す（"[Error: ...]" 形式）

    クラス属性 `_API_SETTINGS_KEY` からAPIキーの設定名を動的に取得する。
    これによりサブクラスがクラス属性を上書きするだけで正しいキー名を使える。
    """
    def decorator(fn):
        if inspect.isasyncgenfunction(fn):
            @functools.wraps(fn)
            async def gen_wrapper(self, *args, **kwargs):
                try:
                    __import__(package)
                except ImportError:
                    yield (
                        "error",
                        f"[Error: {package} パッケージがインストールされていません。"
                        f"pip install {package} を実行してください]",
                    )
                    return
                if hasattr(self, "api_key") and not self.api_key:
                    key = getattr(self, "_API_SETTINGS_KEY", "api_key")
                    yield (
                        "error",
                        f"[Error: {key} が設定されていません。Settings ページで設定してください]",
                    )
                    return
                async for item in fn(self, *args, **kwargs):
                    yield item
            return gen_wrapper
        else:
            @functools.wraps(fn)
            async def wrapper(self, *args, **kwargs):
                try:
                    __import__(package)
                except ImportError:
                    return (
                        f"[Error: {package} パッケージがインストールされていません。"
                        f"pip install {package} を実行してください]"
                    )
                if hasattr(self, "api_key") and not self.api_key:
                    key = getattr(self, "_API_SETTINGS_KEY", "api_key")
                    return f"[Error: {key} が設定されていません。Settings ページで設定してください]"
                return await fn(self, *args, **kwargs)
            return wrapper
    return decorator


def _api_guard_tool_turn(package: str):
    """パッケージのインポートとAPIキーの確認を行うデコレータ（ToolTurnResult返却用）。

    エラー時は ToolTurnResult(text=エラーメッセージ, tool_calls=[]) を返す。
    クラス属性 `_API_SETTINGS_KEY` からAPIキーの設定名を動的に取得する。
    """
    def decorator(fn):
        @functools.wraps(fn)
        async def wrapper(self, *args, **kwargs):
            from backend.character_actions.executor import ToolTurnResult

            try:
                __import__(package)
            except ImportError:
                msg = (
                    f"[Error: {package} パッケージがインストールされていません。"
                    f"pip install {package} を実行してください]"
                )
                return ToolTurnResult(text=msg, tool_calls=[], error=True)
            if hasattr(self, "api_key") and not self.api_key:
                key = getattr(self, "_API_SETTINGS_KEY", "api_key")
                msg = f"[Error: {key} が設定されていません。Settings ページで設定してください]"
                return ToolTurnResult(text=msg, tool_calls=[], error=True)
            return await fn(self, *args, **kwargs)
        return wrapper
    return decorator


class BaseLLMProvider:
    """すべてのLLMプロバイダーが継承する抽象基底クラス。"""

    PROVIDER_ID: str = ""
    DEFAULT_MODEL: str = ""
    REQUIRES_API_KEY: bool = True
    # True のプロバイダーは _tool_turn() と _extend_messages_with_results() を実装し、
    # タグ方式ではなくtool-use（function calling）で記憶を操作する。
    SUPPORTS_TOOLS: bool = False
    # True なら SUPPORTS_TOOLS 経路でも generate_with_tools_stream()（型付きチャンクを
    # 逐次 yield）を持ち、1on1 はそちらで本文を逐次表示する。ツールループが外部で完結する
    # claude_cli のみ。in-process ループのプロバイダーは従来どおり一括。
    STREAMS_TOOL_TURNS: bool = False
    # このプロバイダーが受け取れる添付種別（lib/attachments.attachment_kind の戻り値）。
    # UI の入口ガード（FileDialog の accept）と送信時検証の唯一の根拠。
    # 既定は画像とテキスト（テキストは本文へ展開するのでモデルを問わない）。
    # 音声を渡せるのは実測で Gemini だけ。
    SUPPORTED_ATTACHMENT_KINDS: set[str] = {"image", "text"}
    # コンテキスト別追加ツール（Anthropic 形式・character_actions/context_tools.py の判定結果）。
    # create_provider() がインスタンスへ代入で注入する（クラス属性は既定の空。
    # in-place で mutate しないこと — 全インスタンス共有のため）。
    # tool-use プロバイダーは _tool_turn() で基本セットへ連結して使う。
    extra_tools: list[dict] = []
    # _api_guard / _api_guard_tool_turn デコレータがエラーメッセージで参照するキー名。
    # サブクラスで上書きすることで、継承先でも正しいキー名のエラーが出る。
    _API_SETTINGS_KEY: str = "api_key"

    @classmethod
    def supports_tools_for_preset(cls, model_id: str) -> bool:
        """指定モデルIDで tool-use を使えるかをクラスメソッドで判定する。

        デフォルトはクラス属性 SUPPORTS_TOOLS をそのまま返す。
        モデルごとに tool-use サポートが分かれるプロバイダー（さくらの AI Engine など）は
        本メソッドをオーバーライドして model_id を見て判定する。

        プロバイダーインスタンスを生成せずに判定できるため、
        「準備フェーズで tool 方式 / タグ方式の分岐を決めたい」用途で使う。
        """
        return cls.SUPPORTS_TOOLS

    # デバッグログのファイル名に使用するプリセット名。
    # create_provider() 経由でインスタンス生成後に設定される。
    # 未設定の場合は PROVIDER_ID にフォールバックする。
    preset_name: str = ""

    def _log_request(self, params: Any) -> None:
        """プロバイダーAPIへのリクエストパラメータをデバッグログに記録する。"""
        if not self.PROVIDER_ID:
            raise ValueError(f"{self.__class__.__name__} が PROVIDER_ID を設定していません")
        logger.log_provider_request(self.preset_name or self.PROVIDER_ID, params)

    def _log_response(self, data: Any) -> None:
        """プロバイダーAPIからのレスポンスをデバッグログに記録する。"""
        if not self.PROVIDER_ID:
            raise ValueError(f"{self.__class__.__name__} が PROVIDER_ID を設定していません")
        logger.log_provider_response(self.preset_name or self.PROVIDER_ID, data)

    def _log_error(self, error: str) -> None:
        """プロバイダーAPIのエラーをレスポンスファイルとして記録する。

        _log_request が呼ばれた後に例外が発生した場合、レスポンスファイルが
        存在しないとログビューアでエラー判別ができない。
        _log_response をエラー文字列で呼び出すことで対応する Response ファイルを作成する。

        Args:
            error: エラー内容の文字列（プロバイダーが返すエラーメッセージ）。
        """
        self._log_response(error)

    @classmethod
    def from_config(cls, model: str, settings: dict, **kwargs) -> "BaseLLMProvider":
        """ファクトリメソッド。サブクラスが各自の設定キーを使って初期化する。"""
        raise NotImplementedError(f"{cls.__name__}.from_config() is not implemented")

    @classmethod
    async def list_models(cls, settings: dict) -> list[dict]:
        """利用可能なモデル一覧を [{id, name}] 形式で返す。

        APIキー未設定・取得不可の場合は空リストを返す。
        サブクラスはAPIが存在するプロバイダーのみオーバーライドすること。
        """
        return []

    @classmethod
    async def list_embedding_models(cls, settings: dict) -> list[dict]:
        """利用可能なEmbeddingモデル一覧を [{id, name}] 形式で返す。

        APIキー未設定・取得不可の場合は空リストを返す。
        Embeddingをサポートするプロバイダーのみオーバーライドすること。
        """
        return []

    async def generate(self, system_prompt: str, messages: list[dict]) -> str:
        """LLMから応答テキストを生成する（一括返却）。

        Args:
            system_prompt: build_system_prompt() で構築済みのシステムプロンプト。
            messages: {"role": str, "content": str} 形式の辞書リスト（user/assistantのみ）。

        Returns:
            キャラクターの応答テキスト。
        """
        raise NotImplementedError

    async def generate_stream(self, system_prompt: str, messages: list[dict]):
        """ストリーミング生成。デフォルト実装はgenerate()の結果を一括でyield。

        サブクラスでオーバーライドすることでトークン単位のストリーミングが可能になる。
        """
        yield await self.generate(system_prompt, messages)

    async def generate_stream_typed(self, system_prompt: str, messages: list[dict]):
        """型付きチャンクのストリーミング生成。

        思考ブロック（ThinkingBlock）・通常テキスト・エラーを区別してyieldする。
        デフォルト実装はgenerate_stream()を ("text", chunk) 形式でラップする。
        サブクラスでオーバーライドすることで思考ブロック・エラーも個別にyieldできる。

        Yields:
            tuple[str, str]: (type, content) 形式。
                type == "text"    : 通常の応答テキスト。
                type == "thinking": 思考ブロック（ThinkingBlock）のテキスト。
                type == "error"   : プロバイダ側で発生したエラー（APIキー未設定・
                                    パッケージ未インストール・SDK例外・サーバ側エラー応答等）。
                                    呼び出し側はこの type を受け取ったら、それを蓄積対象
                                    から外して状況に応じて UI 表示／永続化スキップ等の
                                    分岐を行う（synopsis 蒸留など「失敗時に上書きしては
                                    いけない」処理は即時中断する）。
        """
        async for chunk in self.generate_stream(system_prompt, messages):
            yield ("text", chunk)

    async def generate_with_tools(
        self,
        system_prompt: str,
        messages: list[dict],
        tool_executor: "ToolExecutor",
    ) -> tuple[str, str]:
        """tool-use（function calling）を使って記憶を操作しながら生成する。

        SUPPORTS_TOOLS = True のプロバイダーは _tool_turn() と
        _extend_messages_with_results() を実装することで、このループを利用できる。

        ループ構造:
            1. _tool_turn() でLLMを1ターン呼び出す
            2. ToolExecutorで各ツールを実行し結果を収集する
            3. _extend_messages_with_results() でメッセージリストを拡張する
            4. tool_calls がなくなるまで繰り返す

        Args:
            system_prompt: 構築済みのシステムプロンプト。
            messages: {"role": str, "content": str} 形式の辞書リスト。
            tool_executor: ツール呼び出しを実行するexecutorインスタンス。

        Returns:
            (text, thinking) のタプル。
            text: キャラクターの最終応答テキスト（ツール呼び出し行は含まない）。
            thinking: 思考ブロックのテキスト（空文字列は思考なし）。
        """
        api_messages = [m for m in messages if m.get("role") in ("user", "assistant")]
        full_text = ""
        full_thinking = ""

        while True:
            result = await self._tool_turn(system_prompt, api_messages)
            if result.error:
                # API認証失敗・パッケージ未インストール等の致命的エラー。
                # チャットサービスは except LLMApiError でハンドリングする。
                raise LLMApiError(result.text)
            full_text += result.text
            full_thinking += result.thinking

            if not result.tool_calls:
                break

            # ツールを実行して結果を収集する
            results = {
                tc.id: await tool_executor.aexecute(tc.name, tc.input)
                for tc in result.tool_calls
            }

            # プロバイダー固有のフォーマットでメッセージリストを拡張する
            api_messages = self._extend_messages_with_results(api_messages, result, results)

        return full_text, full_thinking

    async def _tool_turn(
        self, system_prompt: str, messages: list[dict]
    ) -> "ToolTurnResult":
        """1ターンのLLM呼び出し（ツール付き）。SUPPORTS_TOOLS=Trueのプロバイダーが実装する。

        Args:
            system_prompt: 構築済みのシステムプロンプト。
            messages: 現在の会話メッセージリスト（プロバイダー固有フォーマット）。

        Returns:
            テキスト・正規化ツール呼び出し・生レスポンスを含む ToolTurnResult。
        """
        raise NotImplementedError(f"{self.__class__.__name__}._tool_turn() is not implemented")

    def _extend_messages_with_results(
        self,
        messages: list[dict],
        turn_result: "ToolTurnResult",
        results: dict[str, str],
    ) -> list[dict]:
        """ツール実行結果をメッセージリストに追加する。SUPPORTS_TOOLS=Trueのプロバイダーが実装する。

        Args:
            messages: 現在の会話メッセージリスト。
            turn_result: 直前の _tool_turn() の結果（生レスポンスを含む）。
            results: {tool_call_id: result_text} 形式のツール実行結果 dict。

        Returns:
            アシスタントメッセージとツール結果メッセージを追加した新しいメッセージリスト。
        """
        raise NotImplementedError(
            f"{self.__class__.__name__}._extend_messages_with_results() is not implemented"
        )
