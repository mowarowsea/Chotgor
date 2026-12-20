"""ChatFlow — 1キャラ1ターン分のLLM呼び出し+ツール実行の経路オーケストレーション。

旧 ChatService の処理本体を 1on1 / シナリオ PC モード / うつつ PC ターンで
共通利用できる形に抽出した。「次のターンが誰か」「履歴をどう持つか」は
呼び出し側（services/chat、services/scenario_chat）の責務であり、本クラスは
1 ターン分の LLM 呼び出しと付帯処理だけに集中する。

Architecture:
  Adapter / Scenario Loop → ChatFlow → LLM provider

パッケージ内の分業:
  - preparation.py  : ターン前処理（想起・WM・URL fetch・プロンプト構築）→ PreparedContext
  - flow.py（本体） : tool-use 経路／タグ経路のディスパッチ、power_recall の再帰
  - ambience_flow.py: ターン完了後の なりゆき判定・疲労離席の起動

後方互換: `backend.services.chat.service.ChatService` は本クラスの別名として
そのまま使える（services/chat/service.py が再エクスポート）。
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import replace

_log = logging.getLogger(__name__)

from backend.lib.debug_logger import logger
from backend.character_actions.anticipator import extract_anticipation
from backend.character_actions.intent_settler import (
    apply_intent_marks,
    extract_intent_marks,
)
from backend.services.memory.manager import InscribedMemoryManager
from backend.services.memory.working_memory_manager import WorkingMemoryManager
from backend.providers.base import LLMApiError
from backend.lib.tag_parser import StreamingTagStripper
from backend.lib.tool_event_recorder import record_tool_event
from backend.character_actions.executor import ToolExecutor
from backend.services.chat.models import ChatRequest, Message
from backend.character_actions.recaller import Recaller, format_power_recall_turn
from backend.services.chat_flow.preparation import (
    PreparedContext,
    extract_text_content,
    prepare_context,
)
from backend.services.chat_flow.ambience_flow import (
    launch_ambience_tasks,
    run_ambience_detection,
)

__all__ = [
    "ChatFlow",
    "PreparedContext",
    "extract_text_content",
    "prepare_context",
    "run_ambience_detection",
]


class ChatFlow:
    def __init__(
        self,
        memory_manager: InscribedMemoryManager,
        working_memory_manager: WorkingMemoryManager | None = None,
    ) -> None:
        """ChatFlow を初期化する。

        Args:
            memory_manager: 長期記憶の読み書きを担うマネージャー。
            working_memory_manager: ワーキングメモリ（スレッド）の読み書きを担うマネージャー。
                                    None の場合はワーキングメモリ注入をスキップする。
        """
        self.memory_manager = memory_manager
        self.working_memory_manager = working_memory_manager

    # --- 内部ヘルパー ---

    async def _relay_typed_stream(self, stream, request: ChatRequest, label: str, out: dict):
        """プロバイダの型付きストリームをマーカー除去しながら中継する（タグ方式／ツール方式共用）。

        結果は out に積む: ``full_text`` = マーカー込みの生テキスト（後段のタグ抽出用）、
        ``error`` = プロバイダ由来エラー文言（無ければ None）。エラー文言は発話ではないので
        text には積まず、呼び出し側が provider_error として流す。例外はそのまま送出する。
        """
        stripper = StreamingTagStripper()
        out["full_text"] = ""
        out["error"] = None
        async for chunk_type, content in stream:
            if chunk_type == "thinking":
                yield ("thinking", content)
            elif chunk_type == "text":
                out["full_text"] += content
                safe_chunk = stripper.feed(content)
                if safe_chunk:
                    yield ("text", safe_chunk)
            elif chunk_type == "error":
                out["error"] = content or "[provider error]"
                _log.warning(
                    "LLM provider エラー（%s）char=%s@%s: %s",
                    label,
                    request.character_name,
                    request.current_preset_name or request.provider,
                    (content or "")[:300],
                )
                break
        # エラーで打ち切った場合も、そこまでに届いていた発話は取りこぼさない
        remaining = stripper.flush()
        if remaining:
            yield ("text", remaining)

    def _log_debug(self, label: str, request: ChatRequest, messages: list[dict], clean_text: str) -> None:
        """LLM呼び出しの操作ログを出力する。char_label は {name}@{preset} 形式で出力する。"""
        char_label = f"{request.character_name}@{request.current_preset_name or request.provider}"
        _log.info(
            "%s char=%s provider=%s model=%s messages=%d response_chars=%d",
            label, char_label, request.provider, request.model or "(default)",
            len(messages), len(clean_text),
        )

    # --- 公開メソッド ---

    async def execute(self, request: ChatRequest) -> str:
        """LLMにディスパッチして応答テキストを返す。SSEを知らない。

        退席タグ・ツールが検出された場合も、退席メッセージをテキストに含めてそのまま返す。
        （OpenWebUI non-stream 向け: セッション終了の永続化はここでは行わない）
        """
        ctx = await prepare_context(self.memory_manager, self.working_memory_manager, request)

        # ツール実行の唯一の関門。SUPPORTS_TOOLS=True なら provider 内 tool-use ループから、
        # False ならタグ抽出後の apply_* メソッドから呼ばれ、どちらも同じ execute() を通って
        # 記録 (tool_call_events) も実装 (_dispatch) も一元化される。
        tool_executor = ToolExecutor(
            character_id=request.character_id,
            session_id=request.session_id,
            memory_manager=self.memory_manager,
            working_memory_manager=self.working_memory_manager,
            default_origin=request.default_origin,
            source_preset_id=request.current_preset_id,
        )
        if ctx.provider_impl.SUPPORTS_TOOLS:
            try:
                # thinking は非ストリーミングパスでは捨てる（execute はテキスト返却のみ）
                clean_text, _ = await ctx.provider_impl.generate_with_tools(ctx.system_prompt, ctx.messages, tool_executor)
            except LLMApiError as e:
                # str(e) は既に "[Error: ...]" 形式なのでそのまま返す
                _log.warning("LLM APIエラー（ツール方式）char=%s@%s: %s", request.character_name, request.current_preset_name or request.provider, e)
                return str(e)
            except Exception as e:
                _log.exception("LLM呼び出し失敗（ツール方式）char=%s@%s", request.character_name, request.current_preset_name or request.provider)
                return f"[Error: {type(e).__name__}: {e}]"
        else:
            try:
                response_text = await ctx.provider_impl.generate(ctx.system_prompt, ctx.messages)
            except Exception as e:
                _log.exception("LLM呼び出し失敗（タグ方式）char=%s@%s", request.character_name, request.current_preset_name or request.provider)
                return f"[Error: {type(e).__name__}: {e}]"

            # タグ方式は抽出だけして、実行は tool_executor.execute() 経由で記録までまとめて行う。
            clean_text = tool_executor.apply_all_tags(response_text)

        # 予想（ANTICIPATE_RESPONSE）タグは本文から除去する（この非ストリーミング経路では
        # 保存先が無いため抽出値は捨てるが、ユーザー向けテキストにタグを残さない）。
        clean_text, _ = extract_anticipation(clean_text)
        # 意図の決着タグも同様に除去する。副作用（意図への適用）はストリーミング経路が担い、
        # ここでは本文にタグを残さないことだけを保証する。
        clean_text, _ = extract_intent_marks(clean_text)

        logger.log_front_output(clean_text)
        self._log_debug("CHAT", request, ctx.messages, clean_text)

        return clean_text

    async def execute_stream(self, request: ChatRequest):
        """ストリーミングでLLMにディスパッチし、型付きチャンクをyieldする。

        Yields:
            tuple[str, Any]:
                ("inscribed_memories",      list[dict])          : 想起した記憶リスト（最初に1回だけyield）
                ("recall_error",  str)                  : 想起失敗時のUI表示メッセージ（失敗時のみ1回）
                ("thinking",      str)                  : 思考ブロック（リアルタイム）
                ("text",          str)                  : クリーンな応答テキスト（逐次対応プロバイダは
                                                          チャンク単位で複数回、それ以外は最後に1回）
                ("provider_error", str)                 : プロバイダ由来エラー（発生時のみ1回、直後に終了）

        ``provider_error`` はキャラクターの発話ではなく「応答が得られなかった」事実を表す。
        text に混ぜると呼び出し側がエラー文をそのまま発話として保存してしまうため、
        別種のチャンクとして流す。消費側の扱いは経路ごとに異なる:
          - 1on1（OneOnOneExecutor / OpenAI互換API）: 従来どおり text 相当で表示・保存する
            （履歴から消すと「無言の応答」になり追跡不能になるため）
          - シナリオ/うつつの PC ターン（pc_runner）: 例外へ変換し、発言ナシとして扱う
        """
        ctx = await prepare_context(self.memory_manager, self.working_memory_manager, request)

        # 想起した記憶を最初にyield
        all_recalled = ctx.recalled_identity + ctx.recalled
        if all_recalled:
            yield ("inscribed_memories", all_recalled)
        # 想起に失敗していたら、その旨を想起欄に表示するためのメッセージをyieldする
        if ctx.recall_error:
            yield ("recall_error", ctx.recall_error)
        # ワーキングメモリスレッドをyield。
        # 固定注入（emotion/body/relation）と heat 想起（task/topic）の両方を
        # まとめて送り、フロントの想起セクションに全スレッドを表示させる。id で重複排除する。
        working_memory_threads_payload: list[dict] = []
        _seen_thread_ids: set = set()
        for t in [*ctx.wm_fixed, *ctx.wm_recalled]:
            tid = t.get("id")
            if tid in _seen_thread_ids:
                continue
            _seen_thread_ids.add(tid)
            working_memory_threads_payload.append(t)
        if working_memory_threads_payload:
            yield ("working_memory_threads", working_memory_threads_payload)

        # タグ方式でリアルタイムストリーミングした場合 True。
        # True の場合、最終 yield ("text", clean_text) をスキップする。
        text_already_streamed = False

        # ツール実行の唯一の関門。SUPPORTS_TOOLS=True なら provider 内 tool-use ループから、
        # False ならタグ抽出後の apply_* メソッドから呼ばれ、どちらも同じ execute() を通る。
        tool_executor = ToolExecutor(
            character_id=request.character_id,
            session_id=request.session_id,
            memory_manager=self.memory_manager,
            working_memory_manager=self.working_memory_manager,
            default_origin=request.default_origin,
            source_preset_id=request.current_preset_id,
        )
        # ツール方式でも逐次表示できるプロバイダ（claude_cli: ツールループが CLI 内で
        # 完結するので本文をそのまま流せる）。
        if ctx.provider_impl.SUPPORTS_TOOLS and ctx.provider_impl.STREAMS_TOOL_TURNS:
            relay: dict = {}
            try:
                async for event in self._relay_typed_stream(
                    ctx.provider_impl.generate_with_tools_stream(ctx.system_prompt, ctx.messages, tool_executor),
                    request, "ツール方式", relay,
                ):
                    yield event
            except Exception as e:
                _log.exception("LLM呼び出し失敗（ツール方式）char=%s@%s", request.character_name, request.current_preset_name or request.provider)
                yield ("provider_error", f"[Error: {type(e).__name__}: {e}]")
                return
            if relay["error"] is not None:
                yield ("provider_error", relay["error"])
                return
            # タグ除去前の生テキスト。予想・意図決着タグは下の共通地点で抽出する。
            clean_text = relay["full_text"]
            text_already_streamed = True
        elif ctx.provider_impl.SUPPORTS_TOOLS:
            try:
                clean_text, thinking_text = await ctx.provider_impl.generate_with_tools(ctx.system_prompt, ctx.messages, tool_executor)
            except LLMApiError as e:
                # str(e) は既に "[Error: ...]" 形式なのでそのまま流す
                _log.warning("LLM APIエラー（ツール方式）char=%s@%s: %s", request.character_name, request.current_preset_name or request.provider, e)
                yield ("provider_error", str(e))
                return
            except Exception as e:
                _log.exception("LLM呼び出し失敗（ツール方式）char=%s@%s", request.character_name, request.current_preset_name or request.provider)
                yield ("provider_error", f"[Error: {type(e).__name__}: {e}]")
                return
            # 思考ブロックがあればテキスト本体より先にyieldする
            if thinking_text:
                yield ("thinking", thinking_text)
        else:
            relay = {}
            try:
                async for event in self._relay_typed_stream(
                    ctx.provider_impl.generate_stream_typed(ctx.system_prompt, ctx.messages),
                    request, "タグ方式", relay,
                ):
                    yield event
            except Exception as e:
                _log.exception("LLM呼び出し失敗（タグ方式）char=%s@%s", request.character_name, request.current_preset_name or request.provider)
                yield ("provider_error", f"[Error: {type(e).__name__}: {e}]")
                return
            if relay["error"] is not None:
                yield ("provider_error", relay["error"])
                return
            full_text = relay["full_text"]
            text_already_streamed = True

            # PowerRecall: Inscriber 等の後処理より先に実行し、検知したら即 return する。
            # request.power_recalled が非空の場合は再呼び出し中なので処理しない（ループ防止）。
            recaller = Recaller()
            pre_recall_text = recaller.power_recall_from_text(full_text)
            if recaller.recall_request is not None and not request.power_recalled:
                query, top_k = recaller.recall_request
                try:
                    power_recalled = await asyncio.to_thread(
                        self.memory_manager.power_recall,
                        request.character_id,
                        query,
                        top_k,
                    )
                    # タグ方式の power_recall はここが実際の実行箇所のため、
                    # （Recaller はタグ検出のみ）実行成否ごとここで記録する。
                    record_tool_event(
                        "power_recall", {"query": query, "top_k": top_k}, source="tag",
                    )
                except Exception as e:
                    logger.log_warning("PowerRecall", f"検索失敗 character={request.character_id}: {e}")
                    power_recalled = {}
                    record_tool_event(
                        "power_recall", {"query": query, "top_k": top_k},
                        status="error", error_message=f"{type(e).__name__}: {e}", source="tag",
                    )

                # キャラクターのターン終了 → Chotgor からの新ターンとして再呼び出しする。
                # assistant: pre_recall_text（キャラクターの発話途中）
                # user: Chotgor が検索結果を注入（新しいターン）
                chotgor_turn = format_power_recall_turn(power_recalled, query)
                new_messages = list(request.messages) + [
                    Message(role="assistant", content=pre_recall_text),
                    Message(role="user", content=chotgor_turn),
                ]
                recalled_request = replace(
                    request,
                    messages=new_messages,
                    power_recalled=power_recalled,  # ループ防止フラグとして使用
                )
                async for event in self.execute_stream(recalled_request):
                    yield event
                return

            # 後処理: マーカーの側効果処理（記憶保存・narrative彫り込み）
            # テキスト表示は済んでいるため、clean_text は副作用処理とログ用途にのみ使う。
            # タグ抽出後の実行は tool_executor 経由（記録まで一元化）。
            clean_text = tool_executor.apply_all_tags(full_text)

        # 予想（ANTICIPATE_RESPONSE）タグを抽出する。全プロバイダー一律タグのため、
        # tool-use 方式・タグ方式どちらの clean_text からも、この共通地点で1回だけ取り出す。
        # （power_recall の再帰時は再帰先で抽出済みのため、ここには到達しない）
        clean_text, anticipation = extract_anticipation(clean_text)
        # 予想はここで採用（末尾で yield → API 層が保存・次ターン注入）されるため、
        # 採用が確定したこの地点でツール実行イベントとして記録する。
        # 抽出だけして捨てる経路（非ストリーミング execute() 等）では記録しない。
        if anticipation:
            record_tool_event(
                "anticipate_response", {"content": anticipation}, source="anticipation",
            )

        # 意図の決着（INTENT_SETTLED / INTENT_FULFILLED）タグ。予想と同じく全プロバイダー
        # 一律タグなので、tool-use / タグ方式のどちらの clean_text からも同じ地点で取り出す。
        # settled は終端ではなく意図圧の起点リセット（めぐり §4.3）。
        clean_text, intent_marks = extract_intent_marks(clean_text)
        if intent_marks and request.character_id:
            sqlite_store = getattr(self.memory_manager, "sqlite", None)
            if sqlite_store is not None:
                try:
                    applied = apply_intent_marks(
                        sqlite_store, request.character_id, intent_marks
                    )
                except Exception:
                    _log.exception(
                        "意図の決着タグ適用に失敗 char=%s", request.character_id
                    )
                    applied = []
                for item in applied:
                    if not item.get("recorded", True):
                        continue  # 直近に区切り済みで封筒を足していない
                    record_tool_event(
                        f"intent_{item['kind']}",
                        {"intent_id": item["intent_id"], "content": item["description"]},
                        source="intent_mark",
                    )

        # FrontOutput は ambience タスク起動より前にログする。
        # asyncio.create_task はコンテキストをコピーするため、
        # FrontOutput のカウンターインクリメントが反映された状態で ambience を起動する。
        logger.log_front_output(clean_text)
        self._log_debug("CHAT stream", request, ctx.messages, clean_text)

        # なりゆき判定: ストリーム完了後にバックグラウンドタスクとして起動する。
        # 結果はDBに保存し、次リクエスト時の already_exited チェックで検知される。
        launch_ambience_tasks(self.memory_manager, request, ctx.messages, clean_text)

        if clean_text and not text_already_streamed:
            yield ("text", clean_text)

        # 予想（期待）は本文の後にyieldする。API層がこれを anticipation カラムへ保存し、
        # 次ターンのシステムプロンプトに「前回のあなたの予想」として注入する。
        if anticipation:
            yield ("anticipation", anticipation)
