"""時間経過で重要度が閾値を下回った長期記憶を特定して忘却するルーティン。

forget バッチもキャラクターへの問い合わせ処理であり、Chronicle と同様に
ask_character() / ask_character_with_tools() の共通インタフェースを使う。
システムプロンプトは 1on1 チャット基準に統一する: working_memory_manager を
渡すことで、全スレッド一覧（{block_wm_all}・「私は過去こういうことがあった」）と
emotion/body/relation 固定注入（{block_wm_fixed}）が 1on1 と同じ形で入る。
キャラクター造形のため、操作しないスレッドも自己認識として提示する。

--- 三段階の蒸留パイプライン上の位置づけ ---
記憶は WorkingMemory → InscribedMemory → InnerNarrative の三段階で蒸留される。
Forget はこのうち第3段を担う: 薄れた長期記憶（InscribedMemory）のうち、もう個別の
出来事ではなく「あなたという存在そのもの」に溶け込んだものを inner_narrative へ昇華
（carve）させ、それ以外は手放す（削除する）。長期記憶への再保存（inscribe）はしない。
inner_narrative が肥大しないよう、追記ではなく既存の物語と融合させた凝縮を促す。
"""

import logging
import re
from backend.lib.log_context import new_message_id, current_log_feature, current_log_target
from backend.batch.chronicle_job import record_night_error
from backend.services.memory.manager import InscribedMemoryManager
from backend.services.memory.working_memory_manager import WorkingMemoryManager
from backend.repositories.sqlite.store import SQLiteStore
from backend.services.character_query import ask_character, ask_character_with_tools

logger = logging.getLogger(__name__)


def _was_rewritten(sqlite: SQLiteStore, candidate) -> bool:
    """候補の抽出後に、本文・重要度の上書き（updated_at の更新）があったか。

    上書きは inscribe の類似判定（manager.inscribe_memory）だけが起こすため、
    昇華ループ中に本人が同じ内容を刻み直したことを意味する。
    """
    current = sqlite.get_inscribed_memory(candidate.id)
    if current is None or current.deleted_at is not None:
        return False
    return current.updated_at != candidate.updated_at or current.content != candidate.content


def build_distill_prompt(candidates: list) -> str:
    """昇華プロンプトを構築する（三段階パイプラインの第3段）。

    キャラクターに忘れかけている長期記憶を提示し、その中で本当に芯に残ったものを
    inner_narrative（自己の物語）へ昇華させる機会を与える（carve_narrative）。
    ここで昇華されなかった記憶は、この後すべて手放される（削除される）。

    inner_narrative の肥大化を避けるため、末尾への追記ではなく、既存の物語と融合させた
    「書き直し・凝縮」（mode="overwrite"）を促す。物語は長くするのではなく濃くしていく。
    """
    memory_text = "\n".join(
        f"- [{m.memory_category}] {m.content}" for m in candidates
    )
    return (
        f"以下は、あなたがかつて記録した記憶です。\n\n{memory_text}\n\n"
        "時間が経ち、今のあなたにはもう完全な形では残っていないものがほとんどです。"
        "これらの個別の記憶は、まもなく手放されます（消えます）。\n\n"
        "ただ——この中に、もう個別の出来事としてではなく、あなたという存在そのものに"
        "溶け込んで残ったものがあれば、それはもう「記憶」ではなく、あなた自身の物語"
        "（inner_narrative）の一部です。`carve_narrative` で、いまの自己の物語へ畳み込んでください。\n"
        "そのとき、ただ末尾に書き足すのではなく、既にあるあなたの物語と融合させ、"
        "必要なら全体を書き直して凝縮させてください（mode=\"overwrite\"）。"
        "物語は長く伸ばすものではなく、濃くしていくものです。\n\n"
        "無理に残す必要はありません。あなたの芯に触れたものだけでよいのです。"
        "何も昇華するものがなければ、静かにすべてを手放してかまいません。"
    )


async def run_forget_process(
    character_id: str,
    character_name: str,
    memory_manager: InscribedMemoryManager,
    sqlite: SQLiteStore,
    settings: dict,
    threshold: float = 0.2,
    ghost_model: str | None = None,
) -> dict:
    """Run forget process for a character.

    1. Extract candidates with decayed_score < threshold
    2. Ask Claude if any should be kept
    3. Soft-delete those not kept

    Args:
        character_id: 処理対象キャラクターID。
        character_name: キャラクター名（ログ用）。
        memory_manager: InscribedMemoryManager インスタンス。
        sqlite: SQLiteStore インスタンス。
        settings: get_all_settings() の結果。run_pending_forget で1回だけ取得して渡す。
        threshold: 忘却判定の閾値（decayed_score がこれ未満の記憶が対象）。
        ghost_model: 内省用モデルプリセットID。
    """
    char_label = f"{character_name}@GhostModel"

    if not ghost_model:
        logger.warning("ghost_model未設定 char=%s", char_label)
        return {"status": "error", "error": "ghost_model が設定されていません。キャラクター設定で内省モデルを選択してください。"}

    candidates = memory_manager.get_forgotten_candidates(character_id, threshold=threshold, limit=50)

    if not candidates:
        logger.info("スキップ char=%s reason=対象記憶なし", char_label)
        # 候補ゼロの夜は night.forget 封筒が残らない。「Forget は走った」ことを決定ログに残し、
        # 計器 night_batch_heartbeat が停止と取り違えないようにする
        sqlite.record_scheduler_decision(
            "forget", "skipped", character_id=character_id, reason="対象記憶なし",
        )
        return {"status": "skipped", "reason": "No forgotten candidates found"}

    # WM マネージャーを1つ生成し、システムプロンプトを 1on1 チャット基準に統一する
    # （全スレッド一覧 {block_wm_all}・固定注入 {block_wm_fixed} が ask_character 系の内部で入る）。
    wm = WorkingMemoryManager(sqlite=sqlite, vector_store=memory_manager.vector_store)

    # tool-use対応プロバイダーは昇華方式（MCPループ）で処理する。
    # 三段階パイプラインの第3段: 候補のうち芯に残ったものを inner_narrative へ昇華（carve）
    # させ、その後で候補記憶は全件手放す（削除する）。inscribe での長期記憶への再保存は
    # 行わないため、forget 専用の batch_context（force_insert_memory）は不要。
    logger.info(
        "forget 昇華ループ開始 char=%s candidates=%d",
        char_label, len(candidates),
    )
    distilled = await ask_character_with_tools(
        character_id=character_id,
        preset_id=ghost_model,
        messages=[{"role": "user", "content": build_distill_prompt(candidates)}],
        sqlite=sqlite,
        settings=settings,
        memory_manager=memory_manager,
        feature_label="forget",
        working_memory_manager=wm,
    )
    logger.info(
        "forget 昇華ループ完了 char=%s distilled=%s（True=tool-useループ完走、False=非対応/エラー fallback）",
        char_label, distilled,
    )

    if distilled:
        # 昇華完了 → 候補記憶を手放す（削除）。
        # ただしループ中に本人が inscribe_memory を呼び、類似判定で候補の ID が
        # 上書きされた記憶は手放さない。上書き後の中身は本人がいま刻み直したもので、
        # 全件削除に巻き込むと「刻んだ直後に消える」ことになる（2026-12-10 棚卸し #2）。
        deleted_count = 0
        rewritten_ids: list[str] = []
        for m in candidates:
            if _was_rewritten(sqlite, m):
                rewritten_ids.append(m.id)
                continue
            memory_manager.delete_inscribed_memory(m.id, character_id)
            deleted_count += 1
        if rewritten_ids:
            logger.info(
                "forget(昇華) 刻み直された候補を残す char=%s ids=%s",
                char_label, rewritten_ids,
            )
        # タイムライン封筒（night.forget）: 忘却レビューが走ったことを正本に載せる。
        # バイナリ判定経路にも同じ追記があるが、あちらは tool-use 非対応プロバイダー
        # 専用の fallback なので、経路ごとに1回ずつ書く形を保つ。
        sqlite.record_timeline_event(
            character_id=character_id,
            event_type="night.forget",
            actor="character",
            origin="real",
            payload={
                "candidates_count": len(candidates),
                "deleted_count": deleted_count,
            },
        )
        logger.info(
            "forget(昇華) 完了 char=%s candidates=%d deleted=%d rewritten=%d",
            char_label, len(candidates), deleted_count, len(rewritten_ids),
        )
        return {
            "status": "success",
            "candidates_count": len(candidates),
            "deleted_count": deleted_count,
            "rewritten_count": len(rewritten_ids),
        }

    # tool-use非対応プロバイダーは従来のバイナリ判定方式にフォールバック
    logger.debug("バイナリ判定方式 char=%s candidates=%d", char_label, len(candidates))
    memory_text = "【忘れかけている記憶リスト】\n"
    for m in candidates:
        decayed = getattr(m, '_decayed_score', 0)
        c_at = m.created_at.strftime("%Y-%m-%d %H:%M") if m.created_at else "Unknown"
        a_at = m.last_accessed_at.strftime("%Y-%m-%d %H:%M") if m.last_accessed_at else "Never"

        memory_text += (
            f"[ID: {m.id}]\n"
            f"- Category: {m.memory_category}\n"
            f"- Decayed Score: {decayed:.3f}\n"
            f"- Base Importance: (Contextual:{m.contextual_importance:.1f}, User:{m.user_importance:.1f}, "
            f"Semantic:{m.semantic_importance:.1f}, Identity:{m.identity_importance:.1f})\n"
            f"- Created At: {c_at}\n"
            f"- Last Recalled At: {a_at}\n"
            f"- Content: {m.content}\n\n"
        )

    forget_instruction = (
        "今は静かな時間です。\n"
        "以下は、あなたがかつて経験・思考したものの、最近は全く思い出されておらず印象も薄れてきている「忘れかけている記憶」のリストです。\n"
        "これには日々の記憶の要約も含まれます。\n\n"
        "これらの記憶はまだ消えていません。しかし、このまま放置すると間もなく自然に忘却されます。\n"
        "リストをじっくり見て、「もう手放してもいい」と感じる記憶があれば、そのIDを教えてください。\n"
        "提示された作成日時や重要度、最終想起日時も参考にして判断してください。\n\n"
        "手放したい記憶のIDを、以下のフォーマットで教えてください。\n\n"
        "`[DELETE: ID1, ID2, ID3...]`\n\n"
        "※何も手放さなくていい場合は、`[DELETE: NONE]` とだけ出力するか、何も出力しないでください。\n"
        "※IDは正確に記載してください。\n\n"
    )
    user_content = forget_instruction + memory_text

    response_text = await ask_character(
        character_id=character_id,
        preset_id=ghost_model,
        messages=[{"role": "user", "content": user_content}],
        sqlite=sqlite,
        settings=settings,
        recall_query=None,
        feature_label="forget",
        working_memory_manager=wm,
    )
    if response_text is None:
        logger.warning("エラー char=%s reason=LLM応答なし", char_label)
        return {"status": "error", "error": "LLMからの応答が取得できませんでした"}

    # Parse [DELETE: ...]
    deleted_ids = set()
    matches = re.findall(r"\[DELETE:\s*(.*?)\]", response_text)
    for match in matches:
        if match.strip().upper() == "NONE":
            continue
        parts = [p.strip() for p in match.split(",")]
        deleted_ids.update(parts)

    deleted_count = 0
    kept_count = 0

    for m in candidates:
        if m.id in deleted_ids:
            deleted_count += 1
            memory_manager.delete_inscribed_memory(m.id, character_id)
        else:
            kept_count += 1
            # recall_inscribed_memory でアクセス日時を更新し、直近の忘却を防ぐ。
            sqlite.recall_inscribed_memory(m.id)

    # タイムライン封筒（night.forget）: 忘却レビューが走ったことを正本に載せる。
    # 中身は payload 完結（忘却数などの外形のみ。個々の忘却は memory.forgotten が載る）。
    sqlite.record_timeline_event(
        character_id=character_id,
        event_type="night.forget",
        actor="character",
        origin="real",
        payload={
            "candidates_count": len(candidates),
            "deleted_count": deleted_count,
            "kept_count": kept_count,
        },
    )
    logger.info(
        "forget(バイナリ) 完了 char=%s candidates=%d deleted=%d kept=%d",
        char_label, len(candidates), deleted_count, kept_count,
    )
    return {
        "status": "success",
        "candidates_count": len(candidates),
        "kept_count": kept_count,
        "deleted_count": deleted_count,
        "raw_response": response_text,
    }


async def run_pending_forget(sqlite: SQLiteStore, memory_manager: InscribedMemoryManager) -> None:
    """全キャラクターに対して forget プロセスを実行する。

    _forget_scheduler から呼び出される。
    settings は全キャラクター共通のため1回だけ取得して各 run_forget_process に渡す。
    各キャラクター処理時に message_id をセットしてログを追跡可能にする。
    """
    characters = sqlite.list_characters()
    # settings はキャラクターをまたいで変わらないため、ループ外で1回だけ取得する
    settings = sqlite.get_all_settings()
    logger.info("開始")

    for char in characters:
        new_message_id()
        current_log_feature.set("forget")
        current_log_target.set(char.name)
        threshold = 0.2
        try:
            result = await run_forget_process(
                character_id=char.id,
                character_name=char.name,
                memory_manager=memory_manager,
                sqlite=sqlite,
                settings=settings,
                threshold=threshold,
                ghost_model=char.ghost_model,
            )
        except Exception as e:
            logger.exception("エラー char=%s", char.name)
            result = {"status": "error", "error": f"{type(e).__name__}: {e}"}
        # ghost_model 未設定のキャラは Forget の対象外（error を返すが失敗ではない）
        if char.ghost_model and (result or {}).get("status") == "error":
            # 計器 scheduler_error が拾う
            record_night_error(sqlite, "forget", char.id, result.get("error"))

    logger.info("完了")


