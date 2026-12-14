/**
 * 1on1 のメッセージへのリアクション（絵文字バッジ）を管理するフック。
 * docs/spec/message_reactions.md。
 *
 * - 付ける・外すは API を呼ぶだけで、LLM の応答を待たない（入力・送信は止まらない）。
 *   キャラへ届くのは次の送信のターンか、待ち時間後の単独配達（サーバ側）。
 * - 付けた後しばらくは、開いているセッションだけ軽く再取得する（はるの返事・リアクションを拾う）。
 *   送信中は再取得しない（楽観バブルとの取り合いを避ける）。
 */
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { deleteReaction, fetchReactions, putReaction } from "../api";
import type { Reaction } from "../api";

/** 再取得の間隔。 */
const POLL_INTERVAL_MS = 15_000;
/** 付けてから再取得を続ける上限。 */
const POLL_MAX_MS = 10 * 60_000;
/** 全部届いたあと、返事の生成を待って再取得を続ける時間。 */
const POLL_AFTER_DELIVERED_MS = 3 * 60_000;

interface UseReactionsDeps {
  sessionId: string | null;
  sending: boolean;
  /** 対面モードの切替で「付けられるか」を取り直すためのキー。 */
  faceToFaceMode: boolean;
  /** 直近のメッセージウィンドウを取り直して表示へマージする（App の applyDetail 経由）。 */
  refreshMessages: (sessionId: string) => Promise<void>;
  setError: (e: string | null) => void;
}

export interface UseReactionsResult {
  /** message_id → そのメッセージに付いているリアクション。 */
  reactionsByMessage: Record<string, Reaction[]>;
  /** パレット。付けられない（対面中・未取得）ときは undefined。 */
  palette: string[] | undefined;
  /** ユーザのリアクションを付ける（emoji=null で外す）。 */
  react: (messageId: string, emoji: string | null) => Promise<void>;
  /** 開いているセッションのリアクション一覧を取り直す（自動の取り直しから呼ぶ）。 */
  reload: () => Promise<void>;
}

export function useReactions(deps: UseReactionsDeps): UseReactionsResult {
  const { sessionId, sending, faceToFaceMode, refreshMessages, setError } = deps;
  const [reactions, setReactions] = useState<Reaction[]>([]);
  const [palette, setPalette] = useState<string[]>([]);
  const [enabled, setEnabled] = useState(false);

  const sessionRef = useRef(sessionId);
  sessionRef.current = sessionId;
  const sendingRef = useRef(sending);
  sendingRef.current = sending;
  /** 再取得を続ける期限（0 なら止まっている）。 */
  const pollUntilRef = useRef(0);
  /** 未配達が無くなったのを最初に見た時刻。 */
  const deliveredSeenAtRef = useRef(0);

  const load = useCallback(async (sid: string) => {
    try {
      const data = await fetchReactions(sid);
      if (sessionRef.current !== sid) return null;
      setReactions(data.reactions);
      setPalette(data.palette);
      setEnabled(data.enabled);
      return data;
    } catch {
      return null; // 表示の付加情報なので、取れなくても会話は成立する
    }
  }, []);

  // セッション切替・対面切替・送信完了のたびに取り直す（キャラが返信の中で付けたものを拾う）
  useEffect(() => {
    setReactions([]);
    pollUntilRef.current = 0;
    if (sessionId) void load(sessionId);
  }, [sessionId, load]);
  useEffect(() => {
    if (sessionId && !sending) void load(sessionId);
  }, [sessionId, sending, faceToFaceMode, load]);

  // 付けた後の軽い再取得
  useEffect(() => {
    if (!sessionId) return;
    const timer = window.setInterval(async () => {
      const sid = sessionRef.current;
      const now = Date.now();
      if (!sid || pollUntilRef.current === 0 || sendingRef.current) return;
      if (now > pollUntilRef.current) {
        pollUntilRef.current = 0;
        return;
      }
      const data = await load(sid);
      if (!data) return;
      await refreshMessages(sid).catch(() => undefined);
      const undelivered = data.reactions.some((r) => r.reactor === "user" && !r.delivered);
      if (undelivered) {
        deliveredSeenAtRef.current = 0;
      } else if (deliveredSeenAtRef.current === 0) {
        deliveredSeenAtRef.current = now;
      } else if (now - deliveredSeenAtRef.current > POLL_AFTER_DELIVERED_MS) {
        pollUntilRef.current = 0;
      }
    }, POLL_INTERVAL_MS);
    return () => window.clearInterval(timer);
  }, [sessionId, load, refreshMessages]);

  const react = useCallback(async (messageId: string, emoji: string | null) => {
    const sid = sessionRef.current;
    if (!sid) return;
    const before = reactions;
    // 楽観的に表示を更新する（付け直しは置き換え）
    setReactions((prev) => {
      const rest = prev.filter((r) => !(r.message_id === messageId && r.reactor === "user"));
      if (emoji === null) return rest;
      return [
        ...rest,
        {
          id: `optimistic-${messageId}`,
          message_id: messageId,
          reactor: "user",
          emoji,
          created_at: new Date().toISOString(),
          delivered: false,
        },
      ];
    });
    try {
      if (emoji === null) {
        await deleteReaction(sid, messageId);
      } else {
        await putReaction(sid, messageId, emoji);
        pollUntilRef.current = Date.now() + POLL_MAX_MS;
        deliveredSeenAtRef.current = 0;
      }
      void load(sid);
    } catch (e) {
      setReactions(before);
      setError(String(e));
    }
  }, [reactions, load, setError]);

  const reactionsByMessage = useMemo(() => {
    const map: Record<string, Reaction[]> = {};
    for (const r of reactions) (map[r.message_id] ??= []).push(r);
    return map;
  }, [reactions]);

  const reload = useCallback(async () => {
    const sid = sessionRef.current;
    if (sid) await load(sid);
  }, [load]);

  return {
    reactionsByMessage,
    palette: enabled && palette.length > 0 ? palette : undefined,
    react,
    reload,
  };
}
