/**
 * 開いている画面の自動の取り直し（docs/spec/history_windowing.md「開いている画面の自動の取り直し（1on1）」）。
 *
 * キャラ発のメッセージ（能動配達の返信・speak_later・push・リアクション）はユーザの送信と関係なく届く。
 * サーバからの push は持たないので、タブが見えている間は一定間隔で、タブが見える状態に戻ったときはすぐ取り直す。
 *
 * - 送信中は取り直さない（楽観バブル・ストリーミングとの取り合いを避ける）
 * - 何を取り直すかは呼び出し側の `refresh` が決める。本フックは「いつ」だけを持つ
 */
import { useEffect, useRef } from "react";

/** タブが見えている間の取り直し間隔。 */
const REFRESH_INTERVAL_MS = 30_000;
/** タブ復帰の契機（visibilitychange と focus が続けて来る）を 1 回にまとめる幅。 */
const COALESCE_MS = 2_000;

interface UseAutoRefreshDeps {
  /** 送信中か。true の間は取り直さない。 */
  sending: boolean;
  /** 取り直しの本体。失敗しても次の契機でまた呼ぶので、例外は握り潰してよい。 */
  refresh: () => Promise<void>;
}

export function useAutoRefresh({ sending, refresh }: UseAutoRefreshDeps): void {
  // interval / イベントハンドラは張り直さず、最新の値を ref で読む
  const sendingRef = useRef(sending);
  sendingRef.current = sending;
  const refreshRef = useRef(refresh);
  refreshRef.current = refresh;
  const lastRunRef = useRef(0);
  const runningRef = useRef(false);

  useEffect(() => {
    const run = async () => {
      if (document.visibilityState !== "visible" || sendingRef.current || runningRef.current) return;
      const now = Date.now();
      if (now - lastRunRef.current < COALESCE_MS) return;
      lastRunRef.current = now;
      runningRef.current = true;
      try {
        await refreshRef.current();
      } catch {
        // 表示の追従なので、取れなくても次の契機に任せる
      } finally {
        runningRef.current = false;
      }
    };
    const onVisible = () => {
      if (document.visibilityState === "visible") void run();
    };
    const timer = window.setInterval(() => void run(), REFRESH_INTERVAL_MS);
    document.addEventListener("visibilitychange", onVisible);
    window.addEventListener("focus", onVisible);
    return () => {
      window.clearInterval(timer);
      document.removeEventListener("visibilitychange", onVisible);
      window.removeEventListener("focus", onVisible);
    };
  }, []);
}
