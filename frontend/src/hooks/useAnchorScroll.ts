/**
 * チャット一覧の自動スクロールをまとめたフック。1on1（MessageList）とシナリオ
 * （ScenarioChatView）で共有する。
 *
 * 担うこと（優先順）:
 *   0. メッセージを指して開いたとき（通知から。focusId）は、そのメッセージを 1 と同じく上端へ
 *      寄せて留め直し、少しのあいだ強調する。指されたメッセージが一覧に現れるまで待つ
 *      （開いているセッションを指され、自動の取り直しで後から届く場合）。
 *   1. セッションを開いた最初の 1 回（リロード・サイドバーからの切替）は、直近の送信の
 *      起点を画面上端へぱっと寄せ、しばらく留め直す（pinAnchorToTop）。生成中・起点なしなら最下端。
 *   2. 応答が出揃った瞬間（sending: true → false）は、その送信の起点を smooth で上端へ寄せる。
 *      長い応答を頭から読めるようにするため。起点が見つからなければ最下端。
 *   3. それ以外で followKeys / 末尾 id / sending が変わったら最下端へ追従する。
 *
 * 起点の選び方だけが画面ごとに違うので、`findOpenAnchor` / `findSettleAnchor` で受け取る。
 * 2 つの関数は毎描画の最新版を ref 経由で呼ぶため、依存配列に入れなくてよい。
 *
 * 落とし穴:
 *   - 末尾 id を依存にするのは、遡り読み込み（先頭への追加）や中身が同じ配列の差し替えで
 *     最下端へ飛ばされないため。followKeys にも配列そのものを渡さないこと
 *     （空配列を毎回作り直す呼び出し元では null 等へ寄せて同一性を保つ）。
 *   - 「応答が出揃った」は sending の解除で判定する。呼び出し側は、応答の確定直後に
 *     sending を落とすこと（後追いの再取得を待ってから落とすと、そのぶんスクロールが遅れる）。
 */
import { useEffect, useRef } from "react";
import type { RefObject } from "react";
import { flashElement, pinAnchorToTop, scrollAnchorToTop } from "../lib/scrollAnchor";

interface Options {
  /** 表示中のセッション。未指定なら「開いた直後の寄せ」をしない。 */
  sessionId?: string | null;
  /** いま描画している一覧の持ち主セッション。切替直後は前のセッションの一覧が残っている。 */
  itemsSessionId: string | null;
  /** 一覧の末尾 id。 */
  lastItemId: string | null;
  /** 送信処理中か。 */
  sending: boolean;
  /** 変わったら最下端へ追従させたい値（ストリーミング本文・未確定バブル等）。 */
  followKeys: readonly unknown[];
  /** 最下端追従のスクロール方式。 */
  followBehavior: ScrollBehavior;
  /** 開いた直後に上端へ寄せる起点。 */
  findOpenAnchor: () => Element | null;
  /**
   * 応答が出揃ったときに上端へ寄せる起点。
   * 引数は送信開始時点の末尾 id（undefined は送信開始を見ていない）。
   */
  findSettleAnchor: (sendStartLastItemId: string | null | undefined) => Element | null;
  /** 指して開くメッセージ（通知から）。変わるたびに 1 回だけ寄せる。 */
  focusId?: string | null;
  /** id の要素。focusId を使う画面だけ渡す。 */
  findItem?: (id: string) => Element | null;
}

export function useAnchorScroll(
  scrollRef: RefObject<HTMLElement | null>,
  {
    sessionId,
    itemsSessionId,
    lastItemId,
    sending,
    followKeys,
    followBehavior,
    findOpenAnchor,
    findSettleAnchor,
    focusId,
    findItem,
  }: Options,
): void {
  const findersRef = useRef({ findOpenAnchor, findSettleAnchor, findItem });
  findersRef.current = { findOpenAnchor, findSettleAnchor, findItem };
  /** 寄せを済ませた focusId。同じ指し先で何度も引き戻さないための番人。 */
  const focusedRef = useRef<string | null>(null);
  /** 直前の描画時点の sending。送信中→完了の切り替わりを検出するために持つ。 */
  const prevSendingRef = useRef(sending);
  /** 送信開始時点の末尾 id。undefined は「記録なし」。 */
  const sendStartLastIdRef = useRef<string | null | undefined>(undefined);
  /** 開いた直後の寄せを済ませたセッション。セッションごとに 1 回だけ行うための番人。 */
  const openedForRef = useRef<string | null>(null);
  /** 開いた直後の留め直しの解除関数。次のスクロール制御が始まったら止める。 */
  const unpinRef = useRef<(() => void) | null>(null);

  useEffect(() => {
    const wasSending = prevSendingRef.current;
    prevSendingRef.current = sending;
    const justStarted = sending && !wasSending;
    const justFinished = wasSending && !sending;
    if (justStarted) sendStartLastIdRef.current = lastItemId;
    const sendStartLastId = sendStartLastIdRef.current;
    if (justFinished) sendStartLastIdRef.current = undefined;

    unpinRef.current?.();
    unpinRef.current = null;
    const container = scrollRef.current;
    if (!container) return;
    const toBottom = (behavior: ScrollBehavior) =>
      container.scrollTo({ top: container.scrollHeight, behavior });

    if (
      focusId && focusedRef.current !== focusId && !sending
      && sessionId && itemsSessionId === sessionId
    ) {
      const target = findersRef.current.findItem?.(focusId);
      if (target) {
        focusedRef.current = focusId;
        openedForRef.current = sessionId;
        unpinRef.current = pinAnchorToTop(container, target);
        flashElement(target);
        return;
      }
    }

    if (sessionId && openedForRef.current !== sessionId) {
      // このセッションの一覧が描画されるまで待つ（移動先が定まらないため）。
      if (itemsSessionId !== sessionId) return;
      openedForRef.current = sessionId;
      // 空のセッションで初回送信した場合など。生成中は最下端追従に任せる。
      const anchor = sending ? null : findersRef.current.findOpenAnchor();
      if (anchor) {
        unpinRef.current = pinAnchorToTop(container, anchor);
      } else {
        toBottom("auto");
      }
      return;
    }

    if (justFinished) {
      const anchor = findersRef.current.findSettleAnchor(sendStartLastId);
      if (anchor) {
        scrollAnchorToTop(container, anchor, "smooth");
        return;
      }
    }
    toBottom(followBehavior);
    // followKeys は呼び出し側が意味のある単位で渡す値の列。
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sessionId, itemsSessionId, lastItemId, sending, followBehavior, scrollRef, focusId, ...followKeys]);

  // アンマウント時に留め直しを止める（rAF とリスナーを残さない）。
  useEffect(() => () => unpinRef.current?.(), []);
}
