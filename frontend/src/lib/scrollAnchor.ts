/**
 * 応答の起点（最後のユーザ発話など）をスクロールコンテナの上端へ寄せる。
 * 1on1（MessageList）とシナリオ（ScenarioChatView）で共有する。
 */

/** 浮遊ヘッダーぶんの上余白。両画面のリスト上余白（pt-16）と揃えること。 */
const FLOATING_HEADER_OFFSET = 64;

/**
 * `anchor` の頭が浮遊ヘッダーのすぐ下に来るよう `container` をスクロールする。
 *
 * 応答が短くスクロール量が足りないときはブラウザが最下端で止めるので、
 * 結果的に従来の「最下端へ寄せる」と同じ見た目になる。
 *
 * smooth は直後に別のスクロール（最下端追従など）が走ると打ち切られる点に注意。
 */
export function scrollAnchorToTop(
  container: HTMLElement,
  anchor: Element,
  behavior: ScrollBehavior,
): void {
  const top =
    container.scrollTop +
    anchor.getBoundingClientRect().top -
    container.getBoundingClientRect().top -
    FLOATING_HEADER_OFFSET;
  container.scrollTo({ top, behavior });
}

/** 開いた直後に起点を留め直し続ける時間。画像・Markdown 等の遅れた高さ変化を吸収する。 */
const PIN_DURATION_MS = 3000;

/**
 * `anchor` を上端へ寄せ、しばらくのあいだ毎フレーム位置を確かめて、ずれたら寄せ直す。
 *
 * 一度だけ寄せても、その後に起点より上のバブルの高さが伸びる（画像の読み込み・
 * Markdown や推論ブロックの描画など）と表示が下へ押し出され、古いターンが見えてしまう。
 * ResizeObserver ではなく rAF で測るのは、シナリオのラッパーが display: contents で
 * 監視対象の箱を持たないなど、DOM 構造に依存したくないため。
 *
 * ユーザが自分でスクロールし始めた時点（wheel / touch / キー / ポインタ）か、
 * 一定時間経過・起点が DOM から外れた時点で解除する。
 * 呼び出し側は、送信開始など別のスクロール制御が始まるときに戻り値で解除すること。
 */
export function pinAnchorToTop(container: HTMLElement, anchor: Element): () => void {
  let frame = 0;
  const deadline = performance.now() + PIN_DURATION_MS;
  const stop = () => {
    cancelAnimationFrame(frame);
    for (const ev of USER_SCROLL_EVENTS) container.removeEventListener(ev, stop);
  };
  const tick = () => {
    if (!anchor.isConnected || performance.now() > deadline) {
      stop();
      return;
    }
    const offset =
      anchor.getBoundingClientRect().top -
      container.getBoundingClientRect().top -
      FLOATING_HEADER_OFFSET;
    // 最下端で止まっている（応答が短い）ときは offset が残り続けるので、
    // 実際に動かせる余地があるときだけ寄せ直す。
    const maxTop = container.scrollHeight - container.clientHeight;
    if (Math.abs(offset) > 1 && !(offset > 0 && container.scrollTop >= maxTop - 1)) {
      container.scrollTop += offset;
    }
    frame = requestAnimationFrame(tick);
  };
  for (const ev of USER_SCROLL_EVENTS) {
    container.addEventListener(ev, stop, { passive: true });
  }
  scrollAnchorToTop(container, anchor, "auto");
  frame = requestAnimationFrame(tick);
  return stop;
}

/** ユーザ自身がスクロールを始めたとみなすイベント。scroll は自前の寄せ直しでも出るので含めない。 */
const USER_SCROLL_EVENTS = ["wheel", "touchstart", "keydown", "pointerdown"] as const;

/** 指して開いたメッセージを枠で強調しておく時間。 */
const FLASH_DURATION_MS = 2500;
const FLASH_CLASSES = ["ring-2", "ring-ch-accent", "rounded-lg"] as const;

/** `el` をしばらく枠で強調する（通知から開いたとき、どの発話かを分かるように）。 */
export function flashElement(el: Element): void {
  el.classList.add(...FLASH_CLASSES);
  window.setTimeout(() => el.classList.remove(...FLASH_CLASSES), FLASH_DURATION_MS);
}
