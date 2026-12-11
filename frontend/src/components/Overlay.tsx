/**
 * 画面全体を覆う表示（モーダル・ライトボックス）の共通部品。
 *
 * 画面全体を覆うものは必ずこれを通す（docs/spec/frontend_layers.md）。
 * - document.body 直下へ portal で出す。祖先に transform / filter / content-visibility 等があると
 *   position: fixed がその祖先の箱に閉じ込められ、ずれたり見切れたりするため
 * - 重なり順はレイヤ定義の z-modal。後から開いたものほど DOM の後ろに付くので上に出る
 * - 暗幕のクリックと Esc で onClose。Esc は一番上の1枚だけが受け取る
 */
import { useEffect, useRef, type CSSProperties, type ReactNode } from "react";
import { createPortal } from "react-dom";

// 開いている Overlay の積み順（Esc を一番上だけに届けるため）
const stack: symbol[] = [];

export function Overlay({
  onClose,
  children,
  className = "p-4",
  style,
}: {
  onClose: () => void;
  children: ReactNode;
  /** 余白など、暗幕の中の並べ方（既定 p-4） */
  className?: string;
  /** 暗幕の見た目の上書き（既定は --ch-overlay） */
  style?: CSSProperties;
}) {
  const onCloseRef = useRef(onClose);
  onCloseRef.current = onClose;

  useEffect(() => {
    const id = Symbol("overlay");
    stack.push(id);
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape" && stack[stack.length - 1] === id) onCloseRef.current();
    };
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("keydown", onKey);
      stack.splice(stack.indexOf(id), 1);
    };
  }, []);

  return createPortal(
    <div
      className={`fixed inset-0 z-modal flex items-center justify-center ${className}`}
      style={{ background: "var(--ch-overlay)", ...style }}
      onClick={(e) => {
        // 中身のクリックは閉じない（中身側で stopPropagation しなくてよい）
        if (e.target === e.currentTarget) onClose();
      }}
    >
      {children}
    </div>,
    document.body,
  );
}
