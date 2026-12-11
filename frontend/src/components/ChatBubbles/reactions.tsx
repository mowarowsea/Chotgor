/**
 * メッセージへのリアクション（絵文字バッジ）の表示と、パレットから選ぶボタン。
 * docs/spec/message_reactions.md。1on1 専用。
 */
import { useEffect, useRef, useState } from "react";
import type { Reaction } from "../../api";

/**
 * バブルの下に並ぶリアクションのチップ。
 *
 * 自分（ユーザ）が付けたチップは押すと外せる（`onRemoveOwn` を渡したときだけ）。
 * 付けた側は title で分かるようにする（ユーザ名 / キャラ名）。
 */
export function ReactionChips({
  reactions,
  userName,
  characterName,
  onRemoveOwn,
  align = "start",
}: {
  reactions: Reaction[];
  userName: string;
  characterName: string;
  onRemoveOwn?: () => void;
  align?: "start" | "end";
}) {
  if (reactions.length === 0) return null;
  return (
    <div className={`flex flex-wrap gap-1 mt-1 ${align === "end" ? "justify-end" : ""}`}>
      {reactions.map((r) => {
        const own = r.reactor === "user";
        const who = own ? userName : characterName;
        const removable = own && !!onRemoveOwn;
        return (
          <button
            key={r.id}
            type="button"
            disabled={!removable}
            onClick={removable ? onRemoveOwn : undefined}
            title={removable ? `${who}（押すと外す）` : who}
            style={own ? undefined : { borderColor: "var(--ch-sep)" }}
            className={
              "inline-flex items-center rounded-full px-1.5 py-0.5 text-sm leading-none border " +
              (own
                ? "border-ch-accent/50 bg-ch-accent/10"
                : "bg-ch-s1") +
              (removable ? " hover:opacity-70 cursor-pointer" : " cursor-default")
            }
          >
            {r.emoji}
          </button>
        );
      })}
    </div>
  );
}

/**
 * パレットを開いてリアクションを選ぶボタン（操作バーに置く）。
 * いま付いている絵文字を選び直すと外す。外側をクリックすると閉じる。
 */
export function ReactionPickerButton({
  palette,
  current,
  onPick,
}: {
  palette: string[];
  current: string | null;
  onPick: (emoji: string | null) => void;
}) {
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!open) return;
    const close = (e: PointerEvent) => {
      if (ref.current && !ref.current.contains(e.target as Node)) setOpen(false);
    };
    document.addEventListener("pointerdown", close);
    return () => document.removeEventListener("pointerdown", close);
  }, [open]);

  return (
    <div ref={ref} className="relative shrink-0">
      <button
        type="button"
        onClick={() => setOpen((o) => !o)}
        title="リアクション"
        className="text-ch-t3 hover:text-ch-t2 transition-all p-1 rounded"
      >
        <svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" strokeWidth={2} stroke="currentColor" width={13} height={13}>
          <path strokeLinecap="round" strokeLinejoin="round" d="M15.182 15.182a4.5 4.5 0 0 1-6.364 0M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0ZM9.75 9.75c0 .414-.168.75-.375.75S9 10.164 9 9.75 9.168 9 9.375 9s.375.336.375.75Zm-.375 0h.008v.015h-.008V9.75Zm5.625 0c0 .414-.168.75-.375.75s-.375-.336-.375-.75.168-.75.375-.75.375.336.375.75Zm-.375 0h.008v.015h-.008V9.75Z" />
        </svg>
      </button>
      {open && (
        <div
          className="absolute left-0 bottom-full mb-1 z-popover flex gap-0.5 rounded-lg border bg-ch-s1 p-1 shadow-lg"
          style={{ borderColor: "var(--ch-sep)" }}
        >
          {palette.map((emoji) => (
            <button
              key={emoji}
              type="button"
              onClick={() => {
                setOpen(false);
                onPick(emoji === current ? null : emoji);
              }}
              className={
                "rounded px-1 py-0.5 text-base leading-none hover:bg-ch-s2 " +
                (emoji === current ? "bg-ch-accent/15" : "")
              }
            >
              {emoji}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}
