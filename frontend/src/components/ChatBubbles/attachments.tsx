/**
 * 添付表示 — 画像のサムネイルグリッド／フルサイズモーダル、音声プレイヤー、テキストのファイル名チップ。
 */
import { useState } from "react";
import { createPortal } from "react-dom";
import type { Attachment } from "../../api";
import { attachmentKind } from "../../lib/attachments";

/** 添付の配信URL。実体は uploads_dir に置かれ、Content-Type は DB の mime_type。 */
function attachmentUrl(id: string): string {
  return `/api/chat/attachments/${id}`;
}

/**
 * 添付リストを表示するコンポーネント。
 *
 * 画像はサムネイルを並べ、音声はプレイヤーを1件ずつ縦に積む
 * （音声は `<img>` に食わせると壊れるので、種別で描き分ける）。
 */
export function AttachmentGrid({ attachments }: { attachments: Attachment[] }) {
  const [modalSrc, setModalSrc] = useState<string | null>(null);

  // mime を引けなかった添付は画像扱い（旧レコード互換）。
  const audios = attachments.filter((a) => attachmentKind(a.mime_type) === "audio");
  const texts = attachments.filter((a) => attachmentKind(a.mime_type) === "text");
  const images = attachments.filter((a) => {
    const kind = attachmentKind(a.mime_type);
    return kind !== "audio" && kind !== "text";
  });

  return (
    <>
      {texts.length > 0 && (
        <div className="flex flex-wrap gap-1.5 justify-end mb-1">
          {texts.map((att) => (
            <a
              key={att.id}
              href={attachmentUrl(att.id)}
              target="_blank"
              rel="noreferrer"
              title={att.filename ?? "テキストファイル"}
              className="rounded-md px-2 py-1 text-2xs text-ch-t2 hover:text-ch-t1 max-w-[240px] truncate transition-colors"
              style={{ border: "1px solid var(--ch-sep)" }}
            >
              📄 {att.filename ?? "テキストファイル"}
            </a>
          ))}
        </div>
      )}
      {audios.length > 0 && (
        <div className="flex flex-col gap-1.5 items-end mb-1">
          {audios.map((att) => (
            <audio
              key={att.id}
              controls
              preload="none"
              src={attachmentUrl(att.id)}
              className="max-w-full h-9"
            />
          ))}
        </div>
      )}
      {images.length > 0 && (
        <div className="flex flex-wrap gap-1.5 justify-end mb-1">
          {images.map((att) => (
            <button
              key={att.id}
              type="button"
              onClick={() => setModalSrc(attachmentUrl(att.id))}
              className="block rounded-lg overflow-hidden transition-opacity hover:opacity-80"
              style={{ border: "1px solid var(--ch-sep)" }}
            >
              <img
                src={attachmentUrl(att.id)}
                alt="添付画像"
                className="w-20 h-20 object-cover"
              />
            </button>
          ))}
        </div>
      )}
      {modalSrc && (
        <ImageModal src={modalSrc} onClose={() => setModalSrc(null)} />
      )}
    </>
  );
}

/**
 * 画像フルサイズ表示モーダル。
 *
 * document.body 直下へ portal で出す。バブルの行は content-visibility: auto（ペイント封じ込め）で、
 * その内側に置くと fixed が行の箱に閉じ込められて見切れるため。
 */
export function ImageModal({ src, onClose }: { src: string; onClose: () => void }) {
  return createPortal(
    <div
      className="fixed inset-0 z-50 bg-black/90 flex items-center justify-center"
      style={{ backdropFilter: "blur(12px)" }}
      onClick={onClose}
    >
      <button
        onClick={onClose}
        className="absolute top-5 right-5 text-ch-t2 hover:text-ch-t1 text-xl leading-none"
      >
        ✕
      </button>
      <img
        src={src}
        alt="フルサイズ画像"
        className="max-w-[90vw] max-h-[90dvh] object-contain rounded-lg"
        style={{ boxShadow: "0 0 60px rgba(0,0,0,0.8)" }}
        onClick={(e) => e.stopPropagation()}
      />
    </div>,
    document.body,
  );
}
