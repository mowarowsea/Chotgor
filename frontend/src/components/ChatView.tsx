/**
 * 1on1チャットビューコンポーネント。
 * MessageList・MessageInput を組み合わせてレイアウトするだけのシェルコンポーネント。
 * メッセージ描画・入力フォームのロジックはそれぞれの子コンポーネントに委譲する。
 *
 * 対面モード時:
 *   - 外側ラッパに background-image を当てて「対面の場」を可視化する。
 *   - 背景画像は contain で全画面に縮めて表示する（縦横比保持・繰り返しなし）。
 *   - モード切替トグルは App.tsx のヘッダー右側ボタン群に統合された。
 */
import type { Attachment, ChatMessage, Reaction } from "../api";
import type { AttachmentKind } from "../lib/attachments";
import { EditingLockProvider } from "../hooks/useEditingLock";
import MessageList from "./MessageList";
import MessageInput from "./MessageInput";

interface Props {
  /** セッションID（入力下書きのキャッシュキーに使用） */
  sessionId: string;
  /** 指して開くメッセージ（通知から）。 */
  focusMessageId?: string | null;
  /** 表示するメッセージ一覧（直近ウィンドウぶん） */
  messages: ChatMessage[];
  /** 表示中ウィンドウより過去のメッセージが残っているか。 */
  hasOlderMessages?: boolean;
  /** 遡り読み込みの実行中フラグ。 */
  loadingOlderMessages?: boolean;
  /** 表示ウィンドウを 1 ページぶん過去へ伸ばす。 */
  onLoadOlder?: () => void;
  /** キャラクター名（表示用） */
  characterName: string;
  /** ユーザ名（表示用） */
  userName: string;
  /** 送信処理中フラグ */
  sending: boolean;
  /** ストリーミング中のキャラクター応答テキスト（null = ストリーミングなし） */
  streamingContent: string | null;
  /** ストリーミング中の思考ブロック・想起記憶テキスト（null = なし） */
  streamingReasoning: string | null;
  /** 完了済みメッセージIDと reasoning テキストの対応マップ */
  reasoningMap: Record<string, string>;
  /**
   * メッセージ送信コールバック。
   * files には添付画像ファイルを渡す（空配列可）。
   */
  onSend: (content: string, files: File[]) => void;
  /**
   * ユーザメッセージ編集コールバック。
   * fromMessageId 以降を削除して content で再送する。
   * attachments には再送する添付リストを渡す。
   */
  onRetry: (fromMessageId: string, content: string, attachments: Attachment[]) => void;
  /**
   * キャラクター応答の引き直し（再生成）コールバック。
   * 旧応答は削除せず、置き換えはサーバ側に任せる（失敗したら元の応答が残る）。
   * replaced には引き直しで置き換わる旧応答（起点ユーザ発話以降）を渡す。
   */
  onRegenerate?: (
    fromMessageId: string,
    content: string,
    attachments: Attachment[],
    replaced: ChatMessage[],
  ) => void | Promise<void>;
  /**
   * 末尾ユーザメッセージの削除コールバック（再送なし）。
   * 未指定ならユーザバブルにゴミ箱を出さない。
   */
  onDeleteMessage?: (messageId: string) => void | Promise<void>;
  /** 推論ブロックを開いたときに reasoning の本文を取る。 */
  onLoadReasoning?: (messageId: string) => void;
  /** 最新ターンの応答を index 番目（1始まり）の枝へ切り替える（◀ ▶）。 */
  onSwitchVariant?: (anchorMessageId: string, index: number) => void | Promise<void>;
  /** スクロールに応じたヘッダー表示/非表示の通知コールバック。 */
  onHeaderVisibilityChange?: (visible: boolean) => void;
  /** char_msg_id → log_message_id のマッピング。バブルのログ折りたたみに使用する。 */
  msgLogIds?: Record<string, string>;
  /** char_msg_id → モデル応答完了までの経過時間（ミリ秒）のマッピング。 */
  elapsedMap?: Record<string, number>;
  /** 対面モードか（true なら背景・対面ブロック注入が有効）。 */
  faceToFaceMode?: boolean;
  /** 対面背景画像の URL（null/空なら背景なしで対面モードに入る）。 */
  faceToFaceBgUrl?: string | null;
  /**
   * 選択中プリセットが受け取れる添付種別（/v1/models の attachment_kinds）。
   * MessageInput の入口ガードへ中継する。
   */
  attachmentKinds?: AttachmentKind[];
  /** message_id → リアクション。 */
  reactionsByMessage?: Record<string, Reaction[]>;
  /** リアクションのパレット（対面中は undefined）。 */
  reactionPalette?: string[];
  /** ユーザのリアクションを付ける（emoji=null で外す）。 */
  onReact?: (messageId: string, emoji: string | null) => void;
}

/** 1on1チャットのレイアウトコンポーネント。 */
export default function ChatView({
  sessionId,
  focusMessageId,
  messages,
  hasOlderMessages,
  loadingOlderMessages,
  onLoadOlder,
  characterName,
  userName,
  sending,
  streamingContent,
  streamingReasoning,
  reasoningMap,
  onSend,
  onRetry,
  onRegenerate,
  onDeleteMessage,
  onLoadReasoning,
  onSwitchVariant,
  onHeaderVisibilityChange,
  msgLogIds,
  elapsedMap,
  faceToFaceMode = false,
  faceToFaceBgUrl = null,
  attachmentKinds,
  reactionsByMessage,
  reactionPalette,
  onReact,
}: Props) {
  // 対面モード + 背景画像があるときだけ background-image を当てる。
  // 画像未登録でも対面モード自体は有効（モードの意味は system prompt 注入が本体）。
  // contain: 画像の縦横比を保ったまま、画面に収まる最大サイズへ縮めて表示する。
  // 余白には ch-bg（テーマ色）を敷いて、画像のない領域を浮かせない。
  const wrapperStyle: React.CSSProperties = faceToFaceMode && faceToFaceBgUrl
    ? {
        backgroundImage: `url(${faceToFaceBgUrl})`,
        backgroundSize: "contain",
        backgroundPosition: "center",
        backgroundRepeat: "no-repeat",
        backgroundColor: "var(--ch-bg)",
      }
    : {};

  return (
    // バブルの編集中は下部の入力欄を無効化する（誤送信で編集内容が巻き戻るのを防ぐ）。
    <EditingLockProvider>
      <div className="flex flex-col flex-1 h-full overflow-hidden relative" style={wrapperStyle}>
        <MessageList
          messages={messages}
          hasOlderMessages={hasOlderMessages}
          loadingOlderMessages={loadingOlderMessages}
          onLoadOlder={onLoadOlder}
          sessionId={sessionId}
          focusMessageId={focusMessageId}
          userName={userName}
          sending={sending}
          reasoningMap={reasoningMap}
          streamingContent={streamingContent}
          streamingReasoning={streamingReasoning}
          characterName={characterName}
          onRetry={onRetry}
          onRegenerate={onRegenerate}
          onDeleteMessage={onDeleteMessage}
          onLoadReasoning={onLoadReasoning}
          onSwitchVariant={onSwitchVariant}
          onHeaderVisibilityChange={onHeaderVisibilityChange}
          msgLogIds={msgLogIds}
          elapsedMap={elapsedMap}
          translucentBubbles={faceToFaceMode && !!faceToFaceBgUrl}
          reactionsByMessage={reactionsByMessage}
          reactionPalette={faceToFaceMode ? undefined : reactionPalette}
          onReact={onReact}
        />
        <MessageInput
          sessionId={sessionId}
          sending={sending}
          onSend={onSend}
          allowAttachments={true}
          attachmentKinds={attachmentKinds}
        />
      </div>
    </EditingLockProvider>
  );
}
