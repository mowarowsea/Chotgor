/** バックエンドAPI呼び出し層 — 1on1チャット・共通ユーティリティ。 */

import { parseSSEStream } from "./sse";

// ---------------------------------------------------------------------------
// モデルID ユーティリティ
// ---------------------------------------------------------------------------

/**
 * モデルID（"{char_name}@{preset_name}" 形式）からキャラクター名を抽出する。
 *
 * Sidebar.tsx・App.tsx など複数箇所で使われるため api.ts に一元化する。
 *
 * @example charNameOf("Alice@thinking")  // => "Alice"
 */
export function charNameOf(modelId: string): string {
  return modelId.split("@")[0];
}

/**
 * モデルID（"{char_name}@{preset_name}" 形式）からプリセット名を抽出する。
 *
 * @example presetNameOf("Alice@thinking")  // => "thinking"
 */
export function presetNameOf(modelId: string): string {
  return modelId.split("@")[1] ?? "";
}

export interface Model {
  id: string;   // "{char_name}@{preset_name}"
  object: string;
  /** プリセットのプロバイダーID（"anthropic" 等）。表示・並び順の根拠として backend が返す。 */
  provider?: string;
  /**
   * このプリセットへ渡せる添付種別（"image" / "audio"）。
   * プロバイダーの SUPPORTED_ATTACHMENT_KINDS が正で、FileDialog の accept と
   * 選択後の MIME 検査がこれを見る。省略時は画像のみとして扱う。
   */
  attachment_kinds?: string[];
}

export interface Session {
  id: string;
  model_id: string;
  title: string;
  /** セッション種別。現状は "1on1" のみ。 */
  session_type: "1on1";
  /**
   * なりゆき（ambience）の場所判定ラベル。対面モード中の背景画像解決に使う。
   * judge がキャラ発話後のバックグラウンドで判定するため、反映は次ターン以降
   * （done 後の fetchSessions で更新される）。
   */
  current_bg_label?: string;
  created_at: string;
  updated_at: string;
}

/** メッセージに紐づく添付1件。mime_type から画像／音声／テキストの表示を出し分ける。 */
export interface Attachment {
  id: string;
  /** メタデータを引けなかった場合のみ欠ける（表示は画像扱いになる）。 */
  mime_type?: string;
  /** 元のファイル名。テキスト添付のチップ表示に使う。旧レコードには無い。 */
  filename?: string;
}

/** 推論ブロックの各見出し（「想起した記憶」「スケッチ」）があるか。 */
export interface ReasoningParts {
  recall: boolean;
  sketch: boolean;
}

export interface ChatMessage {
  id: string;
  session_id: string;
  role: "user" | "character";
  content: string;
  /** 思考ブロック・想起記憶テキスト。キャラクターメッセージのみ存在する場合がある。
   *  履歴ウィンドウでは載らず、代わりに `reasoning_parts` が載る（開いたときに fetchMessageReasoning で取る）。 */
  reasoning?: string;
  /** 推論ブロックの見出しの有無（履歴ウィンドウで reasoning の中身の代わりに載る）。 */
  reasoning_parts?: ReasoningParts;
  /** 添付のリスト（画像・音声）。ユーザメッセージのみ存在する場合がある。 */
  attachments?: Attachment[];
  /** シナリオPC・うつつ発話時のキャラクター名。 */
  character_name?: string;
  /** メッセージ送信時に使用したプリセット名（バブル表示用）。 */
  preset_name?: string;
  /** デバッグログフォルダ名（8桁hex）。CHOTGOR_DEBUG=1 時のみ存在する。 */
  log_message_id?: string;
  created_at: string;
  /** 枝ナビ（1on1 レスポンスガチャ）の現在位置と総数。最新ターンのキャラ応答にだけ付く。 */
  variant_index?: number;
  variant_count?: number;
  /** 枝の起点ユーザ発話ID（切替 API に渡す）。 */
  variant_anchor_id?: string;
  /** 退席通知・預かり通知などの掲示（キャラの発言ではない）。 */
  is_system_message?: boolean;
}

export interface SessionDetail extends Session {
  /** メッセージ一覧。`limit` 付きで取ったときは直近ウィンドウぶんだけ。 */
  messages: ChatMessage[];
  /** `messages` より手前にまだメッセージが残っているか（`limit` 付き取得のときだけ意味を持つ）。 */
  has_older_messages?: boolean;
}

/**
 * 1on1 履歴の表示ウィンドウ幅（1 ページの件数）。
 * セッションを開くときは末尾からこの件数だけ取り、上端に近づくたび同じ幅で過去へ伸ばす。
 */
export const MESSAGE_PAGE_SIZE = 60;

/** キャラクターの型定義。 */
export interface Character {
  id: string;
  name: string;
  /** チャットバブルの配色スロット（0〜9）。null は自動（名前ハッシュ）。 */
  bubble_color?: number | null;
  /** 対面モードの現在値（0=テキスト / 1=対面）。 */
  face_to_face_mode?: number;
  /** 対面背景画像が登録済みか。実画像は `/api/characters/{id}/face_to_face_bg_image` から取得。 */
  has_face_to_face_bg_image?: boolean;
  /**
   * 対面背景画像のラベル一覧（face_to_face_bg_images の label 群、配列順）。
   * 非空ラベルが1つでもあれば「ラベル運用あり」= current_bg_label で画像を解決する。
   */
  face_to_face_bg_labels?: string[];
}

/** キャラクター一覧を取得する。 */
export async function fetchCharacters(): Promise<Character[]> {
  const res = await fetch("/api/characters/");
  if (!res.ok) throw new Error("キャラクター一覧の取得に失敗しました");
  return res.json();
}

/** 対面モード切替 API の結果。 */
export interface FaceToFaceModeResult {
  face_to_face_mode: number;
  /** 起動ガードで弾かれた（仕事中・席を外している等）。DB は変わっていない。 */
  blocked?: boolean;
  /** 就寝中に対面を始めた（眠ったままの対面。起きるかどうかは本人が決める）。 */
  asleep?: boolean;
  /** blocked / asleep の理由（予定のラベル等）。 */
  reason?: string;
}

/** 対面モードの現在値を切り替える（チャット画面トグル専用）。 */
export async function updateFaceToFaceMode(
  characterId: string,
  enabled: boolean,
): Promise<FaceToFaceModeResult> {
  const res = await fetch(`/api/characters/${characterId}/face_to_face_mode`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ enabled }),
  });
  if (!res.ok) throw new Error("対面モードの切り替えに失敗しました");
  return res.json();
}

/** 利用可能なモデル（character@preset）一覧を取得する。 */
export async function fetchModels(): Promise<Model[]> {
  const res = await fetch("/v1/models");
  if (!res.ok) throw new Error("モデル一覧の取得に失敗しました");
  const data = await res.json();
  return data.data as Model[];
}

/** チャットセッション一覧を取得する。 */
export async function fetchSessions(): Promise<Session[]> {
  const res = await fetch("/api/chat/sessions");
  if (!res.ok) throw new Error("セッション一覧の取得に失敗しました");
  return res.json();
}

/**
 * セッションとメッセージ一覧を取得する。
 *
 * `limit` を渡すと末尾からその件数だけ（直近ウィンドウ）を `messages` に載せ、
 * 手前が残っているかを `has_older_messages` で返す。省略すると全件
 * （エクスポートなど履歴全体が要る用途向け）。
 */
export async function fetchSession(
  sessionId: string,
  opts?: { limit?: number },
): Promise<SessionDetail> {
  const qs = opts?.limit !== undefined ? `?limit=${opts.limit}` : "";
  const res = await fetch(`/api/chat/sessions/${sessionId}${qs}`);
  if (!res.ok) throw new Error("セッションの取得に失敗しました");
  return res.json();
}

/** 1 件の reasoning を取る（推論ブロックを開いたときの遅延取得）。 */
export async function fetchMessageReasoning(sessionId: string, messageId: string): Promise<string | null> {
  const res = await fetch(`/api/chat/sessions/${sessionId}/messages/${messageId}/reasoning`);
  if (!res.ok) throw new Error("推論の取得に失敗しました");
  const data = (await res.json()) as { reasoning: string | null };
  return data.reasoning;
}

/**
 * 表示中ウィンドウより手前のメッセージを 1 ページぶん取得する（遡り読み込み）。
 *
 * `before` はいま表示している先頭メッセージの ID。それより手前の直近 `limit` 件を
 * 昇順で返す。`has_older` はさらに手前が残っているか。
 */
export async function fetchOlderMessages(
  sessionId: string,
  before: string,
  limit: number = MESSAGE_PAGE_SIZE,
): Promise<{ messages: ChatMessage[]; has_older: boolean }> {
  const params = new URLSearchParams({ before, limit: String(limit) });
  const res = await fetch(`/api/chat/sessions/${sessionId}/messages?${params}`);
  if (!res.ok) throw new Error("メッセージの取得に失敗しました");
  return res.json();
}

/**
 * 新しいセッションを作成する。
 *
 * @param modelId - "{char_name}@{preset_name}" 形式のモデルID。
 */
export async function createSession(modelId: string): Promise<Session> {
  const res = await fetch("/api/chat/sessions", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ model_id: modelId }),
  });
  if (!res.ok) throw new Error("セッションの作成に失敗しました");
  return res.json();
}

/** セッションを削除する。 */
export async function deleteSession(sessionId: string): Promise<void> {
  const res = await fetch(`/api/chat/sessions/${sessionId}`, { method: "DELETE" });
  if (!res.ok) throw new Error("セッションの削除に失敗しました");
}

/** セッションのタイトルを更新する。 */
export async function updateSessionTitle(sessionId: string, title: string): Promise<Session> {
  const res = await fetch(`/api/chat/sessions/${sessionId}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ title }),
  });
  if (!res.ok) throw new Error("タイトルの更新に失敗しました");
  return res.json();
}

/** SSEストリームイベントの型定義。 */
export type StreamEvent =
  | { type: "chunk"; content: string }
  /** 思考ブロック・想起した記憶（フロントで折りたたみ表示する） */
  | { type: "reasoning"; content: string }
  // character_message は、キャラが本文なしでリアクションだけを返したターンでは null。
  | { type: "done"; log_message_id?: string; user_message: ChatMessage; character_message: ChatMessage | null }
  | { type: "error"; message: string };

/**
 * メッセージをSSEでストリーミング送信し、イベントをyieldする。
 *
 * `regenerateFrom`（引き直しの起点となるユーザ発話ID）を渡すと引き直しモードになる。
 * サーバは発話を作り直さず、旧応答も新しい応答が確定するまで消さないため、
 * 引き直しに失敗しても元の応答は残る。
 */
export async function* streamMessage(
  sessionId: string,
  content: string,
  attachmentIds?: string[],
  modelId?: string,
  regenerateFrom?: string
): AsyncGenerator<StreamEvent> {
  const res = await fetch(`/api/chat/sessions/${sessionId}/messages/stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      content,
      ...(attachmentIds && attachmentIds.length > 0 ? { attachment_ids: attachmentIds } : {}),
      ...(modelId ? { model_id: modelId } : {}),
      ...(regenerateFrom ? { regenerate_from: regenerateFrom } : {}),
    }),
  });

  if (!res.ok) throw new Error("ストリーミング送信に失敗しました");
  yield* parseSSEStream<StreamEvent>(res);
}

/** 添付ファイル（画像・音声・テキスト）をアップロードしてセッションに紐づける。 */
export async function uploadAttachments(
  sessionId: string,
  files: File[]
): Promise<{ id: string; url: string; mime_type: string; kind: string; filename?: string }[]> {
  const form = new FormData();
  for (const file of files) {
    form.append("files", file);
  }
  const res = await fetch(`/api/chat/sessions/${sessionId}/attachments`, {
    method: "POST",
    body: form,
  });
  if (!res.ok) {
    // 400 の detail（形式不可・サイズ超過）はユーザにそのまま見せる
    const detail = await res.json().then((b) => b?.detail).catch(() => null);
    throw new Error(typeof detail === "string" ? detail : "添付のアップロードに失敗しました");
  }
  return res.json();
}

/** 指定メッセージ以降（自身を含む）をすべて削除する。編集・再生成の前処理に使う。 */
export async function deleteMessagesFrom(sessionId: string, messageId: string): Promise<void> {
  const res = await fetch(`/api/chat/sessions/${sessionId}/messages/from/${messageId}`, {
    method: "DELETE",
  });
  if (!res.ok) throw new Error("メッセージの削除に失敗しました");
}

/**
 * 最新ターンの応答を index 番目（1始まり）の枝へ切り替え、切替後の応答群を返す。
 * 返る応答は起点ユーザ発話より後ろに置き換えるだけでよい。
 */
export async function activateVariant(
  sessionId: string,
  anchorMessageId: string,
  index: number,
): Promise<ChatMessage[]> {
  const res = await fetch(`/api/chat/sessions/${sessionId}/variants/activate`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ anchor_message_id: anchorMessageId, index }),
  });
  if (!res.ok) throw new Error("レスポンスの切り替えに失敗しました");
  const data = await res.json();
  return data.messages as ChatMessage[];
}

/** ユーザ名を取得する。 */
export async function fetchUserName(): Promise<string> {
  const res = await fetch("/api/chat/settings/user-name");
  if (!res.ok) return "ユーザ";
  const data = await res.json();
  return data.user_name ?? "ユーザ";
}


// ---------------------------------------------------------------------------
// リアクション（docs/spec/message_reactions.md）
// ---------------------------------------------------------------------------

/** メッセージに付いたリアクション。reactor は付けた側。 */
export interface Reaction {
  id: string;
  message_id: string;
  reactor: "user" | "character";
  emoji: string;
  created_at: string | null;
  /** ユーザのリアクションがキャラに届いたか（キャラ側は常に true）。 */
  delivered: boolean;
}

/** セッションのリアクション一覧と、パレット・いま付けられるか（対面中は false）。 */
export interface ReactionsState {
  palette: string[];
  enabled: boolean;
  reactions: Reaction[];
}

export async function fetchReactions(sessionId: string): Promise<ReactionsState> {
  const res = await fetch(`/api/chat/sessions/${sessionId}/reactions`);
  if (!res.ok) throw new Error("リアクションの取得に失敗しました");
  return res.json();
}

/** キャラの発言にユーザのリアクションを付ける（付け直しは置き換え）。LLM は呼ばれない。 */
export async function putReaction(sessionId: string, messageId: string, emoji: string): Promise<Reaction> {
  const res = await fetch(`/api/chat/sessions/${sessionId}/messages/${messageId}/reaction`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ emoji }),
  });
  if (!res.ok) {
    const detail = (await res.json().catch(() => ({})))?.detail;
    throw new Error(typeof detail === "string" ? detail : "リアクションを付けられませんでした");
  }
  return res.json();
}

/** ユーザのリアクションを外す。 */
export async function deleteReaction(sessionId: string, messageId: string): Promise<void> {
  const res = await fetch(`/api/chat/sessions/${sessionId}/messages/${messageId}/reaction`, {
    method: "DELETE",
  });
  if (!res.ok) throw new Error("リアクションを外せませんでした");
}
