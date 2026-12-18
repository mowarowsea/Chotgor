/**
 * アプリルートコンポーネント。
 * セッション管理・モデル取得・メッセージ送受信のロジックを担当する。
 */
import { useEffect, useState, useCallback, useMemo, useRef } from "react";
import {
  fetchModels,
  fetchSessions,
  fetchSession,
  fetchMessageReasoning,
  deleteSession,
  uploadAttachments,
  fetchUserName,
  fetchCharacters,
  fetchScenarioSessions,
  fetchScenarioPresets,
  fetchScenarioTurns,
  updateFaceToFaceMode,
  MESSAGE_PAGE_SIZE,
} from "./api";
import type {
  Attachment,
  Model,
  Session,
  SessionDetail,
  ChatMessage,
  Character,
  ScenarioSession,
  ScenarioPreset,
  ScenarioTurn,
} from "./api";
import { charNameOf } from "./api";
import Sidebar from "./components/Sidebar";
import type { AnySession } from "./components/Sidebar";
import ChatView from "./components/ChatView";
import type { AttachmentKind } from "./lib/attachments";
import ScenarioChatView from "./components/ScenarioChatView";
import ExportDialog from "./components/ExportDialog";
import { BubbleColorProvider, CharacterAvatar, CharacterImageProvider } from "./components/ChatBubbles";
import CharPresetMenu from "./components/CharPresetMenu";
import ScenarioSettingsModal from "./components/ScenarioSettingsModal";
import SynopsisCreateModal from "./components/SynopsisCreateModal";
import {
  loadSessionSnapshot,
  saveSessionSnapshot,
  clearSessionSnapshot,
} from "./lib/sessionSnapshot";
import { useTheme } from "./hooks/useTheme";
import { useSessions } from "./hooks/useSessions";
import { useChat } from "./hooks/useChat";
import { useMessageWindow } from "./hooks/useMessageWindow";
import { useReactions } from "./hooks/useReactions";
import { useAutoRefresh } from "./hooks/useAutoRefresh";
import { useScenarioChat } from "./hooks/useScenarioChat";

/**
 * ScenarioTurns を ExportDialog が期待する ChatMessage 形式に変換する。
 *
 * - user 発話: role="user"、speaker_name は無視（template 側で userName を使う）
 * - GM 系（narrator / npc / character）: role="character"、character_name に
 *   speaker_name を入れる（narrator は "Narrator" にする）
 *
 * intro 由来のターンや auto_advance ターンも、speaker_type に応じて
 * 上記の単純なマッピングで出力される。
 */
function scenarioTurnsToExportMessages(
  turns: ScenarioTurn[],
  sessionId: string,
): ChatMessage[] {
  return turns.map<ChatMessage>((t) => {
    if (t.speaker_type === "user") {
      return {
        id: t.id,
        session_id: sessionId,
        role: "user",
        content: t.content,
        created_at: t.created_at,
      };
    }
    const charName = t.speaker_type === "narrator" ? "Narrator" : t.speaker_name;
    return {
      id: t.id,
      session_id: sessionId,
      role: "character",
      content: t.content,
      character_name: charName,
      created_at: t.created_at,
    };
  });
}

/**
 * URL ハッシュを読む。`#{セッションID}` か、通知から来た `#{セッションID}/{メッセージID}`。
 * メッセージ ID は読んだらハッシュから外す（残すとリロードのたびに同じ位置へ戻される）。
 * replaceState は hashchange を起こさない。
 */
function takeLocationHash(): { sessionId: string; messageId: string | null } {
  const [sessionId = "", messageId = ""] = window.location.hash.slice(1).split("/");
  if (messageId) window.history.replaceState(null, "", `#${sessionId}`);
  return { sessionId, messageId: messageId || null };
}

/** アプリ全体のルートコンポーネント。 */
export default function App() {
  const [models, setModels] = useState<Model[]>([]);
  const [selectedModel, setSelectedModel] = useState<string>("");
  const [characters, setCharacters] = useState<Character[]>([]);
  const [sending, setSending] = useState(false);
  /** サイドバーの開閉状態。デスクトップはデフォルト開、モバイルはデフォルト閉。 */
  const [sidebarOpen, setSidebarOpen] = useState(typeof window !== "undefined" ? window.innerWidth >= 640 : true);
  const [userName, setUserName] = useState("ユーザ");
  const [error, setError] = useState<string | null>(null);
  /** 指して開くメッセージ（通知から来た URL ハッシュの `/{メッセージID}`）。 */
  const [focusMessageId, setFocusMessageId] = useState<string | null>(null);
  /** エクスポートダイアログの開閉状態。 */
  const [exportDialogOpen, setExportDialogOpen] = useState(false);
  /**
   * エクスポート用に取り直したシナリオ全ターン。
   *
   * 画面表示は直近ウィンドウだけなので、そのまま渡すと履歴の途中までしか出力されない。
   * ダイアログを開くときに全件を取得してこちらへ入れる（閉じたら破棄）。
   */
  const [exportScenarioTurns, setExportScenarioTurns] = useState<
    ScenarioTurn[] | null
  >(null);
  /**
   * エクスポート用に取り直した 1on1 の全メッセージ。
   * 1on1 も画面は直近ウィンドウだけなので、手前が残っていればダイアログを開くときに
   * 全件を取得してこちらへ入れる（閉じたら破棄）。null なら表示中の messages をそのまま使う。
   */
  const [exportSessionDetail, setExportSessionDetail] = useState<SessionDetail | null>(null);
  /** ライト/ダークテーマの状態と切り替え関数。 */
  const { dark, toggle: toggleTheme } = useTheme();
  /** ヘッダーのモデル切り替えメニューの開閉状態。 */
  const [modelMenuOpen, setModelMenuOpen] = useState(false);
  /**
   * 浮遊ヘッダーの表示状態。
   * 上スクロール（過去ログ閲覧）で隠れ、下スクロール・最下部・1画面に収まる場合は表示する。
   */
  const [headerVisible, setHeaderVisible] = useState(true);

  /**
   * セッション一覧・中核 state（sessions / activeSessionId / messages）と
   * 自己完結するセッション操作ハンドラ群。
   * useScenarioChat より先に呼び、返す setter・ref をそれらへ渡す。
   */
  const {
    sessions,
    setSessions,
    activeSessionId,
    setActiveSessionId,
    messages,
    setMessages,
    activeSessionIdRef,
    handleNewChat,
    handleRenameSession,
  } = useSessions({ setError, setSelectedModel });

  /** アクティブセッションのキャラクター名を model_id から抽出する。 */
  const activeSession = sessions.find((s) => s.id === activeSessionId);
  /**
   * バブル表示のフォールバック名。character_name未保存の旧メッセージ用。キャラ@プリセット形式で表示する。
   * selectedModel を優先することで、チャット途中でモデル切り替えした直後でも
   * ストリーミング中から正しいモデル名を表示できる。
   */
  const characterName = (selectedModel || activeSession?.model_id) ?? "キャラクター";
  /**
   * 1on1チャットの「現在のキャラクター」とその対面モード状態を導出する。
   *
   * - 対面モードはキャラスコープ（characters.face_to_face_mode）。
   * - 別セッションでの切替はリアルタイム同期しない方針（次回オープン時に反映）。
   * - 切替時は characters state を楽観更新し、API を叩いて確定する。
   * - ただしキャラクター本人が visit_user で対面へ切り替えることがあるため、
   *   ターン完了時（useChat の done 後）に characters を取り直す。これが無いと
   *   サーバは対面 ON なのに画面はテキストのまま、という乖離が残る。
   */
  const activeCharNameOnly = charNameOf(selectedModel || activeSession?.model_id || characterName);
  /**
   * 選択中プリセットが受け取れる添付種別。プロバイダーによって「聴ける／聴けない」が
   * 割れるため、入力欄の FileDialog と選択後検査へ流す。未取得時は画像・テキスト。
   */
  const attachmentKinds = useMemo<AttachmentKind[]>(() => {
    const modelId = selectedModel || activeSession?.model_id || "";
    const kinds = models.find((m) => m.id === modelId)?.attachment_kinds;
    return (kinds ?? ["image", "text"]).filter(
      (k): k is AttachmentKind => k === "image" || k === "audio" || k === "text",
    );
  }, [models, selectedModel, activeSession?.model_id]);
  const activeCharacter = characters.find((c) => c.name === activeCharNameOnly);
  const faceToFaceMode = !!activeCharacter?.face_to_face_mode;
  /**
   * 対面背景画像の URL 導出（なりゆき ambience）。
   * - ラベル運用なし（非空ラベルの候補がない。旧単数画像の移行直後など）:
   *   先頭画像を常時表示（従来挙動の維持）。
   * - ラベル運用あり: セッションの current_bg_label にマッチする画像を表示。
   *   まだ判定が済んでいない（current_bg_label が空）とき、または current_bg_label が
   *   今の登録ラベルに無い（対面中にラベルが改名・削除された）ときは背景なし
   *   （ambience.md「背景（場所）の切替」）。
   * 判定はキャラ発話後のバックグラウンドで走るため、切替は次ターンの
   * fetchSessions 反映時（案B: リアルタイム SSE は使わない）。
   */
  const faceToFaceBgUrl = (() => {
    if (!activeCharacter || !activeCharacter.has_face_to_face_bg_image) return null;
    const base = `/api/characters/${activeCharacter.id}/face_to_face_bg_image`;
    const bgLabels = activeCharacter.face_to_face_bg_labels ?? [];
    if (!bgLabels.some((l) => !!l)) return base;
    const label = activeSession?.current_bg_label;
    if (label && bgLabels.includes(label)) {
      return `${base}?label=${encodeURIComponent(label)}`;
    }
    return null;
  })();
  /** 対面モード切替: 楽観更新 → API。失敗時は state を巻き戻してエラー表示。 */
  const handleToggleFaceToFace = useCallback(async (enabled: boolean) => {
    if (!activeCharacter) return;
    const prev = activeCharacter.face_to_face_mode || 0;
    setCharacters((prevList) =>
      prevList.map((c) =>
        c.id === activeCharacter.id ? { ...c, face_to_face_mode: enabled ? 1 : 0 } : c,
      ),
    );
    try {
      const result = await updateFaceToFaceMode(activeCharacter.id, enabled);
      if (result.blocked) {
        // 起動ガード（仕事中・席を外している等）で弾かれた: 楽観更新を戻して理由を出す
        setCharacters((prevList) =>
          prevList.map((c) =>
            c.id === activeCharacter.id ? { ...c, face_to_face_mode: prev } : c,
          ),
        );
        setError(
          `${activeCharacter.name}はいま対面に応じられないようです（${result.reason ?? "予定あり"}）`,
        );
      }
    } catch (e) {
      setCharacters((prevList) =>
        prevList.map((c) =>
          c.id === activeCharacter.id ? { ...c, face_to_face_mode: prev } : c,
        ),
      );
      setError(String(e));
    }
  }, [activeCharacter]);
  /**
   * キャラクター名→アバター画像URLのリゾルバ。
   * CharacterImageProvider 経由でアプリ全体の CharacterAvatar が参照する。
   * characters が変わるたびに再計算するため useMemo でメモ化する。
   */
  const resolveCharImage = useMemo(() => {
    const idByName = new Map(characters.map((c) => [c.name, c.id]));
    return (name: string): string | undefined => {
      const id = idByName.get(name);
      return id ? `/api/characters/${id}/image` : undefined;
    };
  }, [characters]);
  /**
   * キャラクター名→バブル配色スロットのリゾルバ（キャラクター編集画面での明示指定）。
   * 未指定のキャラは null を返し、名前ハッシュによる自動配色に落ちる。
   */
  const resolveCharBubbleColor = useMemo(() => {
    const colorByName = new Map(
      characters.map((c) => [c.name, c.bubble_color ?? null]),
    );
    return (name: string): number | null => colorByName.get(name) ?? null;
  }, [characters]);
  /** char_msg_id → log_message_id（8桁hex）のマッピング。バブルのログ折りたたみに使用する。 */
  const [msgLogIds, setMsgLogIds] = useState<Record<string, string>>({});
  /**
   * メッセージID（1on1 の char_msg_id、シナリオの turn_id）
   * → モデルへリクエストしてから応答完了までの経過時間（ミリ秒）のマッピング。
   * 現セッションのストリーミング分のみ保持し、ページリロードで消える。
   */
  const [elapsedMap, setElapsedMap] = useState<Record<string, number>>({});

  /**
   * シナリオプレイの state・ストリーミング送受信ハンドラ群。
   * 共有 state（activeSessionId / sending / elapsedMap 等）の setter を渡し、シナリオ専用
   * state はフック内に閉じ込める。返り値の setter・ref はセッション選択/復元で使う。
   */
  const {
    scenarioSessions,
    scenarioSessionsRef,
    activeScenarioSession,
    activeScenarioTemplate,
    scenarioPresets,
    scenarioPresetName,
    scenarioNpcs,
    scenarioTurns,
    hasOlderTurns,
    loadingOlderTurns,
    loadOlderScenarioTurns,
    scenarioPending,
    scenarioStreamingReasoning,
    scenarioSynopsis,
    synopsisGenerating,
    synopsisModalOpen,
    scenarioSettingsTab,
    synopsisBar,
    setScenarioSessions,
    setScenarioPresets,
    setScenarioSettingsTab,
    resetScenarioState,
    loadScenarioSession,
    deleteScenario,
    handleStartScenario,
    handleScenarioPresetChange,
    handleScenarioSend,
    handleScenarioYieldTo,
    handleScenarioRegenerate,
    handleScenarioDiscard,
    handleScenarioEditUserTurn,
    handleScenarioDeleteUserTurn,
    handleScenarioSwitchVariant,
    handleScenarioEditResponse,
    handleSynopsisChange,
    handleSynopsisCreate,
    handleOpenSynopsisCreate,
    handleCancelSynopsisCreate,
  } = useScenarioChat({
    activeSessionId,
    setActiveSessionId,
    activeSessionIdRef,
    setSending,
    setError,
    setElapsedMap,
    setMsgLogIds,
  });

  /**
   * 1on1チャットの state・ストリーミング送受信ハンドラ群。
   * 共有 state（messages / sessions / selectedModel 等）の setter を渡し、1on1 専用 state は
   * フック内に閉じ込める。返り値の setReasoningMap / resetStreamingState はセッション復元/切替に使う。
   */
  const {
    streamingContent,
    streamingReasoning,
    reasoningMap,
    setReasoningMap,
    resetStreamingState: resetChatStreamingState,
    doStream,
    handleRetry,
    handleRegenerate,
    handleDeleteMessage,
    handleSwitchVariant,
  } = useChat({
    activeSessionId,
    sending,
    activeSessionIdRef,
    selectedModel,
    setMessages,
    setSessions,
    setCharacters,
    setError,
    setSending,
    setElapsedMap,
    setMsgLogIds,
  });

  /**
   * 1on1 履歴の表示ウィンドウ（直近 N 件＋遡り読み込み）。
   * シナリオの履歴ウィンドウと同じ考え方で、スクロール機構は MessageList 側の共有フックが担う。
   */
  const {
    hasOlderMessages,
    loadingOlderMessages,
    applyDetail: applyMessageWindow,
    loadOlderMessages,
    setHasOlderMessages,
    resetWindow: resetMessageWindow,
  } = useMessageWindow({
    activeSessionId,
    activeSessionIdRef,
    messages,
    setMessages,
    setReasoningMap,
    setMsgLogIds,
    setError,
  });

  /** Sidebar に渡す統合セッションリスト（更新日時降順）。 */
  const combinedSessions: AnySession[] = useMemo(() => {
    const all: AnySession[] = [...sessions, ...scenarioSessions];
    return all.sort((a, b) => (a.updated_at < b.updated_at ? 1 : -1));
  }, [sessions, scenarioSessions]);

  /** 現在選択中セッションがシナリオかどうか。 */
  const isScenarioSession = combinedSessions.find(
    (s) => s.id === activeSessionId,
  )?.session_type === "scenario";

  /**
   * 1on1 セッション詳細（直近ウィンドウ）を画面 state へ反映する。
   * 初回のハッシュ復元とセッション選択の双方から呼ぶ。メッセージ・reasoning・ログ ID の
   * 反映（表示中の手前側を残すマージ込み）は useMessageWindow が担う。
   */
  const applySessionDetail = useCallback((detail: SessionDetail) => {
    if (detail.model_id) {
      setSelectedModel(detail.model_id);
    }
    applyMessageWindow(detail);
  }, [applyMessageWindow]);

  /**
   * 1on1 のリアクション（docs/spec/message_reactions.md）。付けた後しばらくは、
   * はるの返事・リアクションを拾うため直近ウィンドウを取り直して表示へマージする。
   */
  const refreshMessagesForReactions = useCallback(async (sessionId: string) => {
    const detail = await fetchSession(sessionId, { limit: MESSAGE_PAGE_SIZE });
    if (activeSessionIdRef.current === sessionId) applyMessageWindow(detail);
  }, [activeSessionIdRef, applyMessageWindow]);
  const {
    reactionsByMessage,
    palette: reactionPalette,
    react: handleReact,
    reload: reloadReactions,
  } = useReactions({
    sessionId: activeSessionId && !isScenarioSession ? activeSessionId : null,
    sending,
    faceToFaceMode,
    refreshMessages: refreshMessagesForReactions,
    setError,
  });

  /**
   * 開いている画面の自動の取り直し（docs/spec/history_windowing.md）。
   * キャラ発のメッセージ（能動配達の返信・speak_later・push・リアクション）をリロードなしで出す。
   * 増えた ID が無ければ画面へ反映しない（中身の同じ配列で再描画しない）。
   */
  const messagesRef = useRef(messages);
  messagesRef.current = messages;
  const isScenarioSessionRef = useRef(isScenarioSession);
  isScenarioSessionRef.current = isScenarioSession;
  const sessionsRef = useRef(sessions);
  sessionsRef.current = sessions;
  const sendingRef = useRef(sending);
  sendingRef.current = sending;
  const charactersRef = useRef(characters);
  charactersRef.current = characters;
  const refreshOpenChat = useCallback(async () => {
    // キャラ一覧は対面モードのため（別端末・visit_user で対面に入ると背景が付かないまま残る）
    const [list, chars] = await Promise.all([
      fetchSessions(),
      fetchCharacters().catch(() => null),
    ]);
    if (JSON.stringify(list) !== JSON.stringify(sessionsRef.current)) setSessions(list);
    if (chars && JSON.stringify(chars) !== JSON.stringify(charactersRef.current)) setCharacters(chars);
    const sid = activeSessionIdRef.current;
    if (!sid || isScenarioSessionRef.current) return;
    const detail = await fetchSession(sid, { limit: MESSAGE_PAGE_SIZE });
    // 取得中に送信が始まったら捨てる（反映すると末尾の楽観バブルが取得結果で置き換わる）
    if (activeSessionIdRef.current !== sid || sendingRef.current) return;
    const known = new Set(messagesRef.current.map((m) => m.id));
    if (detail.messages.some((m) => !known.has(m.id))) applyMessageWindow(detail);
    if (sendingRef.current) return;
    await reloadReactions();
  }, [activeSessionIdRef, applyMessageWindow, reloadReactions, setSessions, setCharacters]);
  useAutoRefresh({ sending, refresh: refreshOpenChat });

  /**
   * 初期データ取得。URL ハッシュに対応するセッションがあれば自動選択する。
   *
   * リロード復帰の待ち時間を削るため、ハッシュがある場合はセッション詳細も同じ Promise.all で
   * 並行して取りに行く（一覧の到着を待ってから詳細を要求すると往復が直列2段になり、
   * その間ずっと空画面になる）。詳細取得は種別が判明する前に投げるので、1on1 でなければ
   * null が返る。その場合だけシナリオとして読み直す。
   *
   * さらに手前で、前回描いた内容のスナップショットがあれば同期的に描いてしまう。
   * ネットワークを待たずに画面が戻るので、リロードされたこと自体が目に付きにくくなる。
   */
  useEffect(() => {
    const { sessionId: hashSessionId, messageId: hashMessageId } = takeLocationHash();
    if (hashMessageId) setFocusMessageId(hashMessageId);
    if (hashSessionId) {
      const snap = loadSessionSnapshot(hashSessionId);
      if (snap) {
        setActiveSessionId(snap.sessionId);
        setMessages(snap.messages);
        setReasoningMap(snap.reasoningMap);
        setMsgLogIds(snap.msgLogIds);
        // 退避時の上端判定が無い古いスナップショットは、1 ページ以上あれば「まだ上がある」とみなす
        // （API の応答が着けば正しい値で上書きされる）。
        setHasOlderMessages(
          snap.hasOlderMessages ?? snap.messages.length >= MESSAGE_PAGE_SIZE,
        );
        if (snap.modelId) setSelectedModel(snap.modelId);
      }
    }
    Promise.all([
      fetchModels(),
      fetchSessions(),
      fetchUserName(),
      fetchCharacters(),
      fetchScenarioSessions().catch(() => [] as ScenarioSession[]),
      fetchScenarioPresets().catch(() => [] as ScenarioPreset[]),
      hashSessionId
        ? fetchSession(hashSessionId, { limit: MESSAGE_PAGE_SIZE }).catch(() => null)
        : Promise.resolve(null),
    ])
      .then(([m, s, u, c, sc, sp, detail]) => {
        setModels(m);
        // 復元したセッションのモデルを一覧先頭で上書きしないこと。
        // 上書きすると最初の送信が別キャラへ届く（handleNewChat のコメント参照）。
        if (m.length > 0 && !detail?.model_id) setSelectedModel(m[0].id);
        setSessions(s);
        setUserName(u);
        setCharacters(c);
        setScenarioSessions(sc);
        setScenarioPresets(sp);
        // ref も即座に更新する。下の handleSelectSession() がこの ref を
        // 読みに来るため、setState の非同期反映を待たずに同期反映が必要。
        scenarioSessionsRef.current = sc;
        // URL ハッシュからセッションを復元する（chat / scenario の両方をチェック）
        if (!hashSessionId) return;
        if (detail) {
          setActiveSessionId(hashSessionId);
          applySessionDetail(detail);
        } else if (sc.find((sess) => sess.id === hashSessionId)) {
          handleSelectSession(hashSessionId);
        } else {
          // ハッシュ先が消えている（別端末で削除した等）。
          // スナップショットで先に描いた内容が残ってしまうので片付ける。
          clearSessionSnapshot();
          setActiveSessionId(null);
          setMessages([]);
          resetMessageWindow();
        }
      })
      .catch((e) => setError(String(e)));
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  /**
   * 1on1 の画面状態をスナップショットとして退避する（リロード復帰時の即描画用）。
   * ストリーミング中は内容が確定していないので、送信が落ち着いてから書く。
   */
  useEffect(() => {
    if (!activeSessionId || isScenarioSession || sending) return;
    if (messages.length === 0) return;
    // セッション切替の途中では「新しい ID + 前セッションのメッセージ」で 1 レンダー走る。
    // その中身を書くと復帰時に別セッションの内容を描いてしまうので弾く。
    if (messages[0].session_id !== activeSessionId) return;
    saveSessionSnapshot({
      sessionId: activeSessionId,
      modelId: selectedModel,
      messages,
      reasoningMap,
      msgLogIds,
      hasOlderMessages,
    });
  }, [activeSessionId, isScenarioSession, sending, messages, reasoningMap, msgLogIds, selectedModel, hasOlderMessages]);

  /** セッション選択時にメッセージ一覧を取得し、reasoningMap を復元する。 */
  const handleSelectSession = useCallback(async (sessionId: string) => {
    // 同じセッションの再選択（モバイルでサイドバーを閉じるためのタップ等）か、別セッションへの切替か。
    const switching = sessionId !== activeSessionIdRef.current;
    setActiveSessionId(sessionId);
    setHeaderVisible(true);
    setError(null);
    // ストリーミング中だった場合の状態をリセットする
    setSending(false);
    resetChatStreamingState();
    // 履歴ウィンドウの状態は切替時だけ捨てる。再選択で捨てると、遡って読んだ手前を
    // マージで残したときに「まだ上がある」が false のまま固定され、センチネルも
    // エクスポートの全件取得も効かなくなる（applyDetail は手前を残すと上端判定を上書きしない）。
    if (switching) resetMessageWindow();
    // シナリオ関連の状態もリセット
    resetScenarioState();
    // URL ハッシュを更新して復帰時に同じセッションを開けるようにする
    window.location.hash = sessionId;

    // セッション種別を一覧から判別する（scenarios と sessions の両方を見る）。
    // ref 経由で参照するのは、初回マウント時のハッシュ復元で setScenarioSessions 直後に
    // この関数が呼ばれた際、state closure はまだ空 [] のままで scenario と判定できないため。
    const isScenario = scenarioSessionsRef.current.some((s) => s.id === sessionId);
    if (isScenario) {
      await loadScenarioSession(sessionId);
      return;
    }

    try {
      applySessionDetail(await fetchSession(sessionId, { limit: MESSAGE_PAGE_SIZE }));
    } catch (e) {
      setError(String(e));
    }
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  /**
   * 開いたままの画面でハッシュだけが変わったら、そのセッションへ切り替える。
   * 通知を押して同じタブに来たときは再読み込みが起きないため、起動時の復元だけでは開かない。
   * 自分で書き換えたハッシュ（handleSelectSession）は開いているセッションと同じなので素通りする。
   */
  useEffect(() => {
    const onHashChange = async () => {
      const { sessionId: id, messageId } = takeLocationHash();
      // 開いているセッションを指されたときも、メッセージは寄せる（自動の取り直しで届いた時点で）
      if (messageId) setFocusMessageId(messageId);
      if (!id || id === activeSessionIdRef.current) return;
      // ページを開いた後にできたシナリオ・うつつのセッションは一覧に無く、1on1 と取り違える。
      // どちらの一覧にも無ければシナリオの一覧を取り直してから開く（1on1 は ID だけで開ける）
      const known =
        sessionsRef.current.some((s) => s.id === id)
        || scenarioSessionsRef.current.some((s) => s.id === id);
      if (!known) {
        const sc = await fetchScenarioSessions().catch(() => null);
        if (sc) {
          setScenarioSessions(sc);
          scenarioSessionsRef.current = sc;
        }
      }
      handleSelectSession(id);
    };
    window.addEventListener("hashchange", onHashChange);
    return () => window.removeEventListener("hashchange", onHashChange);
  }, [handleSelectSession, activeSessionIdRef, scenarioSessionsRef, setScenarioSessions]);

  /** セッション削除。session_type を判別して適切な API を呼ぶ。 */
  const handleDeleteSession = useCallback(async (sessionId: string) => {
    setError(null);
    const isScenario = scenarioSessions.some((s) => s.id === sessionId);
    try {
      if (isScenario) {
        await deleteScenario(sessionId);
      } else {
        await deleteSession(sessionId);
        setSessions((prev) => prev.filter((s) => s.id !== sessionId));
      }
      if (activeSessionId === sessionId) {
        window.location.hash = "";
        setActiveSessionId(null);
        setMessages([]);
        resetMessageWindow();
        resetScenarioState();
      }
    } catch (e) {
      setError(String(e));
    }
  }, [activeSessionId, scenarioSessions, deleteScenario, resetScenarioState, resetMessageWindow]);

  /** メッセージ送信。添付がある場合は先にアップロードしてから送信する。 */
  const handleSend = useCallback(async (content: string, files: File[]) => {
    if (!activeSessionId) return;

    let attachments: Attachment[] = [];
    if (files.length > 0) {
      try {
        const uploaded = await uploadAttachments(activeSessionId, files);
        attachments = uploaded.map((u) => ({ id: u.id, mime_type: u.mime_type, filename: u.filename }));
      } catch (e) {
        setError(String(e));
        return;
      }
    }

    setSending(true);
    try {
      await doStream(activeSessionId, content, attachments, selectedModel || undefined);
    } catch (e) {
      setError(String(e));
    } finally {
      setSending(false);
    }
  }, [activeSessionId, selectedModel, doStream]);

  /**
   * エクスポートダイアログを開く。
   *
   * シナリオも 1on1 も画面には直近ウィンドウしか載せていないため、ここで履歴全体を
   * 取り直す（そのまま渡すと出力が途中までになる）。1on1 は手前が残っていないときだけ
   * 表示中の messages をそのまま使う。
   */
  const handleOpenExport = useCallback(async () => {
    if (isScenarioSession && activeScenarioSession) {
      try {
        setExportScenarioTurns(
          await fetchScenarioTurns(activeScenarioSession.id),
        );
      } catch (e) {
        setError(String(e));
        return;
      }
    } else if (activeSessionId) {
      // 1on1 は手前が残っていなくても取り直す（開いていない推論の本文を持っていないため）
      try {
        setExportSessionDetail(await fetchSession(activeSessionId));
      } catch (e) {
        setError(String(e));
        return;
      }
    }
    setExportDialogOpen(true);
  }, [isScenarioSession, activeScenarioSession, activeSessionId]);

  /**
   * 推論ブロックを開いたときに reasoning の本文を取る（履歴ウィンドウは本文を持たない。
   * docs/spec/history_windowing.md「reasoning の遅延取得（1on1）」）。
   */
  const handleLoadReasoning = useCallback(async (messageId: string) => {
    const sid = activeSessionIdRef.current;
    if (!sid) return;
    try {
      const reasoning = await fetchMessageReasoning(sid, messageId);
      // 空でも入れる（undefined のままだと読み込み中の表示が続く）
      setReasoningMap((m) => ({ ...m, [messageId]: reasoning ?? "" }));
    } catch (e) {
      setError(String(e));
    }
  }, [activeSessionIdRef, setReasoningMap]);

  /** エクスポートに渡す 1on1 の reasoning マップ（全件取り直したときはそちらから組む）。 */
  const exportReasoningMap = useMemo(() => {
    if (!exportSessionDetail) return reasoningMap;
    const map: Record<string, string> = { ...reasoningMap };
    for (const msg of exportSessionDetail.messages) {
      if (msg.reasoning) map[msg.id] = msg.reasoning;
    }
    return map;
  }, [exportSessionDetail, reasoningMap]);

  return (
    /* CharacterImageProvider: アバター画像リゾルバをアプリ全体へ供給する。
       BubbleColorProvider: バブル配色の明示指定をアプリ全体へ供給する（シナリオ画面は
       内側で NPC 用のリゾルバを重ね、そこで未指定ならここへ委譲される）。 */
    <CharacterImageProvider resolve={resolveCharImage}>
    <BubbleColorProvider resolve={resolveCharBubbleColor}>
    {/* h-[100dvh]: モバイルブラウザのアドレスバーを除いた実際の表示領域に合わせる */}
    <div className="flex h-[100dvh] overflow-hidden bg-ch-bg text-ch-t1 relative">
      {/* モバイル時: サイドバー背後のオーバーレイ。タップで閉じる。 */}
      {sidebarOpen && (
        <div
          className="fixed inset-0 z-drawer-backdrop bg-black/60 sm:hidden"
          onClick={() => setSidebarOpen(false)}
        />
      )}

      <Sidebar
        models={models}
        sessions={combinedSessions}
        activeSessionId={activeSessionId}
        isOpen={sidebarOpen}
        onToggle={() => setSidebarOpen((o) => !o)}
        onSelectSession={(id) => {
          // 通知で指したメッセージは使い終わっている。残すと、画面の作り直し（1on1 ⇔ シナリオ）の後に
          // 同じセッションを開き直したとき、直近ではなくそのメッセージへ寄せてしまう
          setFocusMessageId(null);
          handleSelectSession(id);
          setSidebarOpen(window.innerWidth >= 640);
        }}
        onNewChat={(modelId) => { resetMessageWindow(); handleNewChat(modelId); }}
        onStartScenario={handleStartScenario}
        onDeleteSession={handleDeleteSession}
        onRenameSession={handleRenameSession}
      />

      <main className="relative flex-1 flex flex-col h-full overflow-hidden min-w-0">
        {/* 浮遊ヘッダー: 常時表示・背景は透過。コンテンツはこの下をスクロールする。
            バー自体は pointer-events-none で、操作可能なピルだけ pointer-events-auto。 */}
        <div className="absolute top-0 left-0 right-0 z-sticky pointer-events-none">
          <div
            className={`flex items-center gap-2 px-3 py-2.5 transition-all duration-300 ${
              headerVisible ? "opacity-100 translate-y-0 visible" : "opacity-0 -translate-y-3 invisible"
            }`}
          >
            {/* サイドバートグル（ピルボタン） */}
            <button
              onClick={() => setSidebarOpen((o) => !o)}
              className="pointer-events-auto shrink-0 flex items-center justify-center rounded-lg bg-ch-bg text-ch-t3 hover:text-ch-t1 transition-colors"
              style={{ border: "1px solid var(--ch-sep2)", boxShadow: "0 1px 3px rgba(0,0,0,0.05)", padding: "6px 8px" }}
              aria-label="サイドバーを開閉"
            >
              <svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" strokeWidth={1.5} stroke="currentColor" width={16} height={16}>
                <path strokeLinecap="round" strokeLinejoin="round" d="M3.75 6.75h16.5M3.75 12h16.5m-16.5 5.25h16.5" />
              </svg>
            </button>

            {/* タイトルチップ（角丸ピル）。セッション種別に応じて内容を切り替える。 */}
            {activeSessionId && isScenarioSession && activeScenarioSession ? (
              <div
                className="pointer-events-auto relative flex items-center gap-2 rounded-full bg-ch-bg min-w-0 max-w-[60%]"
                style={{ border: "1px solid var(--ch-sep2)", boxShadow: "0 1px 3px rgba(0,0,0,0.05)", padding: "5px 12px 5px 6px" }}
              >
                {/* シナリオタイトル + GM プリセット名のチップ。クリックでシナリオ設定モーダルを開く。
                    モーダル内でシナリオ用モデル・あらすじ用モデル・あらすじ閲覧/編集を切替可能。 */}
                <button
                  onClick={() => setScenarioSettingsTab("model")}
                  className="relative flex items-center gap-2 min-w-0"
                  title="シナリオ設定（モデル / あらすじ）"
                >
                  <span className="shrink-0 w-6 h-6 rounded-full bg-ch-s1 flex items-center justify-center text-ch-t2 text-xs">✦</span>
                  <div className="min-w-0 text-left">
                    <div className="text-ch-t1 text-sm font-semibold truncate leading-tight">{activeScenarioSession.title}</div>
                    <div className="text-ch-t3 text-2xs font-mono leading-tight truncate">
                      {scenarioPresetName ? `@${scenarioPresetName}` : "scenario"}
                      <span className="text-ch-t4 ml-1">▾</span>
                    </div>
                  </div>
                </button>
              </div>
            ) : activeSessionId ? (
              <div
                className="pointer-events-auto relative flex items-center gap-1.5 rounded-full bg-ch-bg min-w-0 max-w-[60%]"
                style={{ border: "1px solid var(--ch-sep2)", boxShadow: "0 1px 3px rgba(0,0,0,0.05)", padding: "5px 12px 5px 6px" }}
              >
                {/* モデル名チップ。クリックでモデル切り替えメニューを開く。 */}
                <button
                  onClick={() => setModelMenuOpen((o) => !o)}
                  className="flex items-center gap-1.5 min-w-0"
                  title="モデルを切り替え"
                >
                  <CharacterAvatar characterName={charNameOf(selectedModel || activeSession?.model_id || characterName)} size={24} />
                  <span className="text-ch-t1 text-sm font-semibold truncate">{selectedModel || activeSession?.model_id || characterName}</span>
                  <span className="text-ch-t3 text-2xs shrink-0">▾</span>
                </button>
                {/* モデル切り替えメニュー（キャラ/プリセット2段選択） */}
                {modelMenuOpen && (
                  <CharPresetMenu
                    models={models}
                    currentModelId={selectedModel || activeSession?.model_id || ""}
                    onApply={setSelectedModel}
                    onClose={() => setModelMenuOpen(false)}
                  />
                )}
              </div>
            ) : !sidebarOpen ? (
              <span className="pointer-events-auto flex items-center gap-2 text-ch-t1 font-bold leading-none" style={{ letterSpacing: "-0.02em", fontSize: "var(--hd-name)" }}>
                <img src="/static/favicon.svg" alt="" className="block rounded-md" style={{ width: "var(--hd-mark)", height: "var(--hd-mark)" }} />
                Chotgor
              </span>
            ) : null}

            {/* 右側ボタン群: テキスト/対面切替（1on1のみ） + テーマ切り替え + エクスポート。
                シナリオの「あらすじ」ボタンはモデルチップ側のモーダルに統合済み。 */}
            <div className="pointer-events-auto ml-auto flex items-center gap-1.5">
              {activeSessionId && !isScenarioSession && activeCharacter && (
                <button
                  onClick={() => handleToggleFaceToFace(!faceToFaceMode)}
                  title={faceToFaceMode ? "テキストモードに切り替え" : "対面モードに切り替え"}
                  aria-label={faceToFaceMode ? "テキストモードに切り替え" : "対面モードに切り替え"}
                  aria-pressed={faceToFaceMode}
                  className="flex items-center justify-center rounded-lg transition-colors"
                  style={{
                    background: faceToFaceMode ? "rgba(220, 60, 80, 0.9)" : "var(--ch-bg)",
                    color: faceToFaceMode ? "#fff" : "var(--ch-t3)",
                    border: "1px solid var(--ch-sep2)",
                    boxShadow: "0 1px 3px rgba(0,0,0,0.05)",
                    padding: "6px 8px",
                  }}
                >
                  {faceToFaceMode ? (
                    /* 対面中: user アイコン（人物） */
                    <svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" strokeWidth={1.5} stroke="currentColor" width={16} height={16}>
                      <path strokeLinecap="round" strokeLinejoin="round" d="M15.75 6a3.75 3.75 0 1 1-7.5 0 3.75 3.75 0 0 1 7.5 0ZM4.501 20.118a7.5 7.5 0 0 1 14.998 0A17.933 17.933 0 0 1 12 21.75c-2.676 0-5.216-.584-7.499-1.632Z" />
                    </svg>
                  ) : (
                    /* テキスト中: chat-bubble アイコン */
                    <svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" strokeWidth={1.5} stroke="currentColor" width={16} height={16}>
                      <path strokeLinecap="round" strokeLinejoin="round" d="M20.25 8.511c.884.284 1.5 1.128 1.5 2.097v4.286c0 1.136-.847 2.1-1.98 2.193-.34.027-.68.052-1.02.072v3.091l-3-3c-1.354 0-2.694-.055-4.02-.163a2.115 2.115 0 0 1-.825-.242m9.345-8.334a2.126 2.126 0 0 0-.476-.095 48.64 48.64 0 0 0-8.048 0c-1.131.094-1.976 1.057-1.976 2.192v4.286c0 .837.46 1.58 1.155 1.951m9.345-8.334V6.637c0-1.621-1.152-3.026-2.76-3.235A48.455 48.455 0 0 0 11.25 3c-2.115 0-4.198.137-6.24.402-1.608.209-2.76 1.614-2.76 3.235v6.226c0 1.621 1.152 3.026 2.76 3.235.577.075 1.157.14 1.74.194V21l4.155-4.155" />
                    </svg>
                  )}
                </button>
              )}
              <button
                onClick={toggleTheme}
                title={dark ? "ライトテーマに切り替え" : "ダークテーマに切り替え"}
                className="flex items-center justify-center rounded-lg bg-ch-bg text-ch-t3 hover:text-ch-t1 transition-colors"
                style={{ border: "1px solid var(--ch-sep2)", boxShadow: "0 1px 3px rgba(0,0,0,0.05)", padding: "6px 8px" }}
                aria-label="テーマを切り替え"
              >
                {dark ? (
                  /* 太陽アイコン（ライトへ） */
                  <svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" strokeWidth={1.5} stroke="currentColor" width={16} height={16}>
                    <path strokeLinecap="round" strokeLinejoin="round" d="M12 3v2.25m6.364.386-1.591 1.591M21 12h-2.25m-.386 6.364-1.591-1.591M12 18.75V21m-4.773-4.227-1.591 1.591M5.25 12H3m4.227-4.773L5.636 5.636M15.75 12a3.75 3.75 0 1 1-7.5 0 3.75 3.75 0 0 1 7.5 0Z" />
                  </svg>
                ) : (
                  /* 月アイコン（ダークへ） */
                  <svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" strokeWidth={1.5} stroke="currentColor" width={16} height={16}>
                    <path strokeLinecap="round" strokeLinejoin="round" d="M21.752 15.002A9.718 9.718 0 0 1 18 15.75c-5.385 0-9.75-4.365-9.75-9.75 0-1.33.266-2.597.748-3.752A9.753 9.753 0 0 0 3 11.25C3 16.635 7.365 21 12.75 21a9.753 9.753 0 0 0 9.002-5.998Z" />
                  </svg>
                )}
              </button>
              {activeSessionId &&
                ((isScenarioSession && scenarioTurns.length > 0) ||
                  (!isScenarioSession && messages.length > 0)) && (
                <button
                  onClick={handleOpenExport}
                  title="会話をエクスポート"
                  className="flex items-center justify-center rounded-lg bg-ch-bg text-ch-t3 hover:text-ch-t1 transition-colors"
                  style={{ border: "1px solid var(--ch-sep2)", boxShadow: "0 1px 3px rgba(0,0,0,0.05)", padding: "6px 8px" }}
                  aria-label="会話をエクスポート"
                >
                  <svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" strokeWidth={1.5} stroke="currentColor" width={16} height={16}>
                    <path strokeLinecap="round" strokeLinejoin="round" d="M3 16.5v2.25A2.25 2.25 0 0 0 5.25 21h13.5A2.25 2.25 0 0 0 21 18.75V16.5M16.5 12 12 16.5m0 0L7.5 12m4.5 4.5V3" />
                  </svg>
                </button>
              )}
            </div>
          </div>

          {/* エラーバナー（浮遊ヘッダー内・ヘッダーバーの下に表示） */}
          {error && (
            <div className="pointer-events-auto mx-3 mb-1 rounded-lg bg-red-500/10 text-red-600 dark:text-red-300 text-xs px-3 py-2 flex justify-between items-center" style={{ border: "1px solid rgba(220,60,60,0.25)" }}>
              <span>{error}</span>
              <button onClick={() => setError(null)} className="text-red-500 hover:text-red-400 ml-4">✕</button>
            </div>
          )}
        </div>

        {activeSessionId && isScenarioSession && activeScenarioSession ? (
          <ScenarioChatView
            session={activeScenarioSession}
            scenario={activeScenarioTemplate}
            npcs={scenarioNpcs}
            turns={scenarioTurns}
            focusMessageId={focusMessageId}
            hasOlderTurns={hasOlderTurns}
            loadingOlderTurns={loadingOlderTurns}
            onLoadOlder={loadOlderScenarioTurns}
            sending={sending}
            pendingBubbles={scenarioPending}
            onSend={handleScenarioSend}
            onYieldTo={handleScenarioYieldTo}
            onEditUserTurn={handleScenarioEditUserTurn}
            onDeleteUserTurn={handleScenarioDeleteUserTurn}
            onRegenerate={handleScenarioRegenerate}
            onDiscard={handleScenarioDiscard}
            onSwitchVariant={handleScenarioSwitchVariant}
            onEditResponse={handleScenarioEditResponse}
            onHeaderVisibilityChange={setHeaderVisible}
            elapsedMap={elapsedMap}
            scenarioStreamingReasoning={scenarioStreamingReasoning}
            synopsisBar={synopsisBar}
            synopsisGenerating={synopsisGenerating}
            onOpenSynopsisCreate={handleOpenSynopsisCreate}
            synopsisLastTurnIndex={scenarioSynopsis?.last_turn_index ?? -1}
          />
        ) : activeSessionId ? (
          <ChatView
            sessionId={activeSessionId}
            focusMessageId={focusMessageId}
            messages={messages}
            hasOlderMessages={hasOlderMessages}
            loadingOlderMessages={loadingOlderMessages}
            onLoadOlder={loadOlderMessages}
            characterName={characterName}
            userName={userName}
            sending={sending}
            streamingContent={streamingContent}
            streamingReasoning={streamingReasoning}
            reasoningMap={reasoningMap}
            onSend={handleSend}
            onRetry={handleRetry}
            onRegenerate={handleRegenerate}
            onDeleteMessage={handleDeleteMessage}
            onLoadReasoning={handleLoadReasoning}
            onSwitchVariant={handleSwitchVariant}
            onHeaderVisibilityChange={setHeaderVisible}
            msgLogIds={msgLogIds}
            elapsedMap={elapsedMap}
            faceToFaceMode={faceToFaceMode}
            faceToFaceBgUrl={faceToFaceBgUrl}
            attachmentKinds={attachmentKinds}
            reactionsByMessage={reactionsByMessage}
            reactionPalette={reactionPalette}
            onReact={handleReact}
          />
        ) : (
          <div className="flex-1 flex items-center justify-center text-ch-t3 text-sm px-4 text-center">
            <p>左のサイドバーからチャットを選択するか、新規チャットを作成してください</p>
          </div>
        )}
      </main>

      {/* エクスポートダイアログ */}
      {exportDialogOpen && (
        <ExportDialog
          messages={
            isScenarioSession
              ? scenarioTurnsToExportMessages(
                  exportScenarioTurns ?? scenarioTurns,
                  activeScenarioSession?.id ?? "",
                )
              : (exportSessionDetail?.messages ?? messages)
          }
          userName={
            isScenarioSession
              ? (activeScenarioTemplate?.pc_slots?.[0]?.name ?? userName)
              : userName
          }
          reasoningMap={isScenarioSession ? reasoningMap : exportReasoningMap}
          sessionTitle={
            isScenarioSession
              ? activeScenarioSession?.title
              : activeSession?.title
          }
          onClose={() => {
            setExportDialogOpen(false);
            setExportScenarioTurns(null);
            setExportSessionDetail(null);
          }}
        />
      )}

      {/* シナリオセッション設定モーダル（モデル切替 + あらすじ閲覧/編集）。
          左上モデルチップから開く。タブで「モデル」「あらすじ」を切り替える。
          synopsis タブを開いた直後にバッジを下げる（既読扱い）。 */}
      {scenarioSettingsTab !== null &&
        isScenarioSession &&
        activeScenarioSession && (
          <ScenarioSettingsModal
            presets={scenarioPresets}
            currentGmPresetId={activeScenarioSession.gm_preset_id}
            onApplyGmPreset={handleScenarioPresetChange}
            synopsis={scenarioSynopsis}
            onSynopsisChange={handleSynopsisChange}
            onOpenSynopsisCreate={handleOpenSynopsisCreate}
            disabled={sending}
            initialTab={scenarioSettingsTab}
            onClose={() => setScenarioSettingsTab(null)}
          />
        )}

      {/* あらすじ作成モーダル。閾値到達時の自動表示、または設定モーダル/バーから手動表示。
          「作成」で裏蒸留、「キャンセル」でバー表示へ降格する。 */}
      {synopsisModalOpen &&
        isScenarioSession &&
        activeScenarioSession && (
          <SynopsisCreateModal
            presets={scenarioPresets}
            currentSynopsisPresetId={activeScenarioSession.synopsis_preset_id}
            onCreate={handleSynopsisCreate}
            onCancel={handleCancelSynopsisCreate}
          />
        )}
    </div>
    </BubbleColorProvider>
    </CharacterImageProvider>
  );
}
