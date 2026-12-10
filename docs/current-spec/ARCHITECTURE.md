# Chotgor システム地図（ARCHITECTURE.md）

調査・実装の際に「どこに何があり、処理がどう流れるか」を素早く掴むための地図。
規範・哲学・運用ルールは `CLAUDE.md` を参照（この文書は構造の記述に徹する）。

> **鮮度について**: この文書は実装変更で腐る。ディレクトリ構成・処理フローを変える
> 変更を入れたら、この文書も同じコミットで更新すること。
> 最終更新: 2026-11-03（直近2ヶ月のコミットと突き合わせて棚卸し。1on1 履歴ウィンドウ・デバッグ限定操作・
> テンプレ複製・予想タグの任意化・関連文書一覧の補完）

---

## 0. 用語対訳（キャラ由来の命名 → 一言の意味）

固有名は思想上の重要語なので変えない。読解を速くするための対訳のみ置く。

| 語 | 意味（1行） |
|---|---|
| うつつ（Usual Days） | ユーザ不在時にキャラが自律的に「生活」し続ける無人シーンモード |
| めぐり（巡り / Aliveness） | タイムライン正本＋動機経済（圧力・意図・ゲート・行動権）の総称 |
| 封筒（envelope） | `timeline_events` の1行（存在・順序・相手・時刻。中身は source_table/source_id で JOIN） |
| 生活カレンダー（Living Schedule） | `schedule_entries` による週次予定。読み取り時に占有圧最大が勝つ |
| ②導出 | 週次バッチが固定予定からうつつシーンを選出する段 |
| ③突発 / 伏せ枠 | 世界起点の突発予定。pending 配置→発火時に GM が具体化（未来予定としては出さない＝ネタバレ防止） |
| 轢き判定 | ③突発の発火時、占有圧最大の予定が既存予定を上書きする裁定 |
| 玉突き裁定（dilemma） | ③に轢かれた予定を本人が cancel/reschedule/不満化する処理 |
| 聖域化 | 対面中は③④を保留し②シーンを捨てる保護 |
| 発話予約（speak_later） | キャラ発の時限発話。`speech_reservations` に時刻＋用件メモを仕掛け、時刻到来で本人が発話を生成（キャラ向け文言では「予約」と言わない） |
| 計器（instruments） | 監査層（Tier 1 インバリアント / Tier 2 スメル / Tier 3 判定巡回） |
| 決定ログ | `scheduler_decisions`。無人機構の評価1回ごとの結果と理由（追記型） |
| ダイヤル | `characters.timeline_dial`（0〜3）。めぐり機構の強度切替 |

---

## 1. プロセス構成（実行時トポロジー）

```
┌──────────────────────────┐      ┌─────────────────────────────────┐
│ React frontend (vite)    │      │ Chotgor backend (FastAPI)        │
│ 開発: localhost:3000     │─────▶│ Windowsホスト直実行 port 8000    │
│ /api /v1 /ui をproxy     │      │ 起動: run.bat                    │
│ 常用: npm run build →   │      │                                  │
│  frontend/dist           │      │  ├ チャットUI(SPA)  /app/        │
└──────────────────────────┘      │  ├ 管理UI (Jinja2)  /ui/         │
┌──────────────────────────┐      │  ├ OpenAI互換API    /v1/         │
│ Claude Code CLI          │      │  ├ チャットAPI      /api/...     │
│ (claude_cliプロバイダー) │      │  └ 夜間バッチスケジューラー      │
│  └ mcp_server.py         │─────▶│     (Chronicle / Forget)         │
│    (stdio, 薄いproxy)    │ HTTP └───────┬─────────────┬───────────┘
└──────────────────────────┘              │             │
                                          ▼             ▼
┌─────────────── Docker ────────────┐  ┌────────────┐ ┌─────────────┐
│ ollama (chotgor-ollama-1) :11434  │  │ SQLite     │ │ LanceDB     │
│ infinity (embedding)      :7997   │  │ data/      │ │ data/       │
└───────────────────────────────────┘  │ chotgor.db │ │ lancedb/    │
                                       └────────────┘ └─────────────┘
```

- **常用アクセスはビルド済みSPA（`/app/`）**。`cd frontend && npm run build` の出力
  `frontend/dist` を backend が配信する（`main.py: SpaStaticFiles`）。vite dev server (:3000) は
  開発中だけ使う。dev server の HMR クライアントは、切れた WebSocket の再接続に成功すると
  無条件で `location.reload()` するため（`vite/dist/client/client.mjs`）、タブを離れるたびに
  WebSocket が切れるモバイルでは「タブを開くたび毎回リロード」になる。
  - 資産は内容ハッシュ付きファイル名なので immutable、`index.html` は `no-cache`
    （キャッシュさせると再ビルドしても古い JS を掴み続ける）。
  - 棄却案: `server.hmr: false` で dev server のまま常用する。変更は1行で済むが PC 側の
    開発でも HMR を失う。ビルド配信なら初回表示も速く（dev は数百モジュールを個別配信する）、
    API が同一オリジンになり proxy も不要なので、そちらを採った。
- **backendはWindowsホスト直実行**（Docker不可。uvicornのSelectorEventLoopでは
  `asyncio.create_subprocess_exec` が使えないため、subprocessは
  `asyncio.to_thread(subprocess.run, ...)` で回避している）。
- **mcp_server.py はbackendの薄いプロキシ**。Claude CLI がスポーンし、
  `/api/mcp/tools` 経由でツールを動的取得して中継する。自前で LanceStore を開かない。
  キャラクターIDなどの状態は環境変数（`CHOTGOR_CHARACTER_ID` 等）→HTTP で伝搬する
  （Pythonのプロセス内状態はCLI越しには届かない）。
- **infinity が落ちると記憶系が縮退する**。embedding 失敗は `EmbeddingError` として
  service 層へ伝播し、ユーザには UI スケッチ欄の `recall_error`、キャラクター本人には
  システムプロンプト内の運用告知ブロック（`request_builder._build_memory_notice_block`）で
  通知される。切り分けはまず `curl http://localhost:7997/`。

## 2. リポジトリ地図（ディレクトリ責務）

### backend/

| パス | 責務 |
|---|---|
| `main.py` | エントリポイント。lifespan でストア・マネージャー・ChatService を初期化し `app.state` に集約。Chronicle/Forget/うつつ（Usual Days）スケジューラーもここで起動 |
| `api/` | HTTPエンドポイント層（ルーター）。下の「APIルーティング一覧」参照 |
| `api/ui/` | 管理UI（Jinja2 サーバーサイドレンダリング）。dashboard（`/ui/` 入口。LLM 使用量の In/Cache/Out とキャッシュ率）/ characters / memories（削除ボタンはデバッグモード `CHOTGOR_DEBUG=1` のときだけ）/ presets（`/ui/model-presets`）/ scenarios（テンプレートの複製 `POST /ui/scenarios/{id}/duplicate` — テンプレ定義と NPC を写し、セッション・ターンは写さない。うつつ専用は対象外）/ settings / instruments（計器）/ forecast（予報）/ timeline（ダイヤル）。共通部品は `common.py`。編集フォームは自動保存＋楽観ロック（下の「設定フォームの楽観ロック」参照） |
| `api/logs_ui/` | デバッグログ閲覧UI（`/ui/logs`）と JSON API（`/api/logs`）。Chotgor 起点の 1on1 応答（能動配達・発話予約。`log_context.SYSTEM_MAIN_SOURCE_TYPES`）もメイン行として Chat タブに出し、発信元は system |
| `services/` | ビジネスロジック層。チャット・シナリオ・記憶・キャラクター問い合わせ |
| `providers/` | LLMプロバイダー抽象層。`base.py`（`BaseLLMProvider`）＋ anthropic / claude_cli / google / ollama / openai / openrouter / sakura / sarashina / xai の9実装。`registry.py` が生成・ディスパッチ（露出順は `PROVIDER_ORDER`）。`jev_client.py` は TypeSafe Jev（文章を生成せず yes/no・選択・段階スコアの確率を返す判定モデル）のクライアントで、チャット不可のため registry には載せない（キーは `jev_api_key` → 環境変数 `JEV_API_KEY`）。なりゆき judge のエンジンとして選べ（`ambience_judge.JudgeEngine` が LLM と同じ口に揃える）、ログも LLM プロバイダーと同じ形式で残す。`sakura` は さくらの AI Engine（Kimi 等）で、推論トークンが枠を食い潰して本文が空になるため `DEFAULT_MAX_TOKENS=None`（上限指定なし）。`sarashina` は SB Intuitions の Sarashina API で、仕様外パラメータを 400 で弾くため OpenAIProvider のフック（`_MAX_TOKENS_PARAM` / `_STREAM_INCLUDE_USAGE` / `_prepare_api_messages` / `_assistant_tool_message`）で送信内容を絞る（content は文字列のみ＝画像不可） |
| `repositories/` | 永続化層。`sqlite/`（ORM・migration・機能別 store mixin）と `lance/`（ベクトルストア、テーブル別 ops）、`embeddings.py`（embedding プロバイダー） |
| `character_actions/` | キャラクターが使うツール（inscribe / recall / carve / WMスレッド操作 / take_leave / web_search / read_dear_ghost ＋文脈別ツール）の定義・タグ抽出・実行 |
| `adapters/openai/` | OpenAI互換API（`/v1/models`, `/v1/chat/completions`）。外部クライアント向けの残存経路 |
| `batch/` | 夜間バッチ。`chronicle_job.py`（WM棚卸し・蒸留、設定時刻デフォルト03:00。棚卸し時に Open×Close の類似検出で「もう決着済みの話題を Open のまま抱えていないか」の気づき材料を提示する＝判定のみで close はしない）と `forget_job.py`（長期記憶の忘却、04:00固定）。加えて `retrace_job.py`（WM の時制の辿り直し。スケジューラーには載せず API から手動起動する単発バッチ） |
| `lib/` | 横断ユーティリティ。`tag_parser`（非tool-useプロバイダーのタグ抽出・**現役**）、`debug_logger`、`debug_log_archiver`（生ログの月次退避）、`time_awareness`、`jp_holidays`（内閣府 `syukujitsu.csv` の自動取得・キャッシュと祝日判定。生活時間割の `holidays_as` と時刻表示の祝日名が引く）、`web_fetch`、`log_context`、`usage_recorder`（LLM使用量記録）、`tool_event_recorder`（ツール実行イベント記録 → `tool_call_events`。Logs画面のツール使用表示の source of truth）、`instrument_recorder`（計器アラームの発火口。どこからでも呼べる）、`sse_runner`（SSE送出と生成の分離。1on1／シナリオ共用）、`optimistic_lock`（設定フォームの楽観ロック＝端末間の先祖返り防止）、`attachments`（添付の受け入れMIME判定＝`attachment_kind` の唯一の根拠）、`initiative_budget`（キャラ自発リクエストの日次予算。reach_out と speak_later が共有）、`notify`（プッシュ通知。LocalLauncher のハブへ渡し、届け先トピック・名乗り・アイコンはハブ側の設定）、`stream_json`（Claude CLI の NDJSON 入出力）、`lenient_json`（LLM 応答の壊れた JSON 救済）、`utils` |
| `mcp_server.py` | Claude CLI 用 MCP stdio サーバー（backendへのHTTPプロキシ） |
| `templates/` + `static/` | 管理UIのJinja2テンプレートと `chotgor.css`（デザインシステム。規約は CLAUDE.md）。色は自作サービス共通の `static/theme.css`（platform-kit の `theme/theme.css` の写し。Chotgor が書くのはテーマ色 `--seed: oklch(54% 0.13 158)` だけで、地・面・線・字は緑の色相のまま決まった明るさと鮮やかさで作られる）を `chotgor.css` より先に読み、`chotgor.css` の `--ch-*` はその色へ向ける。メモリの種類・キャラの状態・グラフの系列など、共通の色に無い意味の色は `chotgor.css` が持つ。字（英数字は DM Sans、ラベル・見出し・メタの等幅は JetBrains Mono、日本語は OS の字）・字の大きさの 4 段（`--fs-*`）・角の丸みの 3 段（`--r-*`）も `theme.css` が決め、字のファイルは `static/fonts/` に並べて置く。写しのずれ（字のファイルも含む）は `tests/test_theme_copy.py` が見張る。画面上の帯（`base.html` の `.ch-topbar`）も共通の形（`theme.css` の `--hd-*`：半透明・高さ 48px・紋章 `favicon.svg` 28px + 名前 18px）で、主要ナビは帯の下の 2 段目に横一列で置き、≡ で開け閉めする。閉じた状態は localStorage の `chotgor.navClosed` に覚え、ページを移っても保つ（描く前に読んでちらつかせない）。本文（`.ch-shell`）の幅は共通の `--w-main`（960px、左右の余白込み）の 1 段だけで、ログ・予報の画面も同じ幅。帯の 1 段目・2 段目の中身も同じ幅・同じ余白で止め、紋章の左端を本文の左端にそろえる |

### services/ の内訳

| パス | 責務 |
|---|---|
| `services/chat/` | 1on1チャット本流。`service.py`（ChatFlow の再エクスポート）、`request_builder.py`（安定ブロック＝システムプロンプト＋変動ブロック＝ターン注釈の二層組み立て）、`request_factory.py`、`content.py`、`indexer.py`（履歴を LanceDB `chat_turns` へ upsert）、`models.py` |
| `services/chat_flow/` | 1キャラ1ターンの共通骨（1on1 / シナリオPC / うつつPC が共用）。`flow.py`（ChatFlow: tool-use経路／タグ経路のディスパッチ・power_recall 再帰）、`preparation.py`（ターン前処理: 想起・WM・URL fetch・プロンプト構築 → PreparedContext）、`ambience_flow.py`（なりゆき: 別れ検出・疲労離席の起動）、`scene_loop.py`（SceneLoop 抽象）、`strategies/one_on_one.py`（1on1 のターン戦略）。**プロバイダ由来エラーは発話（`text`）と分けて `provider_error` チャンクで流す**（消費側で扱いが違う: 1on1/OpenAI互換=text相当で表示・保存、シナリオ/うつつPC=`pc_runner` が LLMApiError へ変換し発言ナシ扱い） |
| `services/scenario_chat/` | シナリオ（TRPG風）チャット。`engine.py`（SceneEngine / EnsembleEngine）、`service.py`（API から呼ばれる入口）、`loop_strategies.py`（GM↔PC の連鎖・ルーティング・無人ループ）、`pc_runner.py`（PCスロット駆動）、`prompt_builder.py`、`parser.py`（`ScenarioChatParser` — `@話者:` の分割・`yielded_to`）、`template_tags.py`（値タグ 1 段展開）、`context.py`、`format_speech.py`、`serializers.py`、`synopsis.py` / `auto_synopsis.py`（あらすじ）、`turns.py`、`mention.py`、`scene_close.py`（[SCENE_CLOSE] 検出・除去）、`external_scenes.py`（うつつPCへ「同じ世界軸の直近シーン全部」を単一 user メッセージで渡す整形）、`usual_days.py`（うつつのセッション管理・演出素材・シーン駆動） |
| `services/memory/` | 記憶管理。`manager.py`（InscribedMemoryManager: SQLite=メタデータ source of truth、LanceDB=ベクトルの協調）、`working_memory_manager.py`（WMスレッド）、`decay.py`（時間減衰の共通数式）、`format.py`（記憶ブロックの整形）、`reindex_service.py`（embedding変更時の全再構築） |
| `services/character_query.py` | **「キャラクターに聞く」共通入口**。バッチ処理など通常チャット以外からの問い合わせを、1on1同等のシステムプロンプト（WMブロック込み）で実行する。`ask_character` / `ask_character_with_tools`（`return_response=True` で応答テキストも取れる）。ANTICIPATE_RESPONSE ガイドは付与しない（予想は次ターンを受け取る相手がいるチャット前提の機能のため） |
| `services/timeline/` | **めぐり（巡り / Aliveness）の投影層＋予報層**。封筒正本（timeline_events）を観測者クラス（self / world_frame / user_ui）別の可視性ポリシーでフィルタする `projector.py`。GM への「現実の接触の記録」ブロックもここ。`forecast.py` は予報パネルの集約純関数（診断・カレンダー・圧力の無風外挿・配達シミュレータ。LLM 不使用） |
| `services/instruments/` | 計器（監査層）。Tier 1 巡回インバリアント・Tier 2 スメル検知器（正規表現）・Tier 3 判定巡回（LLM サンプリング）。アラームは `lib/instrument_recorder.py` 経由でどこからでも発火できる |
| `services/pressure/` | 圧力（社会圧・退屈圧・体調圧）。封筒の導関数として毎回計算する純関数（保存しない）＋体質インタビュー（`pressure_profile` 初期化） |
| `services/intents/` | 意図（「〜したい」の経済層）。意図圧の読み取り時計算（**起点からの経過日数のみ・源圧は掛けない**。起点＝created_at と最終 `intent.settled` の遅いほう）・終端遷移の候補挙げ（settled 起点で14日超 active）・拾い上げ（Chronicle 同乗＋うつつ完走後）・計器メーター（在庫/settled発生数/最大意図圧） |
| `services/gate/` | 応答可能性ゲート。`check_availability` 純関数（従来経路: away > 対面 > うつつ進行中 > 生活時間割 ／ 生活カレンダー経路: away > 対面 > schedule_entries 占有圧最大 > OnTime。本人の離席 away は対面中でも効く。就寝中に始めた対面は本人が `wake_up` するまで offline＝眠ったまま — `face_to_face_sleep.py`・schedule_plan.md §7.7）・メッセージ預かり（escrow）・能動配達（従来: 復帰＋ジッター ／ 生活カレンダー: チェック間隔格子＋決定論 reply_rate 判定 `resolve_delivery_due`）・発話予約の発火（`speech_reservation.py` — speak_later の毎分走査・24h expire・`spontaneous_initiative_daily_cap` を reach_out と共有・`_deliver_session` 共用）・疲労離席の発火式 |
| `services/schedule/` | **生活カレンダー（Living Schedule）**。`plan_parser.py`（[PLAN]/[EVENT] 行パーサ・24時超え表記・テンプレ裸変換・配達値個別上書き）・`weekly_batch.py`（週次バッチ①GM生成→②本人問い合わせ→schedule_entries template 層入れ替え＋③伏せ枠配置。層フォールバック=前週→テンプレ裸。冪等キー=キャラ別対象 ISO 週）・`scene_selection.py`（②導出のうつつシーン選出＝占有圧上位50%＋ランダムの決定論純関数）・`events.py`（③世界突発の確率配置＝pending 伏せ枠・発火時 GM 具体化→轢き判定（占有圧最大が勝つ）→insert→シーン）・`dilemma.py`（玉突き裁定＝③に轢かれた予定を本人が cancel/reschedule/不満化） |
| `services/actions/` | 会話外行動権（`runner.py`）。閾値評価（無料。意図圧降順の上位4件・直近3日に実行した意図はクールダウンで除外）→本人問い合わせ→実行（push / 調べもの / 臨時うつつ）→帰還（満ちた/一区切り/まだ）のループ。push 実体 `execute_push` は `reach_out` とも共有 |

### character_actions/ の内訳

| モジュール | ツール / 役割 |
|---|---|
| `tool_specs.py` | **ツール定義の単一ソース（ToolSpec 台帳）**。全文脈共通の BASE_TOOL_SPECS ＋文脈別の CONTEXT_TOOL_SPECS。ここに1件足せば executor.ANTHROPIC_TOOLS / OPENAI_TOOLS・MCP tools/list・context_tools の出し分けへ自動反映される |
| `executor.py` | ToolExecutor（tool-use 実行の中枢。定義リストは tool_specs.py から生成） |
| `inscriber.py` | `inscribe_memory` — 長期記憶への刻み込み |
| `recaller.py` | `power_recall` — 能動的記憶検索 |
| `carver.py` | `carve_narrative` — inner_narrative の自己書き換え |
| `threader.py` | `post` / `read` / `close` / `reopen` / `merge`_working_memory_thread(s) ＋ `read_working_memory_list` — WMスレッド操作（最高頻度。post は thread_id 省略で新規作成。list は一覧に載らない close 済みを取りに行く導線） |
| `web_searcher.py` | `web_search` — Tavily 経由の外部検索 |
| `leaver.py` | `take_leave` — 本人宣言の離席（away 設定＋chat.farewell 封筒） |
| `guide_reader.py` | `read_dear_ghost` — キャラ向けガイド `docs/explain/DEAR_GHOST.md` を章・節単位で読む（読み取り専用。section 省略で目次） |
| `messenger.py` | `reach_out`（うつつ専用・現実へのプッシュ送信＋visit=対面ON＋うつつポーズ要求）／ `visit_user`（1on1専用・対面モードON）。push 実体は `services/actions/runner.execute_push` を共有。日次予算は `spontaneous_initiative_daily_cap`（キャラ自発のリクエストのみ消費。預かり配達はユーザ起点なので消費しない）を発話予約と共有 |
| `rescheduler.py` | `override_schedule`（1on1専用・当日予定の一時上書き）。state=OnTime/haru/adhoc/occupancy0.85 のエントリを insert するだけ（占有圧最大が勝つ読み取り解決）。`parse_until_time` は 24時超え表記対応・常に24h以内 |
| `schedule_peeker.py` | `peek_at_schedule`（1on1専用・対面中も出る予定の pull 窓・読み取りのみ）。`at` の時刻の予定＋前後2件、省略時は外の時刻。外の時刻より未来は template／本人上書きのみ（伏せ枠・突発は出さない）。対面中の二つの時計は schedule_plan.md §7.6 |
| `waker.py` | `wake_up`（1on1・対面中に眠っている間だけ露出）。眠りマーカーを外して起床マーカーを立て、寝起きの手助け文を返す。眠り判定・マーカー・ターン注釈 `{block_sleep}` の素材は `services/gate/face_to_face_sleep.py`（schedule_plan.md §7.7） |
| `later_speaker.py` | `speak_later`（1on1専用・キャラ発の時限発話の仕掛け）。時刻＋用件メモを speech_reservations へ pending insert（本文は発火時に本人が生成）。未来 availability は無風仮定で仕掛け時にエラー判定・72h horizon・同一セッションの pending は superseded に倒して置き直し。発火は `services/gate/speech_reservation.py` |
| `context_tools.py` | **コンテキスト別ツール出し分けの単一判定点**。reach_out=うつつのみ（cap到達日は非露出）／visit_user=1on1かつ対面OFF／override_schedule=1on1かつ生活カレンダー有効／speak_later=1on1かつ発話予約有効（speak_later_enabled=1）／wake_up=1on1かつ対面中に眠っている間。消費者は3系統: ①flow.py→provider.extra_tools（in-process tool-use）②mcp_server.py→GET /api/mcp/tools?character_id&origin&session_id（claude_cli）③flow.py→build_system_prompt(context_tool_hints) |
| `intent_settler.py` | `[INTENT_SETTLED:]` / `[INTENT_FULFILLED:]` タグ抽出・ID解決（短縮8桁の前方一致）・適用。1on1 会話の最中に意図の決着を本人が宣言する受け口で、**anticipator と同じ全プロバイダー一律テキストタグ**（ツール化しない）。settled は終端せず意図圧の起点だけを今へ移す |
| `anticipator.py` | `[ANTICIPATE_RESPONSE:]` タグ抽出（相手の反応への期待）。1on1 では**任意**（書かなくてもよい。2026-10-07 にガイドを「必ず1つ」から改めた。シナリオ GM 側の指示は従来どおり）。**予想の対象は相手（1on1=ユーザ／シナリオ GM=PC）の反応だけ**に限定し、それを受けた自分・NPC の返し方は書かせない（予想が次ターンの台本になる自己成就の遮断。GM 側の同趣旨の規則は `scenario_chat/prompt_builder.py` の出力規則） |
| `ambience_judge.py` | なりゆき judge（判定）: LLM がキャラクターの感情状態を毎ターン外部判定。judge プリセットは `judge_preset_id`。将来は場所ラベル等の軸も担う |
| `character_context.py` | 通常チャット以外でキャラクターとして問い合わせる際の共通コンテキストブロック構築 |
| `tool_tags.py` | ツール名⇔タグ名・ログ表示ラベル/色の集約 |

### frontend/src/

| パス | 責務 |
|---|---|
| `App.tsx` | ルートコンポーネント（状態はフックへ抽出済み） |
| `api/` | backend 呼び出し層。`chat.ts` / `scenario.ts` / `logs.ts` / `translate.ts` / `sse.ts`（SSE共通処理） |
| `hooks/` | 状態管理フック。`useSessions` / `useChat` / `useScenarioChat` / `useMessageWindow`（1on1 履歴ウィンドウの取得層）/ `useInfiniteScrollTop`（遡り読み込みのセンチネル監視と位置補正。1on1・シナリオ共用）/ `useAnchorScroll`（生成中の最下端追従・応答完了時と開いた直後の起点寄せ。`lib/scrollAnchor.ts` を使う。1on1・シナリオ共用。応答完了は `sending` の解除で判定するので、確定直後に落とし後追いの再取得は待たない）ほか |
| `components/` | UI。`ChatBubbles/` と `ScenarioChatView/` は責務別ディレクトリに分割済み |
| `theme.css` + `index.css` | 色。`theme.css` は管理UIと同じ自作サービス共通の配色の写しで、`index.css` が先頭で読み込み、テーマ色 `--seed` を書く。Tailwind の `ch-*` 色（`tailwind.config.js`）は `--ch-*` を経て共通の色（`--bg`・`--sf`・`--ink` など）を指す。字・字の大きさ（`text-2xs`〜`text-base`）・角の丸み（`rounded`〜`rounded-2xl`）も `tailwind.config.js` で共通の段へ寄せ、字のファイルは `src/fonts/`。明るい／暗いは `hooks/useTheme.ts` が `<html>` の `data-dark` と `data-theme` を付け替える（`data-theme` は共通の配色が見る）。チャットは会話を画面いっぱいに見せるため帯を持たず、横の一覧の頭（`Sidebar.tsx`）と、一覧を閉じた時に出る名前だけを共通の帯の寸法（高さ 48px・紋章 28px + 名前 18px）に合わせる。会話の列と入力欄の幅は共通の `--w-main`（960px、左右の余白込み） |
| `lib/` | UI に依存しない補助。`sessionSnapshot.ts`（1on1 の画面状態を sessionStorage へ退避し、リロード復帰で API 応答を待たずに即描画する。スクロール位置は退避しない）、`scrollAnchor.ts`（応答完了時・セッションを開いた時（リロード・サイドバーからの切替）に、直近の送信の起点＝最後のユーザ発話を画面上端へ寄せる。開いた直後は上側の高さが後から伸びても起点を上端に留め直す（ユーザ操作か一定時間で解除）。1on1 とシナリオで共有） |

### data/（gitignore対象）

| パス | 内容 |
|---|---|
| `data/chotgor.db` | SQLite。キャラクター・セッション・記憶メタデータ・設定の source of truth |
| `data/lancedb/` | LanceDB。`inscribed_memories` / `chat_turns` / `definitions` / `working_memory_threads` の4テーブル（単一テーブル＋`character_id` フィルタ方式） |
| `data/syukujitsu.csv` | 内閣府の祝日一覧のキャッシュ。`lib/jp_holidays.py` が無い／30日より古いときに自動取得する（失敗時は手元のファイルで続行） |
| `data/uploads/` | チャット添付の実体（画像・音声・テキスト）。ファイル名は添付ID（拡張子なし）、種別・MIME は `chat_attachments` 側 |

### debug/ ・ logs/（gitignore対象）

| パス | 内容 |
|---|---|
| `debug/{request_id}/` | `CHOTGOR_DEBUG=1`（`run.bat -debug on`）時のリクエスト単位の生ログ。Logs UI が `debug_log_entries.raw_dir` 経由で参照する。フォルダが無くても `api/logs_ui/entries.py` の `raw_path.exists()` ガードで素通りするため UI は壊れない（一覧・発話・応答・reasoning は DB 側に残る） |
| `debug/_archive/` | 月単位で tar.gz 化した過去ログ。`lib/debug_log_archiver.py` が日次スケジューラ（05:30）から畳む。復元は `tar -xzf debug/_archive/debug_YYYYMM.tar.gz` |
| `logs/chotgor.log*` | アプリケーションログ（10世代ローテーション） |

## 3. 主要処理フロー

### 1on1チャット（本流）

```
frontend useChat
  → POST /api/chat/sessions/{id}/messages/stream   (api/chat.py)
  → ChatService (services/chat/service.py)
      1.  長期記憶を想起（RAG）→ 想起記憶ブロック（ターン注釈側 {block_memories}）
          クエリは「最新userメッセージのタグ除去後・末尾 N 文字」。末尾なのは最新発話が
          末尾にあり、embedding が超過分を先頭優先で切るため（current-spec/memory_recall_algorithm.md §0）
      1b. ワーキングメモリ取得 → スレッド一覧/固定注入（システム {block_wm_all} / {block_wm_fixed}）
          + heat 想起（ターン注釈側 {block_wm_recalled}）
          一覧は Open 全件 + close 済み直近ぶん（省略分は本数を告知し read_working_memory_list へ誘導）、
          heat 想起は下限つき TopK。**クエリは長期記憶と別**（直近数件の会話を連結する。
          相槌ターンで話題が沈むため。§0）。式と閾値は §2.1、分量規定は §4
          （いずれも current-spec/memory_recall_algorithm.md）
      2.  メッセージ内URLの自動fetch → fetched ブロック（ターン注釈側 {block_fetched}）
      3.  request_builder が二層で組み立て（プロンプトキャッシュ対応。二層化の根拠は
          request_builder.py モジュール docstring）:
          - build_system_prompt: 安定ブロックのみ（前提/キャラ/ユーザ像/対面・非対面注釈/WM一覧・固定/inner_narrative/ガイド）
            - 対面・非対面注釈 `{block_face_to_face}` は **1on1 専用の三値**（`face_to_face`: None=1on1以外で注釈なし /
              True=対面「同じ空間にいる」 / False=非対面「それぞれ自分の場所にいる・直接接触はできない」）。
              非対面側は visit_user が露出しているときだけ「対面に切り替えられる」旨を添える。
              目的は非対面中の「同じ空間にいる」描写（身体接触・視線など）の抑止。
              **棄却**: 非対面注釈を `face_to_face=False` 全般へ出す案 — シナリオ PC・うつつ・バッチは
              既定が False のため「それぞれ自分の場所にいる」が誤爆する。そのため既定を None にして三値化した
          - build_turn_annotation + append_turn_annotation: 変動ブロック（想起記憶/時刻/fetched/
            WM heat想起/圧力・意図/前回期待）を `<turn_context>` で包んで最新userメッセージ
            末尾へ注釈として付加（LLMリクエスト限り。DB履歴には残らない）
      4.  providers/registry 経由でプロバイダーへディスパッチ（SSEストリーミング）
      5.  応答からツールタグ/tool-use を処理（Inscriber / Carver / Anticipator…）
      6.  履歴を SQLite 保存 + indexer が LanceDB chat_turns へ upsert
      7.  debug_logger がログ記録
```

- **添付（画像・音声・テキスト）は「最新ターンにだけ存在する」**。
  アップロードは `POST /api/chat/sessions/{id}/attachments`（受け入れ MIME の判定は
  `lib/attachments.attachment_kind` が唯一の根拠）、実体は `data/uploads/{添付ID}`、
  メタデータは `chat_attachments`（種別カラムは持たず mime から導出。ファイル名は `filename`）。
  MIME が当てにならないテキスト（`.md` が空 MIME 等）はアップロード時に拡張子から
  `text/plain` へ正規化して保存する（`resolve_upload_mime`）。
  送信時、最新ターンだけ `services/chat/content.build_message_content` が
  コンテンツパート（画像 = `image_url` の data URL / 音声 = OpenAI 準拠の `input_audio` /
  テキスト = `<file name="…">…</file>` で包んだ text パート）
  へ載せ、履歴側は `build_1on1_history` が痕跡テキスト（`[画像を見せた]` /
  `[音声を聴かせた]` / `[テキストファイルを渡した: 名前]`）へ落とす。実体を毎ターン再送しないのが目的で、印象を残すかは
  キャラクター自身が `inscribe_memory` で決める。
  **音声を受け取れるのは Gemini（`google`）だけ**（Anthropic は音声入力を持たない）。
  能力は `BaseLLMProvider.SUPPORTED_ATTACHMENT_KINDS` が宣言し、`/v1/models` の
  `attachment_kinds` としてフロントへ渡り、FileDialog の accept・選択後の MIME 検査・
  送信 API の 400 の三段で「渡らないのに渡ったように見える」状態を作らせない。
  テキストは全プロバイダーが受け取れる（1 MB 超はアップロード時に 400）。入力欄への
  クリップボード貼り付け（画像等）も同じ添付経路に乗る（`MessageInput.tsx`）。
  設計と不採用案は `docs/planned/audio_attachment_plan.md`・`docs/planned/text_attachment_plan.md`。
- **履歴の転送・描画はシナリオと同じ直近ウィンドウ方式**（2026-11-03 横展開）。SPA は
  `GET /sessions/{id}?limit=60` で末尾 60 件と `has_older_messages` を受け取り、上端に近づくと
  `GET /sessions/{id}/messages?before=<message_id>&limit=60` で 1 ページずつ遡る（無限スクロール）。
  カーソルと並び順は `(created_at, rowid)` の複合キー（`chat_messages` に `turn_index` 相当の列が無く、
  `created_at` は続けて insert した行が同時刻になりうるため。第 2 キーを id＝乱数 UUID にすると挿入順が
  崩れるので rowid。`chat_store._message_order` が唯一の定義で、ウィンドウ・全件・最新ターン判定・
  以降削除が同じ順を使う）。「まだ上があるか」は N+1 件取って余るかで厳密に出す。
  ウィンドウがキャラ発話だけで埋まった場合、枝ナビの起点（最新ユーザ発話）はウィンドウ外から
  `get_last_chat_message(role="user")` で引く。
  スクロール機構（`useInfiniteScrollTop`）はシナリオと共有、取得層（`useMessageWindow`）は個別。
  `limit` 省略時は従来どおり全件（LLM へ渡す履歴・エクスポートは全件経路）。
  詳細・裁定は `docs/planned/scenario_history_perf_plan.md`「1on1 への横展開」。
- **SSE 送出と生成は分離されている（`lib/sse_runner.py`。1on1／シナリオ共用）**。
  生成本体（LLM 呼び出し〜DB 保存）は `asyncio.Task` で走り、送出側は Queue を読むだけ。
  **クライアントが切断してもタスクは cancel せず完走させる** — 保存が `yield` より後ろに
  ある構造上、素朴に書くと切断で応答が丸ごと巻き戻る（LLM は完走・課金済みなのに
  `scenario_turns` / `chat_messages` に何も残らない事故が実際に起きた）。あわせて無通信時は
  heartbeat（`: ping` コメント行）を流し、切断そのものを減らす。切断は
  `log_warning("sse_disconnect", ...)` で MAIN 行に記録される。経緯・不採用案は
  `docs/planned/sse_disconnect_resilience_plan.md`。
- **引き直し（再生成）は「新しい応答が確定するまで旧応答を消さない」**。
  フロントは削除 API を呼ばず、`regenerate_from`（起点となる直前のユーザ発話ID）を付けて
  同じ stream API を叩く。サーバはその発話を作り直さずに使い回し（履歴からは置き換え対象の
  旧ターンを除外する）、応答が確定した瞬間にだけ旧ターンを `delete_chat_messages_from` で
  落として置き換える。旧実装は「先に消してから再送」だったため、モデルがエラーを返すと
  元の応答が DB ごと失われ（封筒も無駄に retracted され、宙に浮いたユーザ発話が残り）、
  引き直しガチャを外すとユーザ発話を編集し直すまで再試行できなかった。
  引き直しは配達済みターンのやり直しなので、応答可能性ゲート（預かり判定）は通さない。
  **最新ターンの引き直しでは旧応答を消さず `chat_message_variants` へ退避**し、
  UI の枝ナビ（◀ 2/3 ▶）で選び直せる（`POST /sessions/{sid}/variants/activate`）。
  退避は別テーブルなので `chat_messages` を読む既存経路からは見えない。退避時は
  封筒 retract と LanceDB `chat_turns` からの削除、復元時は封筒 append と再登録を行う。
  過去ターンからの引き直しは従来どおり物理削除。経緯・不採用案は
  `docs/planned/chat_turn_variants_plan.md`。
  発話そのものを書き換える**編集**は従来どおり「以降を削除して再送」（発話が変わる以上、
  それに対して引いた応答は無効なので残さない）。
- tool-use 対応プロバイダーはネイティブ function calling、非対応（Claude CLI / Ollama 等）は
  `lib/tag_parser.py` による `[TAG:...]` 抽出でツールを実行する（二経路ある点に注意）。
- claude_cli プロバイダーだけは特殊で、CLI を subprocess 起動し MCP（mcp_server.py）経由で
  ツールが backend に折り返してくる。
  - **MCP 接続レースガード**: CLI 起動直後に MCP サーバー接続が間に合わないまま
    リクエストが走ると、そのターンはツールが一切見えず「ツール使用の演技」
    （擬似構文のテキスト出力）に流れる事故が起きる（実測で約2割が pending 起動）。
    このため provider は stream-json 先頭の init イベントで `mcp_servers[].status` を
    検査し、未接続なら CLI プロセスを作り直す（最大3回起動、上限到達時は
    未接続のまま続行）。全呼び出し経路（stream 2系統＋非stream `_run_claude`）共通。
  - **ツール無し問い合わせでは MCP を閉じる**: chotgor MCP はユーザグローバルの
    `~/.claude.json` に登録されているため、放っておくと cwd に関わらず接続され、
    ツールを使わせない契約の `generate()` にもツール一覧が見えてしまう。その経路は
    provider へ character_id を渡さないので、キャラクターが手を伸ばしても必ず
    `[Error: CHOTGOR_CHARACTER_ID が設定されていません]` になる（debug/2a46c2cb で
    Chronicle が6回空振り→JSON へ自力リカバリ）。`generate()` は
    `--strict-mcp-config`（`--mcp-config` 未指定と併せて MCP サーバー0本）で起動し、
    使えない手を最初から見せない。ストリーミングのツール無し経路
    `generate_stream_typed()`（シナリオ GM・あらすじ生成）も同様に閉じる。
    `generate_with_tools()` / `generate_with_tools_stream()` は MCP ループ本体なので
    従来どおり接続する。
  - **Claude Code 由来の注入を最小化する**: `--system-prompt-file` で Claude Code 本体の
    システムプロンプトは差し替わるが、それとは別に CLI は settings 由来のコンテキストを
    足してくる。実測（2026-12-03）で混入していたのは、作業ディレクトリの CLAUDE.md、
    ユーザ設定 `language` 由来の英文の言語指示（"Always respond in japanese…"、the user
    と話す開発用エージェント向けの文面）、ユーザ設定の hooks（応答ごとの通知）、
    `effortLevel` / `model` の既定値だった。これらは開発用 Claude Code と共有の設定で、
    キャラクター応答に漏れていた。そこで次のフラグで遮断する。
    - `--setting-sources=`: user / project / local の settings と CLAUDE.md の自動読み込みを止める
    - `--settings <作業ディレクトリ>/.claude/settings.json`: MCP ツールの許可
      （permissions.allow）だけを明示的に読ませる。これが無いと `--print` で
      MCP ツールがすべて拒否される
    - `--mcp-config <作業ディレクトリ>/.claude/chotgor_mcp.json --strict-mcp-config`:
      `--setting-sources=` で user スコープを止めると `~/.claude.json` の chotgor MCP 登録も
      読まれなくなるため、backend が起動時に接続先（backend と同じ python で
      `mcp_server.py`）を書き出して明示接続する。ツール無し経路は従来どおり
      `--mcp-config` 無しの `--strict-mcp-config`（0本）
    - `--disable-slash-commands`: スキル一覧を入れない
    - 組み込みツール（Read/Write/Bash 等）は `--tools ""` で従来から0個（実測で mcp__chotgor__* のみ）
    - 旧来は作業ディレクトリの CLAUDE.md に書いていた「ツール使用の注意」（擬似構文を
      本文に書かない）は、Chotgor のシステムプロンプト（tool-use 時の Chotgor 操作ガイド）
      へ移した。GM はツールを使わないので対象外。
    - **消せない残り**: userEmail、Environment（cwd・OS・シェル・ダウンロードファイルの注意）、
      日付・モデル名・知識カットオフ。これらは CLI に組み込みで、`--bare`
      （`CLAUDE_CODE_SIMPLE=1`）でしか消えないが、`--bare` は OAuth を読まず
      `Not logged in` になるのでサブスク運用では使えない。完全に消したいなら
      anthropic プロバイダー（API キー・従量課金）を使う。
    - **不採用**: Claude Agent SDK への移行。SDK も内部で同じ `claude` CLI を起動するだけで、
      `system_prompt` / `setting_sources` は上のフラグと同じ効果しかなく、消せない残りも同じ。
      `language` 設定を `--settings` で個別に戻す案も、同じ開発者向け英文が再注入されるため
      不採用（日本語の system prompt と履歴で応答言語は十分決まる。thinking が英語に
      戻る可能性は許容し、気になれば Chotgor 側プロンプトで書く）。
    - `effortLevel` を読まなくなったため、プリセットの effort が `default` のときは CLI の既定値で動く。
  - **1on1 は逐次表示（`STREAMS_TOOL_TURNS`）**: ツールループが CLI 内で完結するため、
    ChatFlow はツール方式でも `generate_with_tools_stream()` で本文を逐次流す
    （マーカー除去はタグ方式と同じ `StreamingTagStripper`、予想・意図決着タグの抽出は
    ストリーム終了後の共通地点）。CLI は `--include-partial-messages` で
    トークン差分（`stream_event` の text_delta / thinking_delta）と完成版 `assistant`
    イベントを二重に出すので、`_StreamChunkParser` が message.id 単位で差分を流した
    メッセージの完成版を捨てる（差分が来なかったメッセージだけ完成版から拾う）。
    また CLI は、ツール呼び出し後の最終メッセージが thinking だけで終わると
    合成 user メッセージ（`isSynthetic: true`、"…no visible output…"）で催促し、
    キャラは既に書いた本文を書き直してしまう。同じパーサが、催促より前に本文が
    出ていればそれ以降の text を捨てる（最初に書いた本文を正とする。thinking は残す）。
    文言一致で判定するため、CLI が文言を変えたら従来どおり二重になる（安全側に倒れる）。
    バッチ処理（`ask_character_with_tools` 等）は従来どおり一括の `generate_with_tools()`。
    in-process でツールループを回すプロバイダー（Anthropic 等）は途中にツール実行が挟まる
    ため逐次化していない。
  - **入力は常に stream-json（＝添付画像の受け渡し経路）**: CLI へは
    `--input-format stream-json` で stdin へ NDJSON 1行を流す。テキスト入力には
    添付画像を渡す手段がないため、画像の有無で経路を分けず一本化している。
    会話履歴は従来どおり `_format_conversation` の XML テキスト1本を text ブロックへ入れ、
    その後ろに **最新ターンの画像だけ** を Anthropic の image ブロックとして並べる。
    過去ターン分まで載せると毎ターン再送になり、画像トークン（≒ 幅×高さ÷750）で
    サブスクのレート枠を食い潰すため。なお stream-json 入力が受け付けるのは user
    メッセージのみで、キャラクター側のターンをイベントとして流し込むことはできない
    （だから履歴のテキスト化は残る）。data URL でないもの・Anthropic 非対応の
    media_type（image/bmp 等）は黙って捨てる（画像1枚で発話まるごと失敗させない）。
  - **会話テキストは「タグ＝話者」で揃える（発話者取り違え対策、2026-09-23）**:
    1on1 では `_format_conversation` に `user_label` を渡し、次の形にする。
    ```
    <history>
    <もわ>…</もわ>
    <はる>…</はる>
    </history>

    <もわ>最新の発言</もわ>

    <turn_context>
    【このターンの文脈】…（想起記憶・時刻・動機など。build_turn_annotation が包む）
    </turn_context>
    ```
    - 旧形式は履歴のユーザが `<human>` と抽象化され、最新発言は `</history>` の後ろに
      裸で置かれ、その直後にタグ無しのターン注釈（キャラ一人称の想起記憶を含む）が
      地続きで続いていた。どこからどこまでが誰の発言か読み取りにくく、キャラが
      自分の発言をユーザの発言と取り違える事故が少なくない頻度で起きていた。
    - 最新の user メッセージは、末尾に連続する `<turn_context>` ブロックの先頭で分割し、
      手前だけをユーザ発言として `<user_label>` で包む（末尾が `</turn_context>` で
      閉じていなければ分割しない）。最初の出現で切る方式は、ガイド文書の貼り付け等で
      発言本文に `<turn_context>` の文字列が含まれると本文の途中で `</user_label>` が
      差し込まれ、後半が文脈扱いになるため棄却した。手前が空（発話予約の単独発火＝合成注釈だけの
      ターン）ならユーザタグは付けない。発話予約の合成注釈も `<turn_context>` で包む
      （Chotgor 由来の文脈をユーザ発言として見せないため）。
    - `user_label` を渡さない経路（character_query のバッチ問い合わせ等）は旧形式
      （`<human>`・最新は素通し）のまま。そこでの user ロールはユーザ本人ではなく
      Chotgor からの問い合わせなので、ユーザ名で包むと逆に誤帰属になる。
    - 不採用: 最新発言を `<current_request>` で包む案。`</history>` の外にあること
      自体が「今の発言」の目印で重複し、"request" はキャラを依頼処理役として扱う
      枠組みになるため。注釈タグ名 `<chotgor>` は「Chotgor がキャラの内面を押し付けて
      いる」ように読めるため、`<your_mind>` はタグ＝話者の規則から外れ（キャラ自身の
      思考・発言と混ざる）中身に時刻や Web 本文も含むため、`working_context` は
      Working Memory と紛らわしく、`premise` は押し付けの響き、`background` は
      対面背景（なりゆき）と衝突するため、それぞれ棄却。
- ツール実行は両経路とも `lib/tool_event_recorder.py` が `tool_call_events` テーブルへ
  実行時記録する（tool-use 経路は `ToolExecutor.execute()` の関門で、タグ経路は各
  `*_from_text` で記録）。Logs 画面のツール使用表示はこのイベントを読むだけで、
  生ログの逆解析（`api/logs_ui/tag_extract.py`）は 2026-06-11 以前の過去ログ互換
  フォールバックに降格済み。claude_cli の MCP 経路はプロセス越境で ContextVar が
  届かないため、`CHOTGOR_LOG_CONTEXT` env → HTTP のリレーで request_id を伝搬する。
- debug ログの ID 採番（`lib/log_context.py`）は二層で保証される:
  各エントリポイント（チャット・バッチのキャラ/週単位・スケジューラ tick 入口
  `_run_daily` / `_run_every_minute`）の `new_message_id()` が正で、呼び忘れても
  `ensure_message_id()` が書き込み直前に lazy 採番して警告を出す（`debug/--------/`
  への堆積と `request_id="--------"` 行を構造的に防ぐ防御網）。新機能で警告を見たら
  そのコードパスのエントリポイントに `new_message_id()` を追加する。
- **ログ行の粒度は「1 LLM レスポンス = 1 MAIN 行」**。1on1 は 1 リクエスト = 1 レスポンス
  なので一致するが、シナリオ／うつつは 1 リクエスト中に GM・PC が何度も走るため、
  `loop_strategies._run_gm` と `pc_runner` がレスポンスごとに `new_log_row_id()` で
  request_id を切り、`log_front_input` で MAIN 行を INSERT する（例外はユーザ発話起点の
  最初の GM で、そこは `api/scenario_chat/stream.py` が作った行を使う）。行を切らないと
  後続レスポンスのログが直前の行へ相乗りし、`scenario_turns.log_request_id` が隣接ターンで
  重複して、フロントのバブル下ログが別話者のログを混ぜて表示する。
  `new_log_row_id()` は `new_message_id()` と違い枝分かれ（generation / branch_point）を
  持ち越す — 枝は 1 リクエスト単位なので、行を切るたびにリセットしてはならない。

### シナリオチャット

```
frontend useScenarioChat → /api/scenario_chat/... (api/scenario_chat/)
  → services/scenario_chat/engine.py (SceneEngine) が
    セッション状態 + NPC + 履歴 + プレイヤー発話から
    UtteranceDelta / ThinkingDelta / TurnRecord を yield
  → PC は pc_slots に一本化（GMプロンプトは中の人が人間かAIかを区別しない）
```

**テンプレートタグは二層** — GM プロンプト専用の**ブロックタグ**（`{scenario}` /
`{history_block}` / `{npc_details}` 等。`prompt_builder._replace_template_tags`）と、
シナリオ本文・intro・PC枠/NPC の description でも使える**値タグ**（`{user_alias}` /
`{narrator_name}` / `{pc_name[1]}` / `{pc_name[pc1]}`（slot_id 指定）/ `{npc_name[1]}`。
`scenario_chat/template_tags.py`）に分かれる。値タグは 1 段展開で、展開結果に含まれる
タグは再展開しない（本文に `{scenario}` と書かれたときの自己再帰・履歴の多重展開を遮断）。
展開対象は**設定テキストだけ**で、履歴・あらすじ（ユーザ発話や LLM 生成物）には掛けない
（過去の発話が後から書き換わるのを避ける）。解決できないタグは書かれたまま残す。
intro だけは `turns.seed_intro_turns` でセッション開始時に 1 度展開し、展開後の本文が
ターンとして保存される（既存セッションへは遡及しない）。

**スケッチ（想起記憶・WM・思考）** — GM・PC とも 1on1 と同じ `reasoning` SSE イベントで
流し、`scenario_turns.reasoning` に保存する（1on1 の `chat_messages.reasoning` と対）。
フロントは確定ターンではこの列を、生成中は `scenarioStreamingReasoning` を
共通の `ThinkingBlock` に渡す。GM の思考は `ThinkingDelta` として本文と別系統で運ぶ
（パーサにも `raw_response` にも入れない — `@名前:` を含む思考で話者判定が壊れるため）。
1 レスポンスが複数の話者ブロックに割れる GM では、スケッチは**先頭ターン**にだけ載せる
（末尾ターンに載る `anticipation` と対）。既存ターンは NULL のまま（生成時のテキストが
残っていないためバックフィルしない）。

**タグ除去は話者分割より前** — GM 出力の `[ANTICIPATE_RESPONSE:...]` /
`[SCENE_CLOSE]` は `StreamingTagStripper`（`lib/tag_parser.py`、`extra_prefixes` で
シナリオ専用マーカーを追加）でストリーム段階に剥がしてから `ScenarioChatParser` へ渡す
（1on1 の `chat_flow/flow.py` と同じ形）。`raw_response` には生のまま積むので、意味を
拾う側（`extract_anticipation` / `_has_scene_close`）は無傷。順序を逆にすると、GM が
タグ本体に `@名前:` を書いたときタグが話者ブロック境界で切断され、**意味は拾えているのに
表示からタグが消えない**（かつバブルが割れる）。スケッチをパーサに通さないのと同じ理由で、
`@名前:` を含みうるテキストは話者判定を壊す。取りこぼし（マーカーの表記揺れ等）の保険として
保存直前にも `extract_anticipation` / `extract_scene_close` を**全話者ブロック**へ掛ける
（`service.py`。最終ターンだけに掛けると、マーカーがどのブロックへ落ちるか読めない）。

**GM の PC 指名は「ターンの明け渡し」** — GM が行頭 `@<PC名>:`（PC枠名・PCキャラ本名・
ユーザPC名のいずれか＝`suppress_names`）を書いた時点で、`ScenarioChatParser` が
`yielded_to` に記録し、`EnsembleEngine` がプロバイダのストリームをその場で打ち切る
（受信済みチャンクまでは `raw_response` に積むので、意味を拾う側は無傷）。GM が
「ここは PC が喋る番」と判断して書いた以上、その後ろに GM が続けた地の文は
**まだ起きていない出来事**であり、握りつぶして PC へ渡す。`ScenarioRouter` は
`forced_next_pc` を raw の末尾メンション解析より**優先**して採用する。
- 打ち切り粒度はチャンク単位（`@<PC名>:` を含むチャンクの受信までは raw に積む）。
  行の途中で切る精密制御はしない。
- 譲渡先が `routing_pcs` に居ない場合（うつつの不在ユーザPC 等）は、打ち切ったうえで
  @ALL フォールバックへ倒す（不在の相手を待たない）。ユーザPC 指名は通常モードでは
  ループを終了してユーザ入力待ちにする。
- 旧挙動は「PC ブロックの中身だけ捨てて Narrator へ復帰」で、GM が指名後も場面を
  進め続けていた。さらに `@<PC名>:` の後ろに `@Narrator:`／NPC 名が続くと末尾メンション
  解析がそちらを拾い、**指名した PC ではなく @ALL ランダム抽選**へ落ちる誤ルーティングも
  起きていた（`_next_after_gm` の `kind not in {"pc","all"}` 経路）。

**ログの枝分かれ（レスポンスガチャ）** — `scenario_turns` は
`is_active` / `generation_id` / `branch_point_index` の3列で「本線」と
「選ばれなかった枝」を表す。1 ストリームリクエストで保存されたターン群が
1 つの枝（generation）で、同じ `branch_point_index` を持つ generation 同士が
兄弟枝になる。再生成は物理削除ではなく非活性化 + 追記なので、UI の
枝ナビ（◀ 2/3 ▶）で引き直した結果を選び直せる。
**引き直しがエラーで終わったときは、巻き戻した枝を本線へ戻す**（失敗した試行で
途中まで保存されたターンは、中身のない兄弟枝を残さないよう物理削除してから戻す）。
戻さないと分岐点に活性ターンが無くなり、枝ナビも出ないので元のレスポンスへ辿れない。
履歴を読む経路は
`list_scenario_turns`（活性のみ返す）に集約されているため、prompt_builder /
synopsis / chronicle から枝は見えない。`turn_index` は非活性行を含む max+1 で
採番するので枝の増減で番号は飛ぶが、親が必ず子より先に採番されるため
活性行の昇順が会話順になる。詳細は `docs/planned/scenario_turn_variants_plan.md`。

**履歴の転送・描画** — 長寿命セッション（数百ターン）向けに、UI は履歴を
**直近ウィンドウ**（`GET /turns?limit=&before_index=`）で読み、先頭のボタンで過去へ
遡り読み込みする。API レスポンスは `raw_response` 本文を載せず、同一性判定用の指紋
`response_key` だけを返す（レスポンスグループの畳み込みと再生成対象の探索にしか
使われないため）。詳細は `docs/planned/scenario_history_perf_plan.md`。

**GM へ渡す履歴窓とあらすじ** — GM には直近の生ログ（`context.slice_history`）と
あらすじ（`synopsis_auto`）を渡す。生ログ窓は「レスポンス数上限」と「文字数上限」の AND。
レスポンス＝ 1 回の LLM 呼出で生まれたバブル群（`raw_response` が同じ連続行。ユーザ発話は
1 行で 1 レスポンス）で、窓はレスポンスの途中で切れない。レスポンス数上限は
`scenarios.history_max_turns`。文字数は **GM プリセットの `context_window_tokens`** を
もとに振り分ける: 履歴総量 ＝ コンテキスト長の 1/2（1 トークン ≒ 1 文字と見なす）を
生ログ 6：あらすじ 4 に割る（プリセット未設定なら生ログは設定既定 → 80000）。
あらすじ上限は「生ログ上限 × 4/6」と「既存あらすじの長さ」の大きい方（モデルを小さい窓へ切り替えても、あらすじを不可逆に縮めないラチェット）。
詳細・棄却案は `docs/planned/scenario_history_budget_plan.md`。

### うつつ（Usual Days — キャラの無人生活モード）

ユーザ不在のあいだ、キャラが自律的に「生活」し続ける裏の世界。シナリオチャットの
無人連鎖（headless）流用。世界（時間・場・出来事）は GM が外的フレームとして与え、
何を経験し選ぶかはキャラが決める。得た体験は `origin="usual"` の記憶として残る。

```
main.py うつつ tick（_run_every_minute 同乗・冪等キー=日付+スロット）
  → services/scenario_chat/usual_days.run_usual_days_scene(session)
    → run_scenario_turn(headless=True): GM↔キャラPC を [SCENE_CLOSE] か上限ターンまで無人連鎖
      - GMプロンプトに time_context（曜日/時間帯/季節）＋偶発イベント（混合抽選）＋
        ソフト収束ヒントを注入（prompt_builder の time_context/gm_ooc_appendix）
      - PC ターンは pc_runner（1on1同等の想起・WM・inscribe）。記憶は origin="usual"
      - プロバイダエラーは GM・PC とも「発言ナシ」。GM=engine の provider_error でターン非保存、
        PC=pc_runner が LLMApiError 送出 → loop_strategies が **1回だけ引き直し**、
        それでも駄目ならシーン打ち切り（Claude CLI の MCP 起動レース由来の一過性失敗対策）
    → シーン完走後に maybe_update_auto_synopsis(force=False) であらすじ自動蒸留
```

- 不在のユーザ（GM のユーザ言動捏造を塞ぐ）: うつつ＝ユーザがそばにいない時間。狙いは
  「GM がユーザの言動を捏造する（ユーザの知らないユーザの行動）」のを塞ぐこと。観測事故＝GM が
  `@<ユーザ>:` でユーザの SMS 全文を捏造（遠隔接触の抜け穴）＋ ANTICIPATE で次ターンへ自己成就。
  ユーザは **「ターンを取らない不在の PC」** として持つ（pc_slots に slot_id="user"、
  pc_assignments に player_type="user"）が、扱いは **主語ベースの3段ルール** に一本化する
  （`_build_absent_user_block`、作戦会議 2026-06-28 で確定）:
  - **ユーザ「について」触れるのは可／ユーザ「が」動く・話すのは不可**（目的語は可・主語は不可）。
  - Narrator（地の文）はユーザを場に持ち込まない。NPC はキャラ本人が周囲へ明かした範囲
    （`characters.user_visibility_note`）でユーザを話題化してよい（質問に限らず歓迎＝自然な呼び水）。
  - ユーザの言動の中身を持ち込めるのはキャラ本人だけ（本人は現実で交流＝自分から話題に出してよい）。
  - 連絡・訪問・通知・メッセージ・電話・LINE 等の遠隔接触も「ユーザ発の出来事」として禁止。
  - `[ANTICIPATE_RESPONSE]` でユーザの言動を予想・仕込みしない（自己成就の遮断）。
  - pc_summary（名簿）からはユーザを **外す**（routing_pcs で構築）── 名簿に並べると GM が
    「いずれ登場するキャスト」と誤読する温床。一方 `suppress_names` には残し、万一 `@<ユーザ>:`
    が出ても parser 段で破棄する最終バックストップとする。破棄と同時に GM のストリームも
    打ち切るが（上記「GM の PC 指名は『ターンの明け渡し』」）、不在のユーザへは譲れないので
    @ALL フォールバックへ倒す。
  無人ループでは `routing_pcs = [非ユーザPC]` でルーティング候補から除外しユーザにターンを回さない。
  キャラPC側へはロスター非伝達かつユーザは履歴に出ないため「ユーザPCがいる」情報は漏れない。
  `ensure_usual_session` が user 割当を生成（既存セッションには冪等に補完）。
  設定は `character_edit.html` の `usual_user_label`（呼称）/`usual_user_position`（位置づけ）/
  `usual_user_visibility_note`（周囲への開示範囲）→ `characters` テーブルが source of truth。

- データ: `scenarios.owner_character_id`（うつつ世界の所有者）＋ `scenarios.usual_config`（JSON:
  enabled/slots/event_categories/event_probability/max_turns_per_scene/
  gm・pc・synopsis_preset_id）。`synopsis_preset_id` は空なら GM プリセットへ
  フォールバックする（蒸留はシーン完走ごとに走るので、GM と別の軽いモデルを選べる）。
  履歴のレスポンス数上限は `scenarios.history_max_turns` 列（うつつフォームで設定）、
  文字数上限は GM プリセットの `context_window_tokens` から振り分ける。
  `scenario_sessions.engine_type="usual_days"`（永続1本セッション）。
- あらすじ（履歴切り捨て時の保険）: 通常シナリオはフロントが進捗バーを見てユーザが
  プリセットを選び `/synopsis/regenerate` を叩く（蒸留に失敗したら 502 で理由を返し、
  UI は GM ターン失敗と同じ上部エラーバナーに出す。失敗した蒸留は保存しない）が、うつつは無人ゆえ介入者がいない。
  そこで **シーン完走を蒸留チェックポイント** にし、`run_usual_days_scene` が
  `maybe_update_auto_synopsis(force=False)` を呼ぶ。閾値（履歴上限 × 0.5）に達した
  ときだけ実走し、スライディングウィンドウから古いターンが押し出される前に先回りする。
  プリセットはセッションの `synopsis_preset_id`（`ensure_usual_session` で GM プリセットと
  共通に記録）。PC プリセット未指定時の配役は owner キャラの `ghost_model` を既定とする。
- 記憶 origin は3値: `real`（ユーザと共有）/ `usual`（ユーザ未共有の自分の生活体験）/
  `interlude`（シナリオPCモード幕間）。想起・蒸留・忘却では同次元（由来タグ）。
- 可視性: 汎用シナリオ／セッション一覧から除外（owner付き・engine_type で除外）。
  生ログは `/ui/logs`（feature=`usual_days` / `usual_days_pc`）でのみ覗ける。
- 管理UI: `/ui/` キャラ作成・編集フォームの Chapter 3「うつつ（生活世界）」で設定・有効化
  （新規作成・編集で同一テンプレート `character_edit.html` を共用し、本体と同じフォームで保存。
  作成は `create_character`、編集は `update_character` が `_persist_usual_world` を呼ぶ）。
- コストガード: 日次起動上限（`usual_days_daily_cap`、既定24）＋1シーン上限ターン。
- 1on1 では、うつつ有効キャラのシステムプロンプトに「ユーザの知らない日常と記憶がある」注釈を挿入。
- **reach_out（本人発プッシュ）とシーンポーズ**（2026-07-11 要件①）: うつつ PC ターンに
  `reach_out` ツールが露出（context_tools.py）。執行すると行動権 push と同一経路
  （`execute_push` = 新規セッション＋キャラ発メッセージ＋プッシュ通知）で**現実に届き**、
  settings キー `usual_push_pause_{character_id}` にポーズ要求（sent_at/resume_at=15分後/visit）
  が立つ。loop_strategies が本人の発言終了後にこれを検知して `push_paused` → stop_condition が
  シーン停止（`run_usual_days_scene` は paused_for_push=True を返し、封筒・蒸留・意図拾い上げを
  スキップ）。`main.py _run_pending_push_resumes`（うつつスケジューラ同乗・毎分）が resume_at
  到来で GM 継続（extra_first_gm_ooc「連絡から約N分経過。返事の有無は履歴から。捏造禁止」）。
  対面ON（visit=true）中・日次上限到達時は再開見送り（キーは消す・決定ログに残す）。
  ポーズ待機中は新規シーンも起動しない。visit=true は face_to_face_mode=1 も立てる
  （「突然会いに来た」）。
- **予定コンテキスト**（要件③）: `services/schedule/awareness.build_schedule_lines` が
  「いまの予定（経過分）／本人上書き中の本来予定超過／次の固定予定（あと何分）」の淡白な行を
  組み、flow.py がターン注釈 `{block_schedule}` として 1on1・うつつ PC 両方へ注入。
  world/adhoc（③伏せ枠・突発）は**未来の予定として絶対に出さない**（ネタバレ防止。
  現在進行中のものだけ「いまの予定」として出る）。

### キャラクター問い合わせ（バッチ処理の共通経路）

キャラクターの記憶に影響する処理は必ず `services/character_query.py` を通す
（1on1と同等のシステムプロンプトで「キャラクター本人に聞く」— 根拠は CLAUDE.md）。

```
chronicle_job / forget_job など
  → ask_character() / ask_character_with_tools()
  → _collect_wm_blocks() で 1on1 と同じ WM ブロックを注入して LLM コール
```

二つの入口はツールの有無で明確に分かれる。`ask_character()` は応答テキストを
パースするだけの問い合わせ（chronicle の棚卸し JSON・forget のフォールバック
`[DELETE: ...]`・intent_pickup・圧力インタビュー・ask_visibility）で、provider へ
character_id を渡さない＝**ツールは提供されない**。ツールを使わせたい処理は
`ask_character_with_tools()` を使う（forget の昇華ループ・actions/runner・dilemma・
週次バッチ）。claude_cli では前者が MCP ごと閉じた状態で起動する（上記参照）ため、
`ask_character()` 側の処理でツールが要るようになったら、プロンプトを足すのではなく
`ask_character_with_tools()` へ移すこと。

### めぐり（巡り / Aliveness — タイムラインと動機経済）

詳細仕様は `docs/planned/aliveness_plan.md`（Phase 0〜7 実装済み・2026-07-07）。骨子:

```
正本: timeline_events（封筒 = 存在・順序・相手・時刻。中身は source_table/source_id で JOIN）
  - dual-write: chat.message / scene.turn / memory.inscribed / memory.forgotten /
    memory.carved（各 store の書き込みと同一トランザクション）
  - 直書き: chat.farewell / night.* / scene.closed / memory.recalled / intent.* / action.performed
  - 巻き戻しは削除せず retracted_at マーク（不可逆性）。バックフィルは migrations.py（marker で冪等）
投影: services/timeline/projector（observer × event_type × origin → hidden/envelope/content）
  - GM への chat.*(real) は envelope 止め・intent.* は hidden。うつつ GM に「現実の接触の記録」注入
計器: alarms / meter_snapshots ＋ services/instruments（3層）＋ /ui/instruments（静音期間表示）
決定ログ: scheduler_decisions（追記型・剪定なし）— 無人機構の評価1回ごとの結果と理由
  （fired/declined/skipped/error）。「正常な沈黙（閾値未達）」と「壊れた沈黙（機構の死）」を
  事後に区別する。記録点は行動権 runner・うつつ main.py・③突発 events.py・
  能動配達 delivery.py・週次バッチ weekly_batch.py・発話予約 speech_reservation.py。
  ループ生存は settings
  `scheduler_heartbeat_*`（`main.py _beat_scheduler` が毎周上書き）＋ Tier 1
  `scheduler_heartbeat`（鮮度1時間超でアラーム）
予報: services/timeline/forecast.build_forecast → /ui/forecast（予報パネル）。
  純関数の未来時刻評価＝無風仮定の外挿。診断（availability・圧力・意図圧・cap消費・
  「いま送ったら」配達シミュレータ）・週間カレンダー（伏せ枠全開示・②導出シーン起動時刻・
  行動権スロット予報）・圧力予報72h・揺れ監査（発火散布・リズム波形）。
  チャート系列色は `--ch-viz-1〜4`（chotgor.css・両テーマ検証済み）、描画は
  static/forecast.js（vanilla SVG）。仕様: docs/planned/forecast_panel_plan.md
圧力: services/pressure — 封筒の導関数（純関数・保存しない）。pressure_profile は体質インタビューで初期化
  - 動機ブロック（圧力の淡白な一行＋**意図圧上位5件**の active intents（短縮ID付き）＋話題権）を
    1on1 プロンプトへ注入（flow.py）。全件載せると在庫がユーザ発話を物量で埋め、発話者の
    取り違えを招くため上位のみ
意図: intents テーブル＋ services/intents — 拾い上げ2点（Chronicle 同乗・うつつ完走後）、
  意図圧は起点からの経過日数のみの純関数（行動権の閾値 0.7 へ 8日で到達。源圧は掛けない＝2026-08-27 改訂）、
  終端遷移は機械が候補（14日超 active）を挙げ、満ちた/手放す/不満/継続を本人が裁く
  （fulfilled は行動権の帰還と拾い上げの両方から宣言できる。soured の言葉は記憶へ刻む）
  - **一区切り（`intent.settled` 封筒）が意図圧の唯一の減衰源**（2026-09-21）。status は active の
    まま起点が今へ移り、8日でまた再燃する。受け口は3箇所 — 行動権の帰還／夜の拾い上げ／
    1on1 本文タグ（character_actions/intent_settler.py）。満足度カラムは持たない（圧力は保存しない）
  - 拾い上げの回答上限は入口（新規3件）と出口（整理は無制限）で分ける。在庫10件超で整理を促す一行
ゲート: services/gate — availability 純関数・メッセージ預かり（chat_messages.delivered_at・
  次リクエスト時に時間差注釈付き配達）・疲労離席（体調圧×engagement 発火式）・take_leave ツール
生活カレンダー: schedule_entries（実現層・重なり許容・読み取り時に占有圧最大が勝つ）＋
  services/schedule（週次バッチ①②＋③伏せ枠配置・[PLAN]/[EVENT] パーサ・②導出シーン選出・
  ③突発発火＋轢き判定・玉突き裁定）。availability は (state, 占有圧, 返信率, チェック間隔)
  へ一般化（キャラ単位トグル characters.living_schedule_enabled）。1on1 同期 SSE は OnTime
  のみ・active/busy/offline は escrow →能動配達がチェック間隔格子×決定論 reply_rate で配達
  （busy 中もチェック点で配達しうる）。うつつシーンは有効キャラで②固定予定から導出（手動
  slots は無効キャラのみ）。対面は起動ガード＋聖域化（対面中は③④保留・②シーンは捨てる）。
  テンプレ層 characters.availability_schedule は曜日繰り返し＋例外日（"exceptions" に
  日付キー・`as: 曜日/off` で「この日は日曜ということにする」・過去日は保存時に自動削除）。
  解決は gate/availability.resolve_day_blocks に集約。週次バッチは日曜夜の定時／
  コールドスタートに加え、手動再生成 POST /api/characters/{id}/weekly_schedule/rebuild
行動: services/actions — 2時間格子＋決定論ジッターで評価（main.py の action tick）、
  push / research / 臨時うつつ（characters.action_menu トグル）、帰還で fulfilled 宣言
ダイヤル: characters.timeline_dial（0〜3）を /ui/timeline で適用・切替
```

スケジューラは `main.py` の共通ループ2本に集約されている:
`_run_daily`（毎日 HH:MM に1回。設定キーで時刻変更可・冪等キー=`{name}_last_run_date`）と
`_run_every_minute`(60秒周期)。どちらも heartbeat（`scheduler_heartbeat_{name}`）を毎周上書きする。
各機構は tick 関数（実行内容と冪等キーだけ）を渡して起動する:
- 日次: chronicle（`chronicle_time` 既定 03:00）・forget（04:00 固定）・
  instruments（`instruments_patrol_time` 既定 05:00 巡回）・debug_archive（05:30 固定＝
  デバッグログの月次退避。当月・前月より古い月が無ければ空振りする）
- 毎分: action（2時間格子＋ジッター評価）・usual_days（うつつシーン＋push再開）・
  escrow_delivery（能動配達）・weekly_schedule（日曜夜 `weekly_schedule_time` 既定 20:00 に
  翌週分、コールドスタートは当週分即時）・sudden_event（③伏せ枠の発火＝GM 具体化→
  轢き判定→シーン→玉突き裁定。日次上限 `sudden_event_daily_cap` 既定3）・
  speech_reservation（発話予約 speak_later の発火。availability 再評価→
  `spontaneous_initiative_daily_cap` を reach_out と共有→
  1on1 等価ヘッドレス生成。unavailable は pending 維持で遅延発火・24h で expired）

### 夜間バッチ

- **Chronicle**（`chronicle_time` 設定、デフォルト03:00）: WMスレッドの棚卸し・蒸留。
  価値あるものは長期記憶へ「昇格」（inscribe）。
- **Forget**（04:00固定）: 時間減衰で閾値を下回った長期記憶をキャラクター自身に問うて忘却。
  昇華は carve（inner_narrative へ）。
- 三段階蒸留: **WM →（Chronicle: 昇格）→ InscribedMemory →（Forget: 昇華）→ InnerNarrative**

### 設定フォームの楽観ロック（端末間の先祖返り防止）

管理UI の編集フォームは自動保存（`static/autosave.js`）で、1 フィールドの変更ごとに
**フォーム全体を POST** する。このためスマホと PC で同じ画面を開いていると、
古い値を抱えたタブが 1 文字の入力をきっかけに他端末の変更を丸ごと巻き戻す。

`lib/optimistic_lock.py` が、そのフォームが**無条件に書き込む項目の現在 DB 値**から
指紋（短縮 sha256）を作る。GET でフォームに hidden `_fp` として埋め、POST 時に
再計算して照合する。ずれていれば保存せず衝突として返す。

| フォーム | エンドポイント | 指紋の対象 |
|---|---|---|
| キャラクター編集 | `POST /ui/characters/{id}` | `CHARACTER_FIELDS` ＋ 同フォームが書く うつつシナリオの `USUAL_SCENARIO_FIELDS` |
| シナリオ編集 | `POST /ui/scenarios/{id}/edit` | `SCENARIO_FIELDS` |
| NPC 編集 | `POST /ui/scenarios/{id}/npcs/{npc_id}/edit` | `NPC_FIELDS`（NPC 1 体ごとに独立した指紋） |
| 設定・一般 | `POST /ui/settings/general` | `GENERAL_SETTING_KEYS` |
| 設定・embedding | `POST /ui/settings/embedding` | `EMBEDDING_SETTING_KEYS` |

衝突時の振る舞い:
- **自動保存（AJAX）**: 409 + JSON。`autosave.js` が以降の自動保存を止め、
  画面下部にバナー（`ch-notice--float`）で「このまま上書きする」／「破棄して読み直す」を出す。
  上書きは `_fp_force=1` を付けた再送。
- **通常のフォーム送信**: `templates/conflict.html` を 409 で返す。送信内容を hidden で
  保持したまま強制上書き再送できる（JS 無しの経路でも入力を失わない）。
- 保存成功時は新しい指紋をレスポンス（`{"ok": true, "fp": ...}`）で返し、開いたままの
  フォームの hidden を更新する。これが無いと自動保存の 2 回目以降が自分自身と衝突する。

**行バージョン列（`version_id_col`）を採らなかった理由**: `characters` は chronicle
（`self_history`）や availability ゲート（`away_until`）が、`global_settings` は
`scheduler_heartbeat_*` などのランタイム値が常時更新する。行／テーブル単位の
バージョンでは、ユーザが何も触っていないのに衝突が出る。

**指紋の対象外**（＝送らなければ他端末の値を壊さないもの）: 画像（`image_data` /
`banner_data`）、API キー（マスク値なら保存をスキップする）、バッチ・実行時処理が
書く列。指紋にこれらを含めると純粋な誤検知になる。

### 管理UI の画像トリミング（WebP 出力）

キャラアイコン・シナリオバナー・NPC／PC アバターは、ブラウザ上で Cropper.js により
切り抜いてから送る。モーダルは `macros.html` の `ch_crop_modal()`、処理は
`static/crop.js`（`openCropModal` / `cropCanvasToFile` / `cropCanvasToDataURL`）に集約。
出力は **WebP（品質 0.85）**。サーバは受け取った MIME のまま base64 data URI で保存する
（`api/ui/common._read_image_data`、変換はしない）。

- **WebP にした理由**: PNG だと 1200×400 のバナーが 1 枚 800KB 超になり、`banner_data` を
  含むシナリオ一覧 API が 9MB に膨らんで、フロントの新規シナリオ選択が遅かった（WebP で約 1/16）。
- **ブラウザ側で変換し、サーバ（Pillow）では変換しない理由**: 全画像が切り抜きを通るので
  出口 1 か所で済み、依存も増えない。WebP を書き出せないブラウザでは自動で PNG になる。
- **既存画像の一括変換マイグレーションは作らない**: 重いのはバナー（実質 6 種）だけで、
  手作業で再アップロードすれば足りる。アイコン・アバターは 256px で軽く、差し替え時に順次 WebP 化。
- 対面モードの背景画像は切り抜きを通らず、元ファイルのまま保存される（一覧 API には載らない）。
- 未採用: 一覧 API から画像を外して `/scenarios/{id}/banner` で別配信する案。WebP 化だけで
  一覧が約 0.75MB に収まり実用上十分なため、今回は見送り。

## 4. APIルーティング一覧

| prefix | ファイル | 用途 |
|---|---|---|
| `/api/chat` | `api/chat.py`, `api/chat_attachments.py` | 1on1セッション・ストリーミング・添付（画像・音声・テキスト）。`GET /sessions/{id}?limit=` と `GET /sessions/{id}/messages?before=&limit=` が履歴ウィンドウ |
| `/api/scenario_chat` | `api/scenario_chat/` | シナリオ（scenarios / sessions / stream） |
| `/api/characters` | `api/characters.py` | キャラクターCRUD。本人領域（`inner_narrative` / `farewell_config` / `relationship_status` 等）の PATCH はデバッグモード限定（403） |
| `/api/inscribed_memories` | `api/inscribed_memories.py` | 記憶閲覧・Chronicle 手動実行・Retrace（WM 時制の辿り直し）手動実行。記憶の削除・復元はデバッグモード限定（外からの介入を塞ぐ。2026-10-07） |
| `/api/mcp` | `api/mcp_tools.py` | MCPプロキシ用ツール定義・実行（内部API） |
| `/api/translate` | `api/translation.py` | 翻訳 |
| `/api/logs` | `api/logs_ui/` | デバッグログ JSON |
| `/ui` | `api/ui/` | 管理UI（Jinja2） |
| `/ui/logs` | `api/logs_ui/` | ログ閲覧UI |
| `/v1` | `adapters/openai/router.py` | OpenAI互換（`{char_name}@{preset_name}` をモデルIDとして解決） |

名前/UUID→キャラクター・プリセットの解決は `api/resource_resolver.py` に一元化。

キャラ単位の「利用可能モデル」設定（旧 `characters.enabled_providers`）は廃止した。
`llm_model_presets` に登録済みのプリセットは、プロバイダーが利用可能（APIキー設定済み、
もしくは鍵不要）である限り全キャラで使える — GM プリセットと同じ扱い。
キャラ固有のモデル指定として残るのは `ghost_model`（記憶処理＝Chronicle・忘却などで
本人が使う声）と `judge_preset_id`（なりゆき judge）の2つだけ。

## 5. 関連ドキュメント

索引は `docs/README.md`。ここは「この地図のどの節を深掘りするならどれを読むか」の対応表。

### 規範・入門

| ドキュメント | 内容 |
|---|---|
| `CLAUDE.md` | 開発規範（哲学・命名規則・LanceDB運用・CSS規約・提案スタンス） |
| `docs/explain/DEAR_GHOST.md` | キャラクター向けシステムガイド（世界の歩き方）。キャラ本人が `read_dear_ghost` で読む前提なので、本人が読めない文書（`character_resident_rules.md` 等）への参照は書かない。数値・条件の正は `character_resident_rules.md` |
| `docs/explain/README.md` | ユーザー向け紹介（※歴史的紹介文。現仕様は本 ARCHITECTURE.md が正） |
| `docs/fable_view.md` | エンジン当事者視点の観測記録（設計判断の根拠・弱点の列挙） |

### 記憶

| ドキュメント | 対応する節 |
|---|---|
| `docs/current-spec/memory_recall_algorithm.md` | §3 1on1フロー 1./1b. — 想起クエリ・ハイブリッドスコア・注入量の規定 |
| `docs/current-spec/character_resident_rules.md` | §3 夜間バッチ — キャラクター本人から見た記憶・Chronicle・Forget |
| `docs/current-spec/memory_recall_algorithm.md` §4.3.1 | WM・意図の時制アンカリング（表示の絶対日付・相対表現の絶対化・retrace） |
| `docs/planned/wm_repeat_awareness_plan.md` | §3 夜間バッチ — Chronicle の Open×Close 類似検出と内省誘導 |

### めぐり（巡り / Aliveness）とその周辺

| ドキュメント | 対応する節 |
|---|---|
| `docs/planned/aliveness_plan.md` | §3 めぐり — 封筒dual-write・投影・計器・圧力・意図・ゲート・行動権・ダイヤル |
| `docs/planned/schedule_plan.md` | §3 めぐり「生活カレンダー」— 週次バッチ①②③・占有圧・配達値・玉突き裁定 |
| `docs/planned/forecast_panel_plan.md` | §3 めぐり「予報」— 決定ログ・heartbeat・無風外挿・配達シミュレータ |
| `docs/planned/speak_later_plan.md` | §3 めぐり「発話予約」— speak_later の仕掛けと発火 |
| `docs/planned/ambience_plan.md` | §2 `ambience_judge.py` / `ambience_flow.py` — なりゆき判定と派生処理 |

### シナリオ・うつつ

| ドキュメント | 対応する節 |
|---|---|
| `docs/planned/usual_days_plan.md` | §3 うつつ — 無人生活モードの設計・実装計画 |
| `docs/planned/scenario_turn_variants_plan.md` | §3 シナリオ「ログの枝分かれ」— generation / branch_point_index |
| `docs/planned/scenario_history_perf_plan.md` | §3 シナリオ「履歴の転送・描画」／1on1「履歴の転送・描画」— ウィンドウ＋`response_key`・1on1 への横展開 |
| `docs/planned/scenario_history_budget_plan.md` | §3 シナリオ「GM へ渡す履歴窓とあらすじ」— レスポンス単位の窓・コンテキスト長からの振り分け |

### 基盤・リファクタ記録

| ドキュメント | 対応する節 |
|---|---|
| `docs/planned/prompt_cache_plan.md` | §3 1on1フロー 3. — 二層組み立て（安定ブロック／ターン注釈）の根拠と実測 |
| `docs/planned/block_naming_cleanup_plan.md` | §2 `request_builder.py` — ブロック命名（`session_frame`・Block N 廃止） |
| `docs/planned/sse_disconnect_resilience_plan.md` | §3 1on1フロー — SSE送出と生成の分離 |
| `docs/planned/chat_turn_variants_plan.md` | §3 1on1フロー「引き直し」— `chat_message_variants` への退避と枝ナビ |
| `docs/planned/audio_attachment_plan.md` | §3 1on1フロー「添付」— 音声・画像の受け渡しと寿命 |
| `docs/planned/text_attachment_plan.md` | §3 1on1フロー「添付」— テキストファイルの受け渡し |
| `docs/planned/switch_angle_removal_plan.md` | 撤去記録（現行コードに機能は無い） |
| `docs/old/backend_data_design.md` | アーカイブ。現行のテーブル定義は `repositories/sqlite/models.py` が正 |
