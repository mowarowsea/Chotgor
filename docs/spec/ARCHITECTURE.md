# Chotgor システム地図（ARCHITECTURE.md）

調査・実装の際に「どこに何があり、処理がどう流れるか」を素早く掴むための地図。
規範・哲学・運用ルールは `CLAUDE.md`、文書の索引と書き方のルールは [docs/README.md](../README.md) を参照
（この文書は構造の記述に徹する）。

> 状態: 稼働中（横断文書）
> 最終更新: 2026-12-10（テンプレ整形・棚卸し反映。スケジューラ一覧の集約・global_settings キー一覧の新設・仕様の空白の補完）
> 主なコード: `backend/main.py`, `backend/api/`, `backend/services/`, `backend/providers/`, `backend/character_actions/`, `frontend/src/`
> 関連: [character_resident_rules.md](character_resident_rules.md)（キャラクターから見た条件）, [memory_recall_algorithm.md](memory_recall_algorithm.md)（想起の計算式）

> **鮮度について**: この文書は実装変更で腐る。ディレクトリ構成・処理フロー・スケジューラ・
> 設定キーを変える変更を入れたら、この文書も同じコミットで更新すること。

---

## 0. 用語対訳（キャラ由来の命名 → 一言の意味）

固有名は思想上の重要語なので変えない。読解を速くするための対訳のみ置く。

| 語 | 意味（1行） |
|---|---|
| うつつ（Usual Days） | ユーザ不在時にキャラが自律的に「生活」し続ける無人シーンモード |
| めぐり（巡り / Aliveness） | タイムライン正本＋動機経済（圧力・意図・ゲート・行動権）の総称 |
| なりゆき（ambience） | 対面中の場の判定（退席判定・背景＝場所の切替・疲労離席） |
| 封筒（envelope） | `timeline_events` の1行（存在・順序・相手・時刻。中身は source_table/source_id で JOIN） |
| 生活カレンダー（Living Schedule） | `schedule_entries` による週次予定。読み取り時に占有圧最大が勝つ |
| ユーザ設定予定の生成 | 週次バッチの第1段。GM が翌週のユーザ設定予定（[PLAN]/[EVENT] 行）を生成する |
| シーン選出 | 当日の予定からうつつシーンを選出する段（うつつの毎分スケジューラが当日1回、遅延して選出・固定する） |
| 突発イベント | 突発予定。pending 配置→発火時に GM が具体化（未来予定としては出さない＝ネタバレ防止） |
| 自主リスケ | 本人起点で予定から外れる動き（行動権・本人上書き `override_schedule`） |
| 轢き判定 | 突発イベントの発火時、占有圧最大の予定が既存予定を上書きする裁定 |
| 玉突き裁定（dilemma） | 突発イベントに轢かれた予定を本人が cancel/reschedule/不満化する処理 |
| 聖域化 | 対面中は突発イベント・自主リスケを保留し、予定から選んだうつつシーンを捨てる保護 |
| 発話予約（speak_later） | キャラ発の時限発話。`speech_reservations` に時刻＋用件メモを仕掛け、時刻到来で本人が発話を生成（キャラ向け文言では「予約」と言わない） |
| リアクション（react） | 1on1 のメッセージへの絵文字バッジ（両方向）。ユーザのものは待ち時間後か次の送信でキャラに届き、返事をするかは本人が決める。詳細 [message_reactions.md](message_reactions.md) |
| 計器（instruments） | 監査層（Tier 1 インバリアント / Tier 2 スメル / Tier 3 判定巡回） |
| 決定ログ | `scheduler_decisions`。無人機構の評価1回ごとの結果と理由（追記型） |
| ダイヤル | `characters.timeline_dial`（0〜3）。めぐり機構の強度切替 |

---

## 1. プロセス構成（実行時トポロジー）

```
┌──────────────────────────┐      ┌─────────────────────────────────┐
│ React frontend (vite)    │      │ Chotgor backend (FastAPI)        │
│ 開発: localhost:3000     │─────▶│ Windowsホスト直実行 port 8000    │
│ /api /v1 /ui /static を  │      │ 起動: run.bat                    │
│  proxy                   │      │                                  │
│ 常用: npm run build →   │      │  ├ チャットUI(SPA)  /app/        │
│  frontend/dist           │      │  ├ 管理UI (Jinja2)  /ui/         │
└──────────────────────────┘      │  ├ OpenAI互換API    /v1/         │
┌──────────────────────────┐      │  ├ チャットAPI      /api/...     │
│ Claude Code CLI          │      │  └ スケジューラ（日次4・毎分6。  │
│ (claude_cliプロバイダー) │      │     一覧は §3.5 末尾）           │
│  └ mcp_server.py         │─────▶│                                  │
│    (stdio, 薄いproxy)    │ HTTP └──┬──────────┬─────────────┬─────┘
└──────────────────────────┘         │          │             │ 通知（HTTP）
                                     ▼          ▼             ▼
┌─────────────── Docker ────────────┐ ┌────────────┐ ┌─────────────┐ ┌──────────────────────┐
│ ollama (chotgor-ollama-1) :11434  │ │ SQLite     │ │ LanceDB     │ │ LocalLauncher ハブ   │
│ infinity (embedding)      :7997   │ │ data/      │ │ data/       │ │ 127.0.0.1:8765       │
└───────────────────────────────────┘ │ chotgor.db │ │ lancedb/    │ │ → ntfy（スマホ）/    │
                                      └────────────┘ └─────────────┘ │   PC トースト        │
                                                                     └──────────────────────┘
```

- **常用アクセスはビルド済みSPA（`/app/`）**。`cd frontend && npm run build` の出力
  `frontend/dist` を backend が配信する（`main.py: SpaStaticFiles`）。vite dev server (:3000) は
  開発中だけ使う（理由は下の設計メモ）。
  - 資産は内容ハッシュ付きファイル名なので immutable、`index.html` は `no-cache`
    （キャッシュさせると再ビルドしても古い JS を掴み続ける）。
  - dev server は `/static` も proxy する（ファビコン等の共有静的資産は backend の `/static` にしか無いため）。
- **backendはWindowsホスト直実行**（Docker不可。uvicornのSelectorEventLoopでは
  `asyncio.create_subprocess_exec` が使えないため、subprocess は
  `asyncio.to_thread` の中で `subprocess.Popen` を起動して回避している — `providers/claude_cli_provider.py`）。
- **mcp_server.py はbackendの薄いプロキシ**。Claude CLI がスポーンし、
  `/api/mcp/tools` 経由でツールを動的取得して中継する。自前で LanceStore を開かない。
  キャラクターIDなどの状態は環境変数（`CHOTGOR_CHARACTER_ID` 等）→HTTP で伝搬する
  （Pythonのプロセス内状態はCLI越しには届かない）。
- **infinity が落ちると記憶系が縮退する**。embedding 失敗は `EmbeddingError` として
  service 層へ伝播し、ユーザには UI スケッチ欄の `recall_error`、キャラクター本人には
  システムプロンプト内の運用告知ブロック（`request_builder._build_memory_notice_block`）で
  通知される。切り分けはまず `curl http://localhost:7997/`。
- **プッシュ通知は LocalLauncher のハブへ渡す**（`lib/notify.py`）。backend はハブ
  （既定 `http://127.0.0.1:8765`、環境変数 `LOCALLAUNCHER_URL` で上書き）の
  `POST /api/hub/notify` へ「誰がどこで発話したか」だけを渡し、ntfy のトピック・PC トースト・
  頭の「Chotgor」とアイコンはハブ側の設定（LocalLauncher の config.yaml の `chotgor-back`）が決める。
  ベストエフォート・fire-and-forget（デーモンスレッドで送り、失敗は警告ログだけ）。
  `NOTIFY_ENABLED=0` で無効化。飛ぶタイミングは §3.1「通知が飛ぶタイミング」。

### 設計メモ
- **dev server を常用しない理由**: dev server の HMR クライアントは、切れた WebSocket の再接続に
  成功すると無条件で `location.reload()` するため（`vite/dist/client/client.mjs`）、タブを離れるたびに
  WebSocket が切れるモバイルでは「タブを開くたび毎回リロード」になる。
- 棄却案: `server.hmr: false` で dev server のまま常用する。変更は1行で済むが PC 側の
  開発でも HMR を失う。ビルド配信なら初回表示も速く（dev は数百モジュールを個別配信する）、
  API が同一オリジンになり proxy も不要なので、そちらを採った。

## 2. リポジトリ地図（ディレクトリ責務）

### backend/

| パス | 責務 |
|---|---|
| `main.py` | エントリポイント。lifespan でストア・マネージャー・ChatService を初期化し `app.state` に集約。スケジューラもここで起動する（一覧は §3.5 末尾） |
| `api/` | HTTPエンドポイント層（ルーター）。§4「APIルーティング一覧」参照 |
| `api/ui/` | 管理UI（Jinja2 サーバーサイドレンダリング）。画面の一覧は下の「管理UIの画面」。共通部品は `common.py`。編集フォームは自動保存＋楽観ロック（§3.8） |
| `api/logs_ui/` | デバッグログ閲覧UI（`/ui/logs`）と JSON API（`/api/logs`）。§3.11 |
| `services/` | ビジネスロジック層。チャット・シナリオ・記憶・キャラクター問い合わせ（下の「services/ の内訳」） |
| `providers/` | LLMプロバイダー抽象層。`base.py`（`BaseLLMProvider`）＋ anthropic / claude_cli / google / ollama / openai / openrouter / sakura / sarashina / xai の9実装。`registry.py` が生成・ディスパッチ（露出順は `PROVIDER_ORDER`）。各実装の注意点は下の「プロバイダーの補足」 |
| `repositories/` | 永続化層。`sqlite/`（ORM・migration・機能別 store mixin）と `lance/`（ベクトルストア、テーブル別 ops）、`embeddings.py`（embedding プロバイダー） |
| `character_actions/` | キャラクターが使うツール（inscribe / recall / carve / WMスレッド操作 / take_leave / web_search / web_read / read_dear_ghost / look / note ＋文脈別ツール）の定義・タグ抽出・実行（下の「character_actions/ の内訳」） |
| `adapters/openai/` | OpenAI互換API（`/v1/models`, `/v1/chat/completions`）。**自前 SPA もモデル一覧 `/v1/models`（`attachment_kinds` を含む）をここから取る**。`/v1/chat/completions` は外部クライアント向けの残存経路 |
| `batch/` | 夜間バッチ本体。`chronicle_job.py`（WM棚卸し・蒸留）・`forget_job.py`（長期記憶の忘却）・`retrace_job.py`（WM の時制の辿り直し。スケジューラには載せず API から手動起動する単発バッチ）。起動時刻はスケジューラ一覧（§3.5 末尾）、中身は §3.6 |
| `lib/` | 横断ユーティリティ（下の「lib/ の内訳」） |
| `mcp_server.py` | Claude CLI 用 MCP stdio サーバー（backendへのHTTPプロキシ） |
| `templates/` + `static/` | 管理UIのJinja2テンプレートと `chotgor.css`（デザインシステム。規約は CLAUDE.md）。見た目の決まりは下の「管理UIの見た目」 |

#### 管理UIの画面（`api/ui/`）
- dashboard（`/ui/` 入口。LLM 使用量の In/Cache/Out とキャッシュ率）
- characters（作成・編集・削除。「キャラに聞く」= `ask_visibility`、§3.3）
- memories（`/ui/inscribed_memories/{id}`。削除ボタンはデバッグモード `CHOTGOR_DEBUG=1` のときだけ）
- working-memory（`/ui/working-memory/{id}` と `/{thread_id}`。WM スレッドの閲覧のみ）
- presets（`/ui/model-presets`。項目の意味は §3.12）
- scenarios（テンプレートの複製 `POST /ui/scenarios/{id}/duplicate` — テンプレ定義と NPC を写し、セッション・ターンは写さない。うつつ専用は対象外）
- settings（キーの一覧は §5）
- instruments（計器）/ forecast（予報）/ timeline（ダイヤル）。forecast と timeline は最後に選んだキャラを `ui_last_character_id` に覚える

#### プロバイダーの補足
- `jev_client.py` は TypeSafe Jev（文章を生成せず yes/no・選択・段階スコアの確率を返す判定モデル）の
  クライアントで、チャット不可のため registry には載せない（キーは `jev_api_key` → 環境変数 `JEV_API_KEY`）。
  なりゆき judge のエンジンとして選べ（`ambience_judge.JudgeEngine` が LLM と同じ口に揃える）、
  ログも LLM プロバイダーと同じ形式で残す。
- `sakura` は さくらの AI Engine（Kimi 等）で、推論トークンが枠を食い潰して本文が空になるため
  `DEFAULT_MAX_TOKENS`（= None、上限指定なし）。
- `sarashina` は SB Intuitions の Sarashina API で、仕様外パラメータを 400 で弾くため OpenAIProvider の
  フック（`_MAX_TOKENS_PARAM` / `_STREAM_INCLUDE_USAGE` / `_prepare_api_messages` / `_assistant_tool_message`）で
  送信内容を絞る（content は文字列のみ＝**画像不可**。`SUPPORTED_ATTACHMENT_KINDS` = `{"text"}`）。
- tool-use（function calling）の有無は各実装の `SUPPORTS_TOOLS`。anthropic / claude_cli / google / openai /
  sakura（モデル別）は True、openrouter・ollama 等は False（タグ経路、§3.1「ツール実行の二経路」）。

#### lib/ の内訳
`tag_parser`（非tool-useプロバイダーのタグ抽出・**現役**）、`debug_logger`、`debug_log_archiver`（生ログの月次退避）、
`time_awareness`（時刻認識、§3.1）、`jp_holidays`（内閣府 `syukujitsu.csv` の自動取得・キャッシュと祝日判定。
生活時間割の `holidays_as` と時刻表示の祝日名が引く）、`web_fetch`、`log_context`、`usage_recorder`（LLM使用量記録）、
`tool_event_recorder`（ツール実行イベント記録 → `tool_call_events`。Logs画面のツール使用表示の source of truth）、
`instrument_recorder`（計器アラームの発火口。どこからでも呼べる）、`sse_runner`（SSE送出と生成の分離。1on1／シナリオ共用）、
`optimistic_lock`（設定フォームの楽観ロック＝端末間の先祖返り防止）、`attachments`（添付の受け入れMIME判定＝
`attachment_kind` の唯一の根拠）、`initiative_budget`（キャラ自発リクエストの日次予算。reach_out と speak_later が共有）、
`notify`（プッシュ通知。LocalLauncher のハブへ渡す。§1）、`stream_json`（Claude CLI の NDJSON 入出力）、
`lenient_json`（LLM 応答の壊れた JSON 救済）、`utils`

#### 管理UIの見た目（`templates/` + `static/`）
- 色は自作サービス共通の `static/theme.css`（platform-kit の `theme/theme.css` の写し）を `chotgor.css` より先に読み、
  `chotgor.css` の `--ch-*` はその色へ向ける。Chotgor が書くのはテーマ色 `--seed: oklch(54% 0.13 158)` だけで、
  地・面・線・字は緑の色相のまま決まった明るさと鮮やかさで作られる。
- メモリの種類・キャラの状態・グラフの系列など、共通の色に無い意味の色は `chotgor.css` が持つ。
- 字（英数字は DM Sans、ラベル・見出し・メタの等幅は JetBrains Mono、日本語は OS の字）・字の大きさの 4 段（`--fs-*`）・
  角の丸みの 3 段（`--r-*`）も `theme.css` が決め、字のファイルは `static/fonts/` に並べて置く。
  写しのずれ（字のファイルも含む）は `tests/test_theme_copy.py` が見張る。
- 画面上の帯（`base.html` の `.ch-topbar`）も共通の形（`theme.css` の `--hd-*`：半透明・高さ 48px・紋章 `favicon.svg` 28px + 名前 18px）。
  主要ナビは帯の下の 2 段目に横一列で置き、≡ で開け閉めする。閉じた状態は localStorage の `chotgor.navClosed` に覚え、
  ページを移っても保つ（描く前に読んでちらつかせない）。
- 本文（`.ch-shell`）の幅は共通の `--w-main`（960px、左右の余白込み）の 1 段だけで、ログ・予報の画面も同じ幅。
  帯の 1 段目・2 段目の中身も同じ幅・同じ余白で止め、紋章の左端を本文の左端にそろえる。

### services/ の内訳

| パス | 責務 |
|---|---|
| `services/chat/` | 1on1チャット本流の部品。`service.py`（ChatFlow の再エクスポートのみ）、`request_builder.py`（安定ブロック＝システムプロンプト＋変動ブロック＝ターン注釈の二層組み立て。ブロック一覧はモジュール docstring が正）、`request_factory.py`（`build_character_request`＝ChatRequest の共通ファクトリ。時刻認識と `last_interaction` 更新もここ）、`content.py`（履歴の整形・添付の載せ方・chronicle 済み履歴の圧縮 `apply_context_window`）、`indexer.py`（履歴を LanceDB `chat_turns` へ upsert）、`models.py` |
| `services/chat_flow/` | 1キャラ1ターンの共通骨（1on1 / シナリオPC / うつつPC が共用）。`flow.py`（ChatFlow: tool-use経路／タグ経路のディスパッチ・power_recall 再帰・予想/意図決着タグの抽出）、`preparation.py`（ターン前処理 `prepare_context`: 想起・WM・URL fetch・文脈別ツール判定・動機/予定/対面/眠りの収集・プロンプト構築 → PreparedContext）、`ambience_flow.py`（なりゆき: 別れ検出・場所判定の反映・疲労離席の起動）、`scene_loop.py`（SceneLoop 抽象）、`strategies/one_on_one.py`（1on1 のターン戦略）。**プロバイダ由来エラーは発話（`text`）と分けて `provider_error` チャンクで流す**（消費側で扱いが違う: 1on1/OpenAI互換=text相当で表示・保存、シナリオ/うつつPC=`pc_runner` が LLMApiError へ変換し発言ナシ扱い） |
| `services/scenario_chat/` | シナリオ（TRPG風）チャット。`engine.py`（SceneEngine Protocol / 実体 EnsembleEngine）、`service.py`（API から呼ばれる入口）、`loop_strategies.py`（GM↔PC の連鎖・ルーティング・無人ループ）、`pc_runner.py`（PCスロット駆動）、`prompt_builder.py`、`parser.py`（`ScenarioChatParser` — `@話者:` の分割・`yielded_to`）、`template_tags.py`（値タグ 1 段展開）、`context.py`（GM へ渡す履歴窓）、`format_speech.py`、`serializers.py`、`synopsis.py` / `auto_synopsis.py`（あらすじ）、`turns.py`、`mention.py`、`response_rewrite.py`（1 レスポンス全体の手動書き換え＝`@話者: 本文` テキスト → 話者ブロック列。話者解決と拒否判定）、`scene_close.py`（[SCENE_CLOSE] 検出・除去）、`external_scenes.py`（うつつPCへ「同じ世界軸の直近シーン全部」を単一 user メッセージで渡す整形）、`usual_days.py`（うつつのセッション管理・演出素材・シーン駆動） |
| `services/memory/` | 記憶管理。`manager.py`（InscribedMemoryManager: SQLite=メタデータ source of truth、LanceDB=ベクトルの協調。キャラ削除時の LanceDB 側の掃除も持つ）、`working_memory_manager.py`（WMスレッド）、`decay.py`（時間減衰の共通数式）、`format.py`（記憶ブロックの整形）、`reindex_service.py`（embedding変更時の全再構築） |
| `services/character_query.py` | **「キャラクターに聞く」共通入口**。バッチ処理など通常チャット以外からの問い合わせを、1on1同等のシステムプロンプト（WMブロック込み）で実行する（§3.4） |
| `services/timeline/` | **めぐり（巡り / Aliveness）の投影層＋予報層**。封筒正本（timeline_events）を観測者クラス（self / world_frame / user_ui）別の可視性ポリシーでフィルタする `projector.py`。GM への「現実の接触の記録」ブロックもここ。`forecast.py` は予報パネルの集約純関数（診断・カレンダー・圧力の無風外挿・配達シミュレータ。LLM 不使用） |
| `services/instruments/` | 計器（監査層）。Tier 1 巡回インバリアント・Tier 2 スメル検知器（正規表現）・Tier 3 判定巡回（LLM サンプリング。判定プリセットは設定キー `instruments_judge_preset_id`、未設定ならスキップ）。アラームは `lib/instrument_recorder.py` 経由でどこからでも発火できる |
| `services/pressure/` | 圧力（社会圧・退屈圧・体調圧）。封筒の導関数として毎回計算する純関数（保存しない）＋体質インタビュー（`pressure_profile` 初期化） |
| `services/intents/` | 意図（「〜したい」の経済層）。意図圧の読み取り時計算（**起点からの経過日数のみ・源圧は掛けない**。起点＝created_at と最終 `intent.settled` の遅いほう）・終端遷移の候補挙げ（settled 起点で14日超 active）・拾い上げ（Chronicle 同乗＋うつつ完走後）・意図タグの解釈（`marks.py`: 書式・短縮8桁 ID の解決・新規意図の作成。拾い上げ・行動権・1on1 が共有）・計器メーター（在庫/settled発生数/最大意図圧） |
| `services/gate/` | 応答可能性ゲート。`check_availability` 純関数（従来経路: away > 対面 > うつつ進行中 > 生活時間割 ／ 生活カレンダー経路: away > 対面 > schedule_entries 占有圧最大 > OnTime。本人の離席 away は対面中でも効く。就寝中に始めた対面は本人が `wake_up` するまで offline＝眠ったまま — `face_to_face_sleep.py`・schedule.md §7.7）・メッセージ預かり（escrow）・能動配達（従来: 復帰＋ジッター ／ 生活カレンダー: チェック間隔格子＋決定論 reply_rate 判定 `resolve_delivery_due`）・発話予約の発火（`speech_reservation.py` — 能動配達の `_deliver_session` を共用）・疲労離席の発火式 |
| `services/schedule/` | **生活カレンダー（Living Schedule）**。`plan_parser.py`（[PLAN]/[EVENT] 行パーサ・24時超え表記・テンプレ裸変換・配達値個別上書き）・`weekly_batch.py`（週次バッチユーザ設定予定の GM 生成→自主設定予定本人問い合わせ→schedule_entries template 層入れ替え＋突発イベントの配置。層フォールバック=前週→テンプレ裸。冪等キー=キャラ別対象 ISO 週）・`scene_selection.py`（シーン選出のうつつシーン選出＝占有圧上位50%＋ランダムの決定論純関数）・`events.py`（突発イベントの確率配置＝pending の突発イベント・発火時 GM 具体化→轢き判定（占有圧最大が勝つ）→insert→シーン）・`dilemma.py`（玉突き裁定＝突発イベントに轢かれた予定を本人が cancel/reschedule/不満化）・`awareness.py`（予定コンテキスト `build_schedule_lines` — 本人へ渡す「いま・この後の予定」の行。§3.3） |
| `services/actions/` | 会話外行動権（`runner.py`）。閾値評価（無料。意図圧降順の上位4件・直近3日に実行した意図はクールダウンで除外）→本人問い合わせ→実行（push / 調べもの / 臨時うつつ）→帰還（満ちた／一区切り／まだ）のループ。push 実体 `execute_push` は `reach_out` とも共有 |

### character_actions/ の内訳

| モジュール | ツール / 役割 |
|---|---|
| `tool_specs.py` | **ツール定義の単一ソース（ToolSpec 台帳）**。全文脈共通の BASE_TOOL_SPECS ＋文脈別の CONTEXT_TOOL_SPECS。ここに1件足せば executor.ANTHROPIC_TOOLS / OPENAI_TOOLS・MCP tools/list・context_tools の出し分けへ自動反映される |
| `executor.py` | ToolExecutor（tool-use 実行の中枢。定義リストは tool_specs.py から生成。タグ経路も `apply_all_tags` → `_execute_tag` → `execute(source="tag")` で同じ関門を通る） |
| `inscriber.py` | `inscribe_memory` — 長期記憶への刻み込み |
| `recaller.py` | `power_recall` — 能動的記憶検索 |
| `carver.py` | `carve_narrative` — inner_narrative の自己書き換え |
| `threader.py` | `post` / `read` / `close` / `reopen` / `merge`_working_memory_thread(s) ＋ `read_working_memory_list` — WMスレッド操作（最高頻度。post は thread_id 省略で新規作成。list は一覧に載らない close 済みを取りに行く導線） |
| `web_searcher.py` | `web_search` / `web_read` — Tavily 経由の外部検索と、ページ本文の読み取り（extract） |
| `leaver.py` | `take_leave` — 本人宣言の離席（away 設定＋chat.farewell 封筒） |
| `surroundings.py` | `look` / `note` — 自分の部屋・相手の部屋・自分の体の書き留め（`data/character_files/`・全上書き。[look_note.md](look_note.md)） |
| `guide_reader.py` | `read_dear_ghost` — キャラ向けガイド `docs/explain/DEAR_GHOST.md` を章・節単位で読む（読み取り専用。section 省略で目次） |
| `messenger.py` | `reach_out`（うつつ・現実へのプッシュ送信＋visit=対面ON＋うつつポーズ要求）／ `visit_user`（1on1・対面モードON）。push 実体は `services/actions/runner.execute_push` を共有。日次予算は `spontaneous_initiative_daily_cap`（キャラ自発のリクエストのみ消費。預かり配達はユーザ起点なので消費しない）を発話予約と共有 |
| `rescheduler.py` | `override_schedule`（当日予定の一時上書き）。state=OnTime/character/adhoc/occupancy0.85 のエントリを insert するだけ（占有圧最大が勝つ読み取り解決）。`parse_until_time` は 24時超え表記対応・常に24h以内 |
| `schedule_peeker.py` | `peek_at_schedule`（予定の pull 窓・読み取りのみ）。`at` の時刻の予定＋前後2件、省略時は外の時刻。外の時刻より未来は template／本人上書きのみ（突発は出さない）。対面中の二つの時計は schedule.md §7.6 |
| `waker.py` | `wake_up`（対面中に眠っている間だけ）。眠りマーカーを外して起床マーカーを立て、寝起きの手助け文を返す。眠り判定・マーカー・ターン注釈 `{block_sleep}` の素材は `services/gate/face_to_face_sleep.py`（schedule.md §7.7） |
| `later_speaker.py` | `speak_later`（キャラ発の時限発話の仕掛け）。時刻＋用件メモを speech_reservations へ pending insert（本文は発火時に本人が生成）。未来 availability は無風仮定で仕掛け時にエラー判定・72h horizon・同一セッションの pending は superseded に倒して置き直し。発火は `services/gate/speech_reservation.py` |
| `context_tools.py` | **コンテキスト別ツール出し分けの単一判定点**（下の「文脈別ツールの出し分け」） |
| `intent_settler.py` | `[INTENT_SETTLED:]` / `[INTENT_FULFILLED:]` タグ抽出・適用（ID 解決は `services/intents/marks.py` と共有）。1on1 会話の最中に意図の決着を本人が宣言する受け口で、**anticipator と同じ全プロバイダー一律テキストタグ**（ツール化しない）。settled は終端せず意図圧の起点だけを今へ移す |
| `anticipator.py` | `[ANTICIPATE_RESPONSE:]` タグ抽出（相手の反応への期待）。1on1 では**任意**（書かなくてもよい。シナリオ GM 側の指示は従来どおり必須）。**予想の対象は相手（1on1=ユーザ／シナリオ GM=PC）の反応だけ**に限定し、それを受けた自分・NPC の返し方は書かせない（予想が次ターンの台本になる自己成就の遮断。GM 側の同趣旨の規則は `scenario_chat/prompt_builder.py` の出力規則）。予想は次ターンのターン注釈 `{block_previous_anticipation}` へ入る |
| `ambience_judge.py` | なりゆき judge（判定）: キャラクターの感情状態と対面中の場所ラベルを毎ターン外部判定する。judge プリセットは `judge_preset_id`（LLM のほか Jev エンジンも選べる）。§3.7 |
| `character_context.py` | 通常チャット以外でキャラクターとして問い合わせる際の共通コンテキストブロック構築 |
| `tool_tags.py` | ツール名⇔タグ名・ログ表示ラベル/色の集約 |

#### 文脈別ツールの出し分け（`context_tools.resolve_context_tool_names`）

基本ツール（BASE_TOOL_SPECS）は全文脈共通。次の5つだけ文脈で露出が変わる。**この条件の正本はここ**
（各ツールの行・ほかの節は名前だけ挙げる）。

| ツール | 露出する文脈 |
|---|---|
| `reach_out` | うつつ PC（origin="usual"）。`spontaneous_initiative_daily_cap` 到達日は露出しない |
| `visit_user` | 1on1（origin="real" かつ session_id あり）で対面OFF のとき |
| `peek_at_schedule` | 1on1 で生活カレンダー有効（`living_schedule_enabled=1`）。**対面中も出す** |
| `override_schedule` | 1on1 で生活カレンダー有効、かつ対面OFF |
| `speak_later` | 1on1 で発話予約有効（`speak_later_enabled=1`）、かつ対面OFF |
| `wake_up` | 1on1 で生活カレンダー有効、かつ対面中に眠っている間 |
| `react` | 1on1 で対面OFF（相手の最新の発言へのリアクション） |

消費者は3系統で、すべてこの判定を参照する: ①`chat_flow/preparation.py` → `provider.extra_tools`
（in-process tool-use）②`mcp_server.py` → `GET /api/mcp/tools?character_id&origin&session_id`（claude_cli）
③`preparation.py` → `build_system_prompt(context_tool_hints)`（操作ガイド）。実行側のガード
（うつつ以外から reach_out を叩かれた等）は各ツール実装が持つ。

### frontend/src/

| パス | 責務 |
|---|---|
| `App.tsx` | ルートコンポーネント（状態はフックへ抽出済み。キャラの吹き出し色 `bubble_color` の解決もここ） |
| `api/` | backend 呼び出し層。`index.ts`（バレル）/ `chat.ts` / `scenario.ts` / `logs.ts` / `translate.ts` / `sse.ts`（SSE共通処理） |
| `hooks/` | 状態管理フック。`useSessions` / `useChat` / `useScenarioChat` / `useMessageWindow`（1on1 履歴ウィンドウの取得層）/ `useInfiniteScrollTop`（遡り読み込みのセンチネル監視と位置補正。1on1・シナリオ共用）/ `useAnchorScroll`（生成中の最下端追従・応答完了時と開いた直後の起点寄せ。`lib/scrollAnchor.ts` を使う。1on1・シナリオ共用。応答完了は `sending` の解除で判定するので、確定直後に落とし後追いの再取得は待たない）/ `useDraft`（下書き）/ `useEditingLock`（編集ロック）/ `useExportFormat`（エクスポート書式）/ `useTheme` ほか |
| `components/` | UI。`ChatBubbles/` と `ScenarioChatView/` は責務別ディレクトリに分割済み |
| `theme.css` + `index.css` | 色・字・寸法（下の「チャットUIの見た目」） |
| `lib/` | UI に依存しない補助。`sessionSnapshot.ts`（1on1 の画面状態を sessionStorage へ退避し、リロード復帰で API 応答を待たずに即描画する。スクロール位置は退避しない）、`scrollAnchor.ts`（応答完了時・セッションを開いた時（リロード・サイドバーからの切替）に、直近の送信の起点＝最後のユーザ発話を画面上端へ寄せる。開いた直後は上側の高さが後から伸びても起点を上端に留め直す（ユーザ操作か一定時間で解除）。1on1 とシナリオで共有）、`attachments.ts`（添付の種別判定。`backend/lib/attachments.py` のフロント側対応物で、FileDialog の accept と選択直後の検査に使う。受け入れ可否の正は backend） |

#### チャットUIの見た目
- `theme.css` は管理UIと同じ自作サービス共通の配色の写しで、`index.css` が先頭で読み込み、テーマ色 `--seed` を書く。
  Tailwind の `ch-*` 色（`tailwind.config.js`）は `--ch-*` を経て共通の色（`--bg`・`--sf`・`--ink` など）を指す。
- 字・字の大きさ（`text-2xs`〜`text-base`）・角の丸み（`rounded`〜`rounded-2xl`）も `tailwind.config.js` で共通の段へ寄せ、
  字のファイルは `src/fonts/`。
- 明るい／暗いは `hooks/useTheme.ts` が `<html>` の `data-dark` と `data-theme` を付け替える（`data-theme` は共通の配色が見る）。
- チャットは会話を画面いっぱいに見せるため帯を持たず、横の一覧の頭（`Sidebar.tsx`）と、一覧を閉じた時に出る名前だけを
  共通の帯の寸法（高さ 48px・紋章 28px + 名前 18px）に合わせる。会話の列と入力欄の幅は共通の `--w-main`（960px、左右の余白込み）。

#### フロントの便利機能（仕様の要点だけ）
- **下書き**: 入力途中のテキストを localStorage の `draft:{sessionId}` に保存・復元する（`useDraft`）
- **編集ロック**: バブルのインライン編集中は下部の入力欄を無効化する（誤送信で以降のターンが巻き戻り、編集内容が消えるのを防ぐ。`useEditingLock`）
- **エクスポート**: 会話をクリップボード／ファイルへ書き出す（Reasoning の包含可否・書式テンプレートを選べる。`ExportDialog`）
- **想起記憶・思考の表示**: `ThinkingBlock` が想起記憶とスケッチを別アコーディオンで出す（想起記憶は既定で閉じる）
- **バブルの操作ボタン**: 操作ボタン（編集・引き直し等）はタップ／ホバーしたバブル1つにだけ出す（`ChatBubbles/tapReveal`）。
  破棄ボタンは2回押しで実行する（1回目で武装し、一定時間で解除。`ChatBubbles/buttons.tsx`）
- **コード表示**: Markdown のコードブロックは PrismLight でハイライトする（`ChatBubbles/markdown.tsx`）
- **新規シナリオ選択**: バナー未設定のシナリオには代替バナー（3:1）を出して一覧の高さをそろえる（`NewSessionPicker.tsx`）

### data/（gitignore対象）

| パス | 内容 |
|---|---|
| `data/chotgor.db` | SQLite。キャラクター・セッション・記憶メタデータ・設定の source of truth |
| `data/lancedb/` | LanceDB。`inscribed_memories` / `chat_turns` / `definitions` / `working_memory_threads` の4テーブル（単一テーブル＋`character_id` フィルタ方式）。`definitions` の用途は下 |
| `data/syukujitsu.csv` | 内閣府の祝日一覧のキャッシュ。`lib/jp_holidays.py` が無い／30日より古いときに自動取得する（失敗時は手元のファイルで続行） |
| `data/uploads/` | チャット添付の実体（画像・音声・テキスト）。ファイル名は添付ID（拡張子なし）、種別・MIME は `chat_attachments` 側 |
| `data/character_files/` | キャラ本人が `note` で書き留めた部屋・体の記述。`{character_id}/{my_room,user_room,my_body}.txt` |
| `data/backups/` ・ `data/chotgor.db.bak*` | 手作業のバックアップ置き場（マイグレーション前の退避など。コードは参照しない） |

- **LanceDB `definitions` テーブル**: キャラクター定義（`system_prompt_block1`）のベクトル。
  `POST /api/characters`（REST）での作成時に「別れを決断した（estranged）キャラと類似する定義」での
  再作成を 409 で拒むためにあり、作成・定義変更時に upsert、キャラ削除時に削除する。
  管理UI（`/ui/characters/new`）経由の作成はこの検査を通らず、status を `estranged` で登録する経路も
  現状無いため、実質的には働いていない。
- **キャラクター削除**: そのキャラに紐づくデータは全部消す。入口は
  `memory/manager.delete_character_with_inscribed_memories`（REST・管理UIの両方から呼ぶ）。
  SQLite を `character_store.delete_character_cascade` で1トランザクションで消してから、
  LanceDB の4テーブルと `data/uploads/` の添付実体、`data/character_files/{character_id}/` を消す。
  - 消すもの（SQLite）: `characters` 本体、`inscribed_memories`、`working_memory_threads`＋`posts`、
    1on1 の `chat_sessions`（`model_id` が `キャラ名@…`）＋`chat_messages`／`chat_message_variants`／`chat_attachments`／`chat_message_reactions`、
    めぐり系の `intents`／`timeline_events`／`schedule_entries`／`speech_reservations`／`scheduler_decisions`／
    `meter_snapshots`（`character_id` 一致）、本人が持ち主のシナリオ（`scenarios.owner_character_id` 一致＝うつつ）と
    その NPC・セッション・ターン、キー名に character_id を含む `global_settings` 行
    （`last_interaction_{id}`・`face_to_face_asleep_{id}` など）
  - 残すもの: ログ・計測系（`debug_log_entries`／`llm_usage_events`／`tool_call_events`／`alarms`）。
    他キャラと共有しうるもの（持ち主の無い通常シナリオで PC として出た回のターン、グループの発話）も残す
- **未使用の列**: `characters.allowed_tools`（Claude CLI の組み込みツール許可。`_build_tools_flag` は常に空を返し、
  組み込みツールは一切有効にしない）・`characters.cleanup_config`（保存されるだけで読む処理が無い）。

### debug/ ・ logs/（gitignore対象）

| パス | 内容 |
|---|---|
| `debug/{request_id}/` | `CHOTGOR_DEBUG=1`（`run.bat -debug on`）時のリクエスト単位の生ログ。Logs UI が `debug_log_entries.raw_dir` 経由で参照する。フォルダが無くても `api/logs_ui/entries.py` の `raw_path.exists()` ガードで素通りするため UI は壊れない（一覧・発話・応答・reasoning は DB 側に残る） |
| `debug/_archive/` | 月単位で tar.gz 化した過去ログ。`lib/debug_log_archiver.py` が日次スケジューラ（debug_archive）から畳む。復元は `tar -xzf debug/_archive/debug_YYYYMM.tar.gz` |
| `logs/chotgor.log*` | アプリケーションログ（10世代ローテーション） |

## 3. 主要処理フロー

### 3.1 1on1チャット（本流）

詳細: 二層プロンプト → [prompt_cache.md](prompt_cache.md) ／ SSE → [sse_disconnect_resilience.md](sse_disconnect_resilience.md) ／
引き直し → [chat_turn_variants.md](chat_turn_variants.md) ／ 添付 → [attachments.md](attachments.md) ／
履歴ウィンドウ → [history_windowing.md](history_windowing.md) ／ 想起 → [memory_recall_algorithm.md](memory_recall_algorithm.md)

```
frontend useChat
  → POST /api/chat/sessions/{id}/messages/stream   (api/chat.py)
      a. estranged（relationship_status="estranged"）なら LLM を呼ばず拒否文を返す
      b. 退席済み（session.exited_chars）なら LLM を呼ばない
      c. 応答可能性ゲート（services/gate.check_availability）: 同期応答は OnTime（対面含む）・
         引き直し・対面中に眠っている場合だけ。それ以外は発話を預かり（delivered_at=NULL）、
         理由つきのシステムメッセージを返して終わる（配達は能動配達スケジューラ）
      d. 預かり中の未配達発話があれば時間差注釈（format_escrow_annotation）付きで今回まとめて渡す
      e. build_1on1_chat_request: chronicle 済み履歴を末尾 N 件に圧縮（下記「履歴の長さ」）→
         build_character_request（services/chat/request_factory.py）
  → ChatFlow（services/chat_flow/flow.py。SceneLoop + strategies/one_on_one.py）
      1.  prepare_context（chat_flow/preparation.py）
          - 長期記憶を想起（RAG）→ ターン注釈 {block_memories}
            クエリは「最新userメッセージのタグ除去後・末尾 N 文字」。末尾なのは最新発話が
            末尾にあり、embedding が超過分を先頭優先で切るため（memory_recall_algorithm.md §0）
          - ワーキングメモリ取得 → システム {block_wm_all} / {block_wm_fixed} ＋ heat 想起（ターン注釈 {block_wm_recalled}）
            一覧は Open 全件 + close 済み直近ぶん（省略分は本数を告知し read_working_memory_list へ誘導）、
            heat 想起は下限つき TopK。**クエリは長期記憶と別**（直近数件の会話を連結する。
            相槌ターンで話題が沈むため。§0）。式と閾値は §2.1、分量規定は §4（memory_recall_algorithm.md）
          - メッセージ内URLの自動fetch → {block_fetched}
          - 文脈別ツール判定（§2「文脈別ツールの出し分け」）・動機（圧力・意図）・予定・対面の場所・眠りの収集
          - request_builder が二層で組み立て（ブロック一覧は request_builder.py モジュール docstring が正）:
            - build_system_prompt: 安定ブロック（前提・キャラ・ユーザ像・対面/非対面注釈・うつつ注釈・
              セッション枠・WM一覧/固定・inner_narrative・記憶縮退告知・操作ガイド）
            - build_turn_annotation + append_turn_annotation: 変動ブロック（想起記憶・時刻・場所・眠り・予定・
              fetched・WM heat想起・動機・前回期待）を `<turn_context>` で包んで最新userメッセージ
              末尾へ注釈として付加（LLMリクエスト限り。DB履歴には残らない）
      2.  providers/registry 経由でプロバイダーへディスパッチ（SSEストリーミング）
      3.  応答からツールタグ/tool-use を処理（tool-use は ToolExecutor、タグは apply_all_tags。
          予想・意図決着タグはストリーム終了後に flow.py が抽出）。なりゆき（ambience_flow）を起動
  → api/chat.py に戻って
      4.  応答確定 → 引き直しなら旧ターンを置き換え → SQLite 保存 + indexer が LanceDB chat_turns へ upsert
      5.  計器 Tier 2（応答の外形スキャン）・プッシュ通知・セッションのタイトル/model_id 更新
      6.  debug_logger がログ記録（log_front_output は flow.py 側）
```

**対面・非対面注釈 `{block_face_to_face}` は 1on1 専用の三値**（`face_to_face`: None=1on1以外で注釈なし /
True=対面「同じ空間にいる」 / False=非対面「それぞれ自分の場所にいる・直接接触はできない」）。
非対面側は visit_user が露出しているときだけ「対面に切り替えられる」旨を添える。
目的は非対面中の「同じ空間にいる」描写（身体接触・視線など）の抑止。

#### 履歴の長さ（chronicle 済みの圧縮）
LLM へ渡す 1on1 履歴は、未 chronicle（`chronicled_at` が NULL）の発話を全件、chronicle 済みの発話を末尾
`context_window_max_chronicled`（設定キー、既定 10・0〜200）件だけ残す（`services/chat/content.apply_context_window`）。
記憶へ昇華済みの古い会話がトークンを圧迫しないため。圧縮が起きたら `context_window` のお知らせ（Notice）ログを残す。

#### 時刻認識
設定キー `enable_time_awareness`（既定 ON）が ON のとき、ターン注釈 `{block_time}` に現在時刻（日付・曜日・祝日名・時刻）と
前回のやり取りからの経過を出す（`lib/time_awareness.compute_time_awareness`）。経過の起点は
`last_interaction_{character_id}` で、`build_character_request` を通る経路（1on1・預かり配達・発話予約・シナリオ/うつつ PC）と
`/v1/chat/completions` が毎回今へ更新する。バッチ問い合わせ（character_query）は時刻を出さず、更新もしない。
OFF にすると時刻と経過の両方が出なくなる。

#### 1on1 セッション管理
- `POST /sessions` で作成（タイトル「新しいチャット」）。最初の発話でタイトルを発話の先頭30字に置き換える。
  `PATCH /sessions/{id}` でタイトル変更。
- 送信ごとにセッションの `model_id`（`{char_name}@{preset_name}`）を送信時のものへ書き換え、キャラ発話には
  使ったプリセット名（`preset_name`）を記録する。プリセットは会話の途中で切り替えられる。
- `DELETE /sessions/{id}` はメッセージと添付の実体（`data/uploads/`）も消す。
- 発話の**編集**は「以降を削除して再送」（`DELETE /sessions/{id}/messages/from/{message_id}` → 再送信）。
  発話が変わる以上、それに対して引いた応答は無効なので残さない。

#### 添付（画像・音声・テキスト）— 最新ターンにだけ存在する
- アップロードは `POST /api/chat/sessions/{id}/attachments`（受け入れ MIME の判定は
  `lib/attachments.attachment_kind` が唯一の根拠）、実体は `data/uploads/{添付ID}`、
  メタデータは `chat_attachments`（種別カラムは持たず mime から導出。ファイル名は `filename`）。
  MIME が当てにならないテキスト（`.md` が空 MIME 等）はアップロード時に拡張子から
  `text/plain` へ正規化して保存する（`resolve_upload_mime`）。
- 送信時、最新ターンだけ `services/chat/content.build_message_content` が
  コンテンツパート（画像 = `image_url` の data URL / 音声 = OpenAI 準拠の `input_audio` /
  テキスト = `<file name="…">…</file>` で包んだ text パート）へ載せ、履歴側は `build_1on1_history` が
  痕跡テキスト（`[画像を見せた]` / `[音声を聴かせた]` / `[テキストファイルを渡した: 名前]`）へ落とす。
  実体を毎ターン再送しないのが目的で、印象を残すかはキャラクター自身が `inscribe_memory` で決める。
- 能力は `BaseLLMProvider.SUPPORTED_ATTACHMENT_KINDS` が宣言する。**音声を受け取れるのは Gemini（`google`）だけ**
  （Anthropic は音声入力を持たない）。**画像を受け取れないプロバイダーもある**（sarashina は `{"text"}` のみ）。
  宣言は `/v1/models` の `attachment_kinds` としてフロントへ渡り、FileDialog の accept・選択後の MIME 検査・
  送信 API の 400 の三段で「渡らないのに渡ったように見える」状態を作らせない。
- テキストは全プロバイダーが受け取れる（1 MB 超はアップロード時に 400）。入力欄への
  クリップボード貼り付け（画像等）も同じ添付経路に乗る（`MessageInput.tsx`）。

#### 履歴の転送・描画 — シナリオと同じ直近ウィンドウ方式
- SPA は `GET /sessions/{id}?limit=60` で末尾 60 件と `has_older_messages` を受け取り、上端に近づくと
  `GET /sessions/{id}/messages?before=<message_id>&limit=60` で 1 ページずつ遡る（無限スクロール）。
- カーソルと並び順は `(created_at, rowid)` の複合キー（`chat_store._message_order` が唯一の定義で、
  ウィンドウ・全件・最新ターン判定・以降削除が同じ順を使う。理由は設計メモ）。「まだ上があるか」は N+1 件取って余るかで厳密に出す。
- ウィンドウがキャラ発話だけで埋まった場合、枝ナビの起点（最新ユーザ発話）はウィンドウ外から
  `get_last_chat_message(role="user")` で引く。
- スクロール機構（`useInfiniteScrollTop`）はシナリオと共有、取得層（`useMessageWindow`）は個別。
- `limit` 省略時は全件を返す（エクスポートと LLM へ渡す履歴の取得元。LLM へ渡す前には上の「履歴の長さ」の圧縮が掛かる）。

#### SSE 送出と生成の分離（`lib/sse_runner.py`。1on1／シナリオ共用）
生成本体（LLM 呼び出し〜DB 保存）は `asyncio.Task` で走り、送出側は Queue を読むだけ。
**クライアントが切断してもタスクは cancel せず完走させる**（保存が `yield` より後ろにある構造上、素朴に書くと
切断で応答が丸ごと巻き戻る。経緯は設計メモ）。あわせて無通信時は heartbeat（`: ping` コメント行）を流し、
切断そのものを減らす。切断時に生成が未完了なら `log_warning("sse_disconnect", ...)` で MAIN 行に記録される。

#### 引き直し（再生成）— 新しい応答が確定するまで旧応答を消さない
- フロントは削除 API を呼ばず、`regenerate_from`（起点となる直前のユーザ発話ID）を付けて
  同じ stream API を叩く。サーバはその発話を作り直さずに使い回し（履歴からは置き換え対象の
  旧ターンを除外する）、応答が確定した瞬間にだけ旧ターンを `delete_chat_messages_from` で
  落として置き換える。モデルがエラーを返したときは元の応答を残す（意図。現状のずれは §7）。
- 引き直しは配達済みターンのやり直しなので、応答可能性ゲート（預かり判定）は通さない。
- **最新ターンの引き直しでは旧応答を消さず `chat_message_variants` へ退避**し、
  UI の枝ナビ（◀ 2/3 ▶）で選び直せる（`POST /sessions/{sid}/variants/activate`）。
  退避は別テーブルなので `chat_messages` を読む既存経路からは見えない。退避時は
  封筒 retract と LanceDB `chat_turns` からの削除、復元時は封筒 append と再登録を行う。
  過去ターンからの引き直しは物理削除。

#### ツール実行の二経路
- tool-use 対応プロバイダー（`SUPPORTS_TOOLS=True`。claude_cli を含む）はネイティブ function calling／MCP、
  非対応（openrouter・ollama 等）は `lib/tag_parser.py` による `[TAG:...]` 抽出でツールを実行する。
- ツール実行は両経路とも `lib/tool_event_recorder.py` が `tool_call_events` テーブルへ実行時記録する
  （関門は `ToolExecutor.execute()`。タグ経路も `apply_all_tags` → `_execute_tag` → `execute(source="tag")` で同じ関門を通る）。
  Logs 画面のツール使用表示はこのイベントを読むだけで、生ログの逆解析（`api/logs_ui/tag_extract.py`）は
  2026-06-11 以前の過去ログ互換フォールバック。claude_cli の MCP 経路はプロセス越境で ContextVar が
  届かないため、`CHOTGOR_LOG_CONTEXT` env → HTTP のリレーで request_id を伝搬する。

#### claude_cli プロバイダーの特殊事情
CLI を subprocess 起動し MCP（mcp_server.py）経由でツールが backend に折り返してくる。

- **MCP 接続レースガード**: CLI 起動直後に MCP サーバー接続が間に合わないまま
  リクエストが走ると、そのターンはツールが一切見えず「ツール使用の演技」
  （擬似構文のテキスト出力）に流れる（実測で約2割が pending 起動）。
  このため provider は stream-json 先頭の init イベントで `mcp_servers[].status` を
  検査し、未接続なら CLI プロセスを作り直す（最大3回起動、上限到達時は
  未接続のまま続行）。全呼び出し経路（ストリームの `_stream_typed` と非ストリームの `_run_claude`）共通。
- **ツール無し問い合わせでは MCP を閉じる**: ツールを使わせない契約の `generate()`（`ask_character()` 等）と、
  ストリーミングのツール無し経路 `generate_stream_typed()`（シナリオ GM・あらすじ生成）は、
  `--mcp-config` 無しの `--strict-mcp-config`（MCP サーバー0本）で起動し、使えない手を最初から見せない
  （その経路は provider へ character_id を渡さないので、手を伸ばしても必ずエラーになる。経緯は設計メモ）。
  `generate_with_tools()` / `generate_with_tools_stream()` は MCP ループ本体なので接続する。

##### Claude Code 由来の注入を最小化する
`--system-prompt-file` で Claude Code 本体のシステムプロンプトは差し替わるが、それとは別に CLI は settings 由来の
コンテキストを足してくる（作業ディレクトリの CLAUDE.md、ユーザ設定 `language` 由来の英文の言語指示、
ユーザ設定の hooks、`effortLevel` / `model` の既定値。開発用 Claude Code と共有の設定がキャラクター応答に漏れる）。
次のフラグと環境変数で遮断する（`claude_cli_provider._build_cli_args` / `_make_env`）。

- `--setting-sources=`: user / project / local の settings と CLAUDE.md の自動読み込みを止める
- `--settings <作業ディレクトリ>/.claude/settings.json`: MCP ツールの許可（permissions.allow）だけを
  明示的に読ませる（リポジトリ側の `.claude/settings.json` を毎起動時に複製する）。これが無いと `--print` で
  MCP ツールがすべて拒否される
- `--mcp-config <作業ディレクトリ>/.claude/chotgor_mcp.json --strict-mcp-config`:
  `--setting-sources=` で user スコープを止めると `~/.claude.json` の chotgor MCP 登録も
  読まれなくなるため、backend が起動時に接続先（backend と同じ python で
  `mcp_server.py`）を書き出して明示接続する。ツール無し経路は `--mcp-config` 無しの `--strict-mcp-config`（0本）
- `--disable-slash-commands`: スキル一覧を入れない
- 組み込みツール（Read/Write/Bash 等）は `--tools ""` で0個（実測で mcp__chotgor__* のみ。`_build_tools_flag` は常に空）
- 環境変数 `ENABLE_CLAUDEAI_MCP_SERVERS=false`: claude.ai アカウント側のコネクタ（Gmail / Calendar / Drive 等）の
  自動同期を止める。接続されると開発者向けの命令口調なサーバ指示がキャラクターの system prompt に毎ターン混入し、
  未認証コネクタが init の `mcp_servers` に connected 以外で並んで MCP 接続レースガードの誤リトライ要因にもなる
- 環境変数 `CLAUDE_CODE_DISABLE_AUTO_MEMORY=1`: 自動メモリ（MEMORY.md）の注入を止める
- `--thinking adaptive` / `--thinking-display summarized`: thinking ブロックが出ない問題への対応（効果は未確認）
- 「ツール使用の注意」（擬似構文を本文に書かない）は Chotgor のシステムプロンプト（tool-use 時の Chotgor 操作ガイド）に書く。
  GM はツールを使わないので対象外
- **消せない残り**: userEmail、Environment（cwd・OS・シェル・ダウンロードファイルの注意）、
  日付・モデル名・知識カットオフ。これらは CLI に組み込みで、`--bare`
  （`CLAUDE_CODE_SIMPLE=1`）でしか消えないが、`--bare` は OAuth を読まず
  `Not logged in` になるのでサブスク運用では使えない。完全に消したいなら
  anthropic プロバイダー（API キー・従量課金）を使う。
- `effortLevel` を読まないため、プリセットの effort が `default` のときは CLI の既定値で動く。

##### 1on1 は逐次表示（`STREAMS_TOOL_TURNS`）
ツールループが CLI 内で完結するため、ChatFlow はツール方式でも `generate_with_tools_stream()` で本文を逐次流す
（マーカー除去はタグ方式と同じ `StreamingTagStripper`、予想・意図決着タグの抽出はストリーム終了後の共通地点）。
- CLI は `--include-partial-messages` でトークン差分（`stream_event` の text_delta / thinking_delta）と完成版
  `assistant` イベントを二重に出すので、`_StreamChunkParser` が message.id 単位で差分を流した
  メッセージの完成版を捨てる（差分が来なかったメッセージだけ完成版から拾う）。
- CLI は、ツール呼び出し後の最終メッセージが thinking だけで終わると合成 user メッセージ（`isSynthetic: true`、
  "…no visible output…"）で催促し、キャラは既に書いた本文を書き直してしまう。同じパーサが、催促より前に本文が
  出ていればそれ以降の text を捨てる（最初に書いた本文を正とする。thinking は残す）。
  文言一致で判定するため、CLI が文言を変えたら二重になる（安全側に倒れる）。
- バッチ処理（`ask_character_with_tools` 等）は一括の `generate_with_tools()`。
  in-process でツールループを回すプロバイダー（Anthropic 等）は途中にツール実行が挟まるため逐次化していない。

##### 入力は常に stream-json（＝添付画像の受け渡し経路）
CLI へは `--input-format stream-json` で stdin へ NDJSON 1行を流す。テキスト入力には添付画像を渡す手段がないため、
画像の有無で経路を分けず一本化している。会話履歴は `_format_conversation` の XML テキスト1本を text ブロックへ入れ、
その後ろに **最新ターンの画像だけ** を Anthropic の image ブロックとして並べる。
過去ターン分まで載せると毎ターン再送になり、画像トークン（≒ 幅×高さ÷750）でサブスクのレート枠を食い潰すため。
stream-json 入力が受け付けるのは user メッセージのみで、キャラクター側のターンをイベントとして流し込むことはできない
（だから履歴のテキスト化は残る）。data URL でないもの・Anthropic 非対応の media_type（image/bmp 等）は黙って捨てる
（画像1枚で発話まるごと失敗させない）。

##### 会話テキストは「タグ＝話者」で揃える
1on1 では `_format_conversation` に `user_label` を渡し、次の形にする（発話者取り違え対策）。
```
<history>
<もわ>…</もわ>
<キャラ名>…</キャラ名>
</history>

<もわ>最新の発言</もわ>

<turn_context>
【このターンの文脈】…（想起記憶・時刻・動機など。build_turn_annotation が包む）
</turn_context>
```
- 最新の user メッセージは、末尾に連続する `<turn_context>` ブロックの先頭で分割し、
  手前だけをユーザ発言として `<user_label>` で包む（末尾が `</turn_context>` で閉じていなければ分割しない）。
  手前が空（発話予約の単独発火＝合成注釈だけのターン）ならユーザタグは付けない。発話予約の合成注釈も
  `<turn_context>` で包む（Chotgor 由来の文脈をユーザ発言として見せないため）。
- `user_label` を渡さない経路（character_query のバッチ問い合わせ等）は `<human>`・最新は素通しの形。
  そこでの user ロールはユーザ本人ではなく Chotgor からの問い合わせなので、ユーザ名で包むと逆に誤帰属になる。

#### ログの ID と粒度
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

#### 通知が飛ぶタイミング
`lib/notify.notify_character_spoke` を呼ぶのは「キャラクター本人の発話が届いた」瞬間だけ（タイトル「{名前}が発話（{経路}）」、
押すと `/app/` を開く）。

| 経路 | ラベル | 呼び出し元 |
|---|---|---|
| 1on1 の同期返信 | 1on1 | `api/chat.py` |
| 預かり配達（能動配達）・発話予約の発火 | 1on1 | `services/gate/delivery.py`（発話予約は `_deliver_session` 共用） |
| 行動権の push・`reach_out` | 1on1 | `services/actions/runner.execute_push` |
| シナリオの PC 発話 | シナリオ | `services/scenario_chat/turns.py`（GM / Narrator / NPC / ユーザ / intro は除く） |
| うつつの PC 発話 | うつつ | 同上（セッションの `engine_type` で出し分け） |

ユーザ発への返信とキャラ発の話しかけは区別しない。

#### 設計メモ（1on1）
- **非対面注釈を `face_to_face=False` 全般へ出す案は棄却** — シナリオ PC・うつつ・バッチは既定が False のため
  「それぞれ自分の場所にいる」が誤爆する。そのため既定を None にして三値化した。
- **履歴の並び順に `(created_at, rowid)` を使う理由** — `chat_messages` に `turn_index` 相当の列が無く、
  `created_at` は続けて insert した行が同時刻になりうるため。第 2 キーを id＝乱数 UUID にすると挿入順が崩れるので rowid。
- **SSE を切断から切り離した経緯** — LLM は完走・課金済みなのに `scenario_turns` / `chat_messages` に何も残らない事故が実際に起きた。
- **引き直しの旧実装は「先に消してから再送」** — モデルがエラーを返すと元の応答が DB ごと失われ（封筒も無駄に retracted され、
  宙に浮いたユーザ発話が残り）、引き直しガチャを外すとユーザ発話を編集し直すまで再試行できなかった。
- **ツール無し経路で MCP を閉じた経緯** — 以前は chotgor MCP がユーザグローバルの `~/.claude.json` に登録されていたため
  cwd に関わらず接続され、ツール無しの `generate()` にもツール一覧が見えて、手を伸ばすと必ず
  `[Error: CHOTGOR_CHARACTER_ID が設定されていません]` になった（debug/2a46c2cb で Chronicle が6回空振り→JSON へ自力リカバリ）。
  2026-12-03 以降は `--setting-sources=` で `~/.claude.json` 自体を読まないが、明示接続（`--mcp-config`）との区別のため
  ツール無し経路の `--strict-mcp-config` は維持している。
- **Claude Code 由来の注入の実測（2026-12-03）** — 混入していたのは作業ディレクトリの CLAUDE.md、`language` 由来の英文
  （"Always respond in japanese…"、the user と話す開発用エージェント向けの文面）、hooks（応答ごとの通知）、`effortLevel` / `model` の既定値。
- **Claude Agent SDK への移行は不採用** — SDK も内部で同じ `claude` CLI を起動するだけで、`system_prompt` / `setting_sources` は
  上のフラグと同じ効果しかなく、消せない残りも同じ。
- **`language` 設定を `--settings` で個別に戻す案は不採用** — 同じ開発者向け英文が再注入されるため。日本語の system prompt と
  履歴で応答言語は十分決まる。thinking が英語に戻る可能性は許容し、気になれば Chotgor 側プロンプトで書く。
- **作業ディレクトリの CLAUDE.md に書いていた「ツール使用の注意」はシステムプロンプトへ移した**（CLAUDE.md を読まなくなったため）。
- **「タグ＝話者」形式の前（〜2026-09-23）** — 履歴のユーザが `<human>` と抽象化され、最新発言は `</history>` の後ろに
  裸で置かれ、その直後にタグ無しのターン注釈（キャラ一人称の想起記憶を含む）が地続きで続いていた。どこからどこまでが
  誰の発言か読み取りにくく、キャラが自分の発言をユーザの発言と取り違える事故が少なくない頻度で起きていた。
- **`<turn_context>` の最初の出現で分割する案は棄却** — ガイド文書の貼り付け等で発言本文に `<turn_context>` の文字列が
  含まれると、本文の途中で `</user_label>` が差し込まれ、後半が文脈扱いになるため。
- **タグ名の棄却案** — 最新発言を `<current_request>` で包む案（`</history>` の外にあること自体が「今の発言」の目印で重複し、
  "request" はキャラを依頼処理役として扱う枠組みになる）。注釈タグ名 `<chotgor>`（Chotgor がキャラの内面を押し付けている
  ように読める）、`<your_mind>`（タグ＝話者の規則から外れキャラ自身の思考・発言と混ざる。中身に時刻や Web 本文も含む）、
  `working_context`（Working Memory と紛らわしい）、`premise`（押し付けの響き）、`background`（対面背景＝なりゆきと衝突）。

### 3.2 シナリオチャット

詳細: [scenario_chat.md](scenario_chat.md)（基本仕様） ／ 枝分かれ・書き換え → [scenario_turn_variants.md](scenario_turn_variants.md) ／
GM へ渡す履歴窓・あらすじ → [scenario_history_budget.md](scenario_history_budget.md) ／ 履歴ウィンドウ → [history_windowing.md](history_windowing.md)

```
frontend useScenarioChat → /api/scenario_chat/... (api/scenario_chat/)
  → services/scenario_chat/service.py → run_scenario_turn
    → SceneLoop（loop_strategies）が EnsembleEngine（engine.py。SceneEngine Protocol の実体）を回し、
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
**まだ起きていない出来事**であり、握りつぶして PC へ渡す。ルーティングは
`ScenarioLoopState.yielded_to_name`（`loop_strategies.py`）を raw の末尾メンション解析より**優先**して採用する。
- 打ち切り粒度はチャンク単位（`@<PC名>:` を含むチャンクの受信までは raw に積む）。
  行の途中で切る精密制御はしない。
- 譲渡先が `routing_pcs` に居ない場合（うつつの不在ユーザPC 等）は、打ち切ったうえで
  @ALL フォールバックへ倒す（不在の相手を待たない）。ユーザPC 指名は通常モードでは
  ループを終了してユーザ入力待ちにする。

**ログの枝分かれ（レスポンスガチャ）** — `scenario_turns` は
`is_active` / `generation_id` / `branch_point_index` の3列で「本線」と
「選ばれなかった枝」を表す。1 ストリームリクエストで保存されたターン群（ユーザ発話を含む）が
1 つの枝（generation）で、同じ `branch_point_index` を持つ generation 同士が
兄弟枝になる。再生成は物理削除ではなく非活性化 + 追記なので、UI の
枝ナビ（◀ 2/3 ▶）で引き直した結果を選び直せる。
**引き直しがエラーで終わったときは、巻き戻した枝を本線へ戻す**（失敗した試行で
途中まで保存されたターンは、中身のない兄弟枝を残さないよう物理削除してから戻す）。
戻さないと分岐点に活性ターンが無くなり、枝ナビも出ないので元のレスポンスへ辿れない。
履歴を読む経路は `list_scenario_turns`（活性のみ返す）に集約されているため、prompt_builder /
synopsis / chronicle から枝は見えない（意図。現状のずれは §7）。`turn_index` は非活性行を含む max+1 で
採番するので枝の増減で番号は飛ぶが、親が必ず子より先に採番されるため
活性行の昇順が会話順になる。1 レスポンス全体の手動書き換えは
`PUT /api/scenario_chat/sessions/{sid}/responses/{turn_id}`（`response_rewrite.py`）。

**履歴の転送・描画** — 長寿命セッション（数百ターン）向けに、UI は履歴を
**直近ウィンドウ**（`GET /turns?limit=&before_index=`）で読み、上端に近づくと過去へ
遡り読み込みする（無限スクロール）。API レスポンスは `raw_response` 本文を載せず、同一性判定用の指紋
`response_key` だけを返す（レスポンスグループの畳み込み・再生成対象の探索・破棄と書き換えの範囲判定に使う）。

**GM へ渡す履歴窓とあらすじ** — GM には直近の生ログ（`context.slice_history`）と
あらすじ（`synopsis_auto`・`synopsis_manual`）を渡す。生ログ窓は「レスポンス数上限」と「文字数上限」の AND。
レスポンス＝ 1 回の LLM 呼出で生まれたバブル群（`raw_response` が同じ連続行。ユーザ発話は
1 行で 1 レスポンス）で、窓はレスポンスの途中で切れない。直近 1 レスポンスは上限を超えても入れる。
レスポンス数上限は `scenarios.history_max_turns`（空なら設定キー `scenario_chat_default_history_max_turns`、既定 100）。
文字数は **GM プリセットの `context_window_tokens`** をもとに振り分ける: 履歴総量 ＝ コンテキスト長の 1/2
（1 トークン ≒ 1 文字と見なす）を生ログ 6：あらすじ 4 に割る（プリセット未設定なら生ログは設定キー
`scenario_chat_default_history_max_chars`、既定 80000）。
あらすじ上限は「生ログ上限 × 4/6」と「既存あらすじの長さ」の大きい方（モデルを小さい窓へ切り替えても、あらすじを不可逆に縮めないラチェット）。
通常シナリオのあらすじはユーザが進捗バーを見てプリセットを選び `/synopsis/regenerate` を叩く手動蒸留（自動蒸留はうつつだけ、§3.3）。

#### 設計メモ（シナリオ）
- **GM の PC 指名の旧挙動** — 「PC ブロックの中身だけ捨てて Narrator へ復帰」で、GM が指名後も場面を
  進め続けていた。さらに `@<PC名>:` の後ろに `@Narrator:`／NPC 名が続くと末尾メンション
  解析がそちらを拾い、**指名した PC ではなく @ALL ランダム抽選**へ落ちる誤ルーティングも
  起きていた（`_next_after_gm` の `kind not in {"pc","all"}` 経路）。

### 3.3 うつつ（Usual Days — キャラの無人生活モード）

詳細: [usual_days.md](usual_days.md)（生活カレンダー経路のシーン選出は [schedule.md](schedule.md) §8）

ユーザ不在のあいだ、キャラが自律的に「生活」し続ける裏の世界。シナリオチャットの
無人連鎖（headless）流用。世界（時間・場・出来事）は GM が外的フレームとして与え、
何を経験し選ぶかはキャラが決める。得た体験は `origin="usual"` の記憶として残る。

```
main.py うつつ tick（毎分スケジューラ usual_days。冪等キーは下記）
  → services/scenario_chat/usual_days.run_usual_days_scene(session)
    → run_scenario_turn(headless=True): GM↔キャラPC を [SCENE_CLOSE] か上限まで無人連鎖
      - GMプロンプトに time_context（日付・7区分の時間帯・HH:MM・祝日名・季節）＋口火の種（形容詞×名詞を1組）＋
        ソフト収束ヒントを注入（prompt_builder の time_context/gm_ooc_appendix）
      - PC ターンは pc_runner（1on1同等の想起・WM・inscribe）。記憶は origin="usual"
      - プロバイダエラーは GM・PC とも「発言ナシ」。GM=engine の provider_error でターン非保存、
        PC=pc_runner が LLMApiError 送出 → loop_strategies が **1回だけ引き直し**、
        それでも駄目ならシーン打ち切り（Claude CLI の MCP 起動レース由来の一過性失敗対策）
      - 主人公（キャラPC）がまだ発言していないのに GM が書いた [SCENE_CLOSE] は無効化し @ALL へ回す
    → シーン完走後に maybe_update_auto_synopsis(force=False) であらすじ自動蒸留
```

- **起動の単位**: 生活カレンダー有効キャラは自主設定予定から当日選出したシーン（冪等キー
  `usual_days_entry_run_{entry_id}`、当日の選出固定は `usual_scene_selection_{character_id}_{date}`）、
  無効キャラは手動 `slots`（冪等キー `usual_days_last_run_{character_id}_{slot}`）。
  対面中のスロットはスキップし、冪等キーを立てて捨てる。
- **不在のユーザ（GM のユーザ言動捏造を塞ぐ）**: ユーザは **「ターンを取らない不在の PC」** として持つ
  （pc_slots に slot_id="user"、pc_assignments に player_type="user"）。GM 向けの扱いは
  **主語ベースの3段ルール**（`_build_absent_user_block`）に一本化している:
  - **ユーザ「について」触れるのは可／ユーザ「が」動く・話すのは不可**（目的語は可・主語は不可）。
  - Narrator（地の文）はユーザを場に持ち込まない。NPC はキャラ本人が周囲へ明かした範囲
    （`characters.user_visibility_note`）でユーザを話題化してよい（質問に限らず歓迎＝自然な呼び水）。
  - ユーザの言動の中身を持ち込めるのはキャラ本人だけ（本人は現実で交流＝自分から話題に出してよい）。
  - 連絡・訪問・通知・メッセージ・電話・LINE 等の遠隔接触も「ユーザ発の出来事」として禁止。
  - `[ANTICIPATE_RESPONSE]` でユーザの言動を予想・仕込みしない（自己成就の遮断）。
  - pc_summary（名簿）からはユーザを **外す**（routing_pcs で構築）── 名簿に並べると GM が
    「いずれ登場するキャスト」と誤読する温床。一方 `suppress_names` には残し、万一 `@<ユーザ>:`
    が出ても parser 段で破棄する最終バックストップとする。破棄と同時に GM のストリームも
    打ち切るが（§3.2「GM の PC 指名は『ターンの明け渡し』」）、不在のユーザへは譲れないので
    @ALL フォールバックへ倒す。
  無人ループでは `routing_pcs = [非ユーザPC]` でルーティング候補から除外しユーザにターンを回さない。
  キャラPC側へはロスターを伝えない。`ensure_usual_session` が user 割当を生成（既存セッションには冪等に補完）。
  呼称・位置づけ・周囲への開示範囲は `character_edit.html` の Chapter 1「user」セクションの
  `user_label` / `user_position` / `user_visibility_note`（`characters` テーブルが source of truth。
  うつつ GM プロンプトへは pc_slots[user] として自動同期される）。周囲への開示範囲は「キャラに聞く」
  ボタン（`POST /ui/characters/{id}/ask_visibility`）で本人に下書きしてもらえる（ghost_model で問い合わせ、
  返答はテキストエリアへ流し込むだけで自動保存しない）。
- **うつつ PC へ渡す履歴**: 同じ世界軸の直近シーン全部（うつつの日常・ユーザとの 1on1 テキスト・対面・TRPG）を
  `external_scenes.py` が単一 user メッセージに整形して渡す。ユーザとの 1on1 発話も含む（預かり中の未配達発話は除く）。
  シーン境界は XML 風タグで包むだけで、「ハレ／ケ」のようなフレーミングは加えない。
- **データ**: `scenarios.owner_character_id`（うつつの所有者）＋ `scenarios.usual_config`（JSON:
  enabled / slots / scenes_per_day / event_categories / event_probability / max_responses_per_scene（1シーンの LLM 呼出回数上限、既定 8。
  旧キー名 max_turns_per_scene も読む）/ gm・pc・synopsis_preset_id）。`synopsis_preset_id` は空なら GM プリセットへ
  フォールバックする（蒸留はシーン完走ごとに走るので、GM と別の軽いモデルを選べる）。
  履歴のレスポンス数上限は `scenarios.history_max_turns` 列（うつつフォームで設定）、
  文字数上限は GM プリセットの `context_window_tokens` から振り分ける（§3.2）。
  `scenario_sessions.engine_type="usual_days"`（永続1本セッション）。
- **あらすじ（履歴切り捨て時の保険）**: 通常シナリオはユーザが `/synopsis/regenerate` を叩く（蒸留に失敗したら 502 で理由を返し、
  UI は GM ターン失敗と同じ上部エラーバナーに出す。失敗した蒸留は保存しない）が、うつつは無人ゆえ介入者がいない。
  そこで **シーン完走を蒸留チェックポイント** にし、`run_usual_days_scene` が
  `maybe_update_auto_synopsis(force=False)` を呼ぶ。閾値（履歴上限 × 0.5）に達した
  ときだけ実走し、スライディングウィンドウから古いターンが押し出される前に先回りする。
  プリセットはセッションの `synopsis_preset_id`（`ensure_usual_session` が記録）。PC プリセット未指定時の配役は
  owner キャラの `ghost_model` を既定とする。
- **記憶 origin は3値**: `real`（ユーザと共有）/ `usual`（ユーザ未共有の自分の生活体験）/
  `interlude`（シナリオPCモード幕間）。想起・蒸留・忘却では同次元（由来タグ）。
- **可視性**: 汎用シナリオ／セッション一覧から除外（owner付き・engine_type で除外）。
  生ログは `/ui/logs`（feature=`usual_days` / `usual_days_pc`）で覗ける（`CHOTGOR_DEBUG=1` のときはフロントの一覧にも出る）。
- **管理UI**: `/ui/` キャラ作成・編集フォームの Chapter 5「うつつ（生活世界）」で設定・有効化
  （新規作成・編集で同一テンプレート `character_edit.html` を共用し、本体と同じフォームで保存。
  作成は `create_character`、編集は `update_character` が `_persist_usual_world` を呼ぶ）。
- **コストガード**: 日次起動上限（設定キー `usual_days_daily_cap`、既定 24。全キャラ合算で、突発イベント・臨時うつつ・push 再開と共有。
  スキップ時は消費しない）＋1シーンの LLM 呼出上限（`max_responses_per_scene`）。
- 1on1 では、うつつ有効キャラのシステムプロンプトに「ユーザの知らない日常と記憶がある」注釈（`{block_usual_days}`）を挿入。
- **reach_out（本人発プッシュ）とシーンポーズ**: うつつ PC ターンに `reach_out` ツールが露出する（§2「文脈別ツールの出し分け」）。
  執行すると行動権 push と同一経路（`execute_push` = 新規セッション＋キャラ発メッセージ＋プッシュ通知）で**現実に届き**、
  設定キー `usual_push_pause_{character_id}` にポーズ要求（sent_at/resume_at=15分後/visit）が立つ。
  loop_strategies が本人の発言終了後にこれを検知して `push_paused` → stop_condition が
  シーン停止（`run_usual_days_scene` は paused_for_push=True を返し、封筒・蒸留・意図拾い上げを
  スキップ）。`main.py _run_pending_push_resumes`（うつつスケジューラ同乗・毎分）が resume_at
  到来で GM 継続（extra_first_gm_ooc「連絡から約N分経過。返事の有無は履歴から。捏造禁止」）。
  対面ON（visit=true）中・日次上限到達時は再開見送り（キーは消す・決定ログに残す）。
  ポーズ待機中は新規シーンも起動しない。visit=true は face_to_face_mode=1 も立てる
  （「突然会いに来た」）。
- **予定コンテキスト**: `services/schedule/awareness.build_schedule_lines` が
  「いまの予定（経過分）／本人上書き中の本来予定超過／次の固定予定（あと何分）」の淡白な行を
  組み、`chat_flow/preparation.py` がターン注釈 `{block_schedule}` として 1on1・うつつ PC 両方へ注入する
  （GM には渡さない。1on1 の対面中は出さない＝ schedule.md §7.6）。
  world/adhoc（未発火・発火済みの突発イベント）は**未来の予定として絶対に出さない**（ネタバレ防止。
  現在進行中のものだけ「いまの予定」として出る）。

#### 設計メモ（うつつ）
- **主語ベースの3段ルールの由来（2026-06-28 作戦会議で確定）** — 観測事故＝GM が `@<ユーザ>:` でユーザの SMS 全文を捏造
  （遠隔接触の抜け穴）＋ ANTICIPATE で次ターンへ自己成就。狙いは「GM がユーザの言動を捏造する（ユーザの知らないユーザの行動）」
  のを塞ぐこと。

### 3.4 キャラクター問い合わせ（バッチ処理の共通経路）

キャラクターの記憶に影響する処理は必ず `services/character_query.py` を通す
（1on1と同等のシステムプロンプトで「キャラクター本人に聞く」— 根拠は CLAUDE.md）。

```
chronicle_job / forget_job / retrace_job など
  → ask_character() / ask_character_with_tools()
  → _collect_wm_blocks() で 1on1 と同じ WM ブロックを注入して LLM コール
```

二つの入口はツールの有無で明確に分かれる。`ask_character()` は応答テキストを
パースするだけの問い合わせ（chronicle の棚卸し JSON・forget のフォールバック
`[DELETE: ...]`・retrace・intent_pickup・圧力インタビュー・ask_visibility）で、provider へ
character_id を渡さない＝**ツールは提供されない**。ツールを使わせたい処理は
`ask_character_with_tools()`（`return_response=True` で応答テキストも取れる）を使う（forget の昇華ループ・
actions/runner・dilemma・週次バッチ）。claude_cli では前者が MCP ごと閉じた状態で起動する（§3.1）ため、
`ask_character()` 側の処理でツールが要るようになったら、プロンプトを足すのではなく
`ask_character_with_tools()` へ移すこと。
ANTICIPATE_RESPONSE ガイドは付与しない（予想は次ターンを受け取る相手がいるチャット前提の機能のため）。
時刻認識（§3.1）も出さない。1on1 との差分（WM heat 想起のクエリ・記憶縮退告知・長期記憶想起の有無）は §7 に挙げる。

### 3.5 めぐり（巡り / Aliveness — タイムラインと動機経済）

詳細: [aliveness.md](aliveness.md)（タイムライン・計器・圧力・意図・ゲート・行動権） ／ 生活カレンダー → [schedule.md](schedule.md) ／
予報パネル → [forecast_panel.md](forecast_panel.md) ／ 発話予約 → [speak_later.md](speak_later.md) ／
リアクション → [message_reactions.md](message_reactions.md) ／
本人から見える条件 → [character_resident_rules.md](character_resident_rules.md)

```
正本: timeline_events（封筒 = 存在・順序・相手・時刻。中身は source_table/source_id で JOIN）
  - dual-write（各 store の書き込みと同一トランザクション）: chat.message / scene.turn / memory.inscribed /
    memory.forgotten / memory.carved / memory.recalled（tool_call_events と）/ intent.*（intents と）
  - 直書き: chat.farewell / night.* / scene.closed / action.performed
  - 巻き戻しは削除せず retracted_at マーク（不可逆性）。バックフィルは migrations.py（marker で冪等）
投影: services/timeline/projector（observer × event_type × origin → hidden/envelope/content）
  - GM への chat.*(real) は envelope 止め・intent.* は hidden。うつつ GM に「現実の接触の記録」注入
計器: alarms / meter_snapshots ＋ services/instruments（3層）＋ /ui/instruments（静音期間表示）
決定ログ: scheduler_decisions（追記型・剪定なし）— 無人機構の評価1回ごとの結果と理由
  （fired/declined/skipped/error）。「正常な沈黙（閾値未達）」と「壊れた沈黙（機構の死）」を
  事後に区別する。記録点は行動権 runner・うつつ main.py・突発イベント events.py・
  能動配達 delivery.py・週次バッチ weekly_batch.py（手動再生成 API も）・発話予約 speech_reservation.py。
  ループ生存は設定キー `scheduler_heartbeat_*`（スケジューラが毎周上書き）＋ Tier 1
  `scheduler_heartbeat`（鮮度1時間超でアラーム）
予報: services/timeline/forecast.build_forecast → /ui/forecast（予報パネル）。
  純関数の未来時刻評価＝無風仮定の外挿。診断（availability・圧力・意図圧・cap消費・
  「いま送ったら」配達シミュレータ）・週間カレンダー（未発火の突発イベントも全開示・予定から選んだシーン起動時刻・
  行動権スロット予報）・圧力予報72h・揺れ監査（発火散布・リズム波形）。
  チャート系列色は `--ch-viz-1〜4`（chotgor.css・両テーマ検証済み）、描画は static/forecast.js（vanilla SVG）
圧力: services/pressure — 封筒の導関数（純関数・保存しない）。pressure_profile は体質インタビューで初期化
  - 動機ブロック（圧力の淡白な一行＋**意図圧上位5件**の active intents（短縮ID付き）＋話題権）を
    1on1 のターン注釈 {block_motive} へ注入（chat_flow/preparation.py が収集、request_builder が整形）。
    全件載せると在庫がユーザ発話を物量で埋め、発話者の取り違えを招くため上位のみ
意図: intents テーブル＋ services/intents — 拾い上げ2点（Chronicle 同乗・うつつ完走後）、
  意図圧は起点からの経過日数のみの純関数（行動権の閾値 0.7 へ 8日で到達。源圧は掛けない）、
  終端遷移は機械が候補（14日超 active）を挙げ、満ちた/手放す/不満/継続を本人が裁く
  （fulfilled は行動権の帰還と拾い上げの両方から宣言できる。soured の言葉は記憶へ刻む）
  - **一区切り（`intent.settled` 封筒）が意図圧の唯一の減衰源**。status は active の
    まま起点が今へ移り、8日でまた再燃する。受け口は3箇所 — 行動権の帰還／夜の拾い上げ／
    1on1 本文タグ（character_actions/intent_settler.py）。満足度カラムは持たない（圧力は保存しない）
  - 拾い上げの回答上限は入口（新規3件）と出口（整理は無制限）で分ける。在庫10件超で整理を促す一行
ゲート: services/gate — availability 純関数・メッセージ預かり（chat_messages.delivered_at・
  次リクエスト時に時間差注釈付き配達）・疲労離席（体調圧×engagement 発火式）・take_leave ツール
生活カレンダー: schedule_entries（実現層・重なり許容・読み取り時に占有圧最大が勝つ）＋
  services/schedule（週次バッチ＋突発イベントの配置・[PLAN]/[EVENT] パーサ・シーン選出・
  突発イベントの発火＋轢き判定・玉突き裁定）。availability は (state, 占有圧, 返信率, チェック間隔)
  へ一般化（キャラ単位トグル characters.living_schedule_enabled）。1on1 同期 SSE は OnTime
  のみ・active/busy/offline は escrow →能動配達がチェック間隔格子×決定論 reply_rate で配達
  （busy 中もチェック点で配達しうる）。うつつシーンは有効キャラで自主設定予定から導出（手動
  slots は無効キャラのみ）。対面は起動ガード＋聖域化（対面中は突発イベント・自主リスケを保留・予定から選んだシーンは捨てる）。
  テンプレ層 characters.availability_schedule は曜日繰り返し＋例外日（"exceptions" に
  日付キー・`as: 曜日/off` で「この日は日曜ということにする」・過去日は保存時に自動削除）。
  解決は gate/availability.resolve_day_blocks に集約。週次バッチは日曜夜の定時／
  コールドスタートに加え、手動再生成 POST /api/characters/{id}/weekly_schedule/rebuild
行動: services/actions — 2時間格子＋決定論ジッターで評価（action tick）、
  push / research / 臨時うつつ / ponder（characters.action_menu トグル）。帰還で満ちた(fulfilled)／一区切り(settled)／まだ(継続) を本人が選ぶ
ダイヤル: characters.timeline_dial（0〜3）を /ui/timeline で適用・切替
```

#### スケジューラ一覧
**スケジューラの一覧はここが正本**（ほかの節・文書は名前だけ挙げてここを指す）。
`main.py` の共通ループ2本に集約されている: `_run_daily`（毎日 HH:MM に1回。設定キーで時刻変更可・
冪等キー=`{name}_last_run_date`。実行を試みた時点で当日日付を立て、失敗しても当日は再実行しない）と
`_run_every_minute`（60秒周期。冪等キーは各 tick の責務）。どちらも heartbeat（設定キー `scheduler_heartbeat_{name}`）を
毎周上書きする（`_beat_scheduler`）。各機構は tick 関数（実行内容と冪等キーだけ）を渡して起動する。

| 種別 | name | 時刻・周期 | 中身 |
|---|---|---|---|
| 日次 | `chronicle` | `chronicle_time`（既定 03:00） | Chronicle（WM 棚卸し・蒸留。§3.6）＋意図の拾い上げ |
| 日次 | `forget` | 04:00 固定 | Forget（長期記憶の忘却。§3.6） |
| 日次 | `instruments` | `instruments_patrol_time`（既定 05:00） | 計器巡回（Tier 1 インバリアント・Tier 3 判定巡回） |
| 日次 | `debug_archive` | 05:30 固定 | デバッグログの月次退避（当月・前月より古い月が無ければ空振り） |
| 毎分 | `usual_days` | 毎分 | うつつシーン起動（§3.3）＋ reach_out 後の push 再開 `_run_pending_push_resumes` |
| 毎分 | `action` | 2時間格子＋決定論ジッター | 行動権の評価（冪等キー `action_eval_{character_id}`） |
| 毎分 | `escrow_delivery` | 毎分 | 能動配達（預かり発話の配達） |
| 毎分 | `weekly_schedule` | 日曜夜 `weekly_schedule_time`（既定 20:00） | 翌週分の週次バッチ。コールドスタートは当週分を即時 |
| 毎分 | `sudden_event` | 毎分 | 未発火の突発イベントの発火＝GM 具体化→轢き判定→シーン→玉突き裁定（日次上限 `sudden_event_daily_cap`、既定 3） |
| 毎分 | `reaction_delivery` | 毎分（最後のリアクションから 120 秒後以降） | ユーザが付けたリアクションの単独配達（送信に併合されなかった分。availability は能動配達と同じ判定・cap なし・返信は生成開始時刻で保存） |
| 毎分 | `speech_reservation` | 毎分 | 発話予約 speak_later の発火（availability 再評価→`spontaneous_initiative_daily_cap` を reach_out と共有→1on1 等価ヘッドレス生成。unavailable は pending 維持で遅延発火・24h で expired） |

スケジューラに載らない単発バッチ（retrace・手動 Chronicle/Forget）は §3.6「手動バッチ API」。

#### 設計メモ（めぐり）
- 意図圧から源圧を外したのは 2026-08-27、`intent.settled`（一区切り）の導入は 2026-09-21（経緯は aliveness.md）。

### 3.6 夜間バッチ（記憶の三段階蒸留）

詳細: [memory_recall_algorithm.md](memory_recall_algorithm.md)（減衰・想起の計算式） ／ [character_resident_rules.md](character_resident_rules.md)（本人から見た Chronicle・Forget） ／
[wm_repeat_awareness.md](wm_repeat_awareness.md)（棚卸し時の繰り返し話題への気づき）

起動時刻はスケジューラ一覧（§3.5 末尾）。

- **Chronicle**（`batch/chronicle_job.py`）: WMスレッドの棚卸し・蒸留。価値あるものは長期記憶へ「昇格」（inscribe）。
  棚卸し時に Open×Close の類似検出で「もう決着済みの話題を Open のまま抱えていないか」の気づき材料を提示する
  （判定のみで close はしない）。
- **Forget**（`batch/forget_job.py`）: 時間減衰で閾値を下回った長期記憶をキャラクター自身に問うて忘却。昇華は carve（inner_narrative へ）。
- **Retrace**（`batch/retrace_job.py`）: WM の時制の辿り直し（相対表現の絶対化）。スケジューラに載らない単発バッチ。
- 三段階蒸留: **WM →（Chronicle: 昇格）→ InscribedMemory →（Forget: 昇華）→ InnerNarrative**

#### 手動バッチ API（`api/inscribed_memories.py`）
| エンドポイント | 中身 |
|---|---|
| `POST /api/inscribed_memories/batch/chronicle` | 全キャラの Chronicle を一括実行 |
| `POST /api/inscribed_memories/batch/forget` | 全キャラの Forget を一括実行 |
| `POST /api/inscribed_memories/{character_id}/chronicle?target_date=` | 1キャラの Chronicle。`target_date`（YYYY-MM-DD）省略時は未処理（`chronicled_at IS NULL`）の発話すべて |
| `POST /api/inscribed_memories/{character_id}/forget` | 1キャラの Forget |
| `POST /api/inscribed_memories/{character_id}/retrace` | 1キャラの Retrace |

### 3.7 なりゆき（ambience — 対面中の場の判定）

詳細: [ambience.md](ambience.md)（判定軸・背景ラベル・疲労離席） ／ 本人から見える条件 → [character_resident_rules.md](character_resident_rules.md)

- `chat_flow/ambience_flow.py` が 1on1 の各ターン後に起動する。judge（`character_actions/ambience_judge.py`。
  プリセットは `characters.judge_preset_id`、LLM のほか Jev も選べる）がキャラクターの感情状態から別れ（退席）を判定し、
  対面中は場所ラベルも判定して背景画像（`face_to_face_bg_images` のラベル）と、本人へ返す場所（ターン注釈 `{block_place}`）を切り替える。
  切替は次のターンから効く（1ターン遅れ）。
- 疲労離席は体調圧×engagement の発火式（`services/gate/fatigue.py`）で、退去挨拶は固定文または `farewell_message.fatigue`。
- 本人宣言の離席は `take_leave` ツール（away 設定＋`chat.farewell` 封筒）。

### 3.8 設定フォームの楽観ロック（端末間の先祖返り防止）

管理UI の編集フォームは自動保存（`static/autosave.js`）で、1 フィールドの変更ごとに
**フォーム全体を POST** する。このためスマホと PC で同じ画面を開いていると、
古い値を抱えたタブが 1 文字の入力をきっかけに他端末の変更を丸ごと巻き戻す。

`lib/optimistic_lock.py` が、そのフォームが**無条件に書き込む項目の現在 DB 値**から
指紋（短縮 sha256）を作る。GET でフォームに hidden `_fp` として埋め、POST 時に
再計算して照合する。ずれていれば保存せず衝突として返す。

| フォーム | エンドポイント | 保存方式 | 指紋の対象 |
|---|---|---|---|
| キャラクター編集 | `POST /ui/characters/{id}` | 自動保存 | `CHARACTER_FIELDS` ＋ 同フォームが書く うつつシナリオの `USUAL_SCENARIO_FIELDS` |
| シナリオ編集 | `POST /ui/scenarios/{id}/edit` | 自動保存 | `SCENARIO_FIELDS` |
| NPC 編集 | `POST /ui/scenarios/{id}/npcs/{npc_id}/edit` | 自動保存 | `NPC_FIELDS`（NPC 1 体ごとに独立した指紋） |
| 設定・一般 | `POST /ui/settings/general` | 自動保存 | `GENERAL_SETTING_KEYS` |
| 設定・embedding | `POST /ui/settings/embedding` | **明示送信**（全記憶の再インデックスを伴うため自動保存しない） | `EMBEDDING_SETTING_KEYS` |

衝突時の振る舞い:
- **自動保存（AJAX）**: 409 + JSON。`autosave.js` が以降の自動保存を止め、
  画面下部にバナー（`ch-notice--float`）で「このまま上書きする」／「破棄して読み直す」を出す。
  上書きは `_fp_force=1` を付けた再送。
- **通常のフォーム送信**: `templates/conflict.html` を 409 で返す。送信内容を hidden で
  保持したまま強制上書き再送できる（JS 無しの経路でもテキストの入力は失わない。ただしファイル入力＝画像は
  hidden で持ち回れないため落ちる）。
- 自動保存の成功時は新しい指紋をレスポンス（`{"ok": true, "fp": ...}`）で返し、開いたままの
  フォームの hidden を更新する。これが無いと自動保存の 2 回目以降が自分自身と衝突する。
  embedding フォームは指紋を返さず、保存・再インデックス後にリダイレクトする。

**指紋の対象外**（＝送らなければ他端末の値を壊さないもの）: アップロードされる画像ファイル（`image_data` /
`banner_data`。送られなければ既存値を保つ）、API キー（マスク値なら保存をスキップする）、バッチ・実行時処理だけが
書く列。指紋にこれらを含めると純粋な誤検知になる。逆に、実行時にも書き換わるがフォームが無条件に書く項目
（`face_to_face_mode`）や、フォームが一式で書く対面背景のラベル付き一覧（`face_to_face_bg_images`）は指紋の対象に含む。

#### 設計メモ（楽観ロック）
- **行バージョン列（`version_id_col`）を採らなかった理由**: `characters` は chronicle（`self_history`）や
  availability ゲート（`away_until`）が、`global_settings` は `scheduler_heartbeat_*` などのランタイム値が常時更新する。
  行／テーブル単位のバージョンでは、ユーザが何も触っていないのに衝突が出る。

### 3.9 管理UI の画像トリミング（WebP 出力）

キャラアイコン・シナリオバナー・NPC／PC アバターは、ブラウザ上で Cropper.js により
切り抜いてから送る。モーダルは `macros.html` の `ch_crop_modal()`、処理は
`static/crop.js`（`openCropModal` / `cropCanvasToFile` / `cropCanvasToDataURL`）に集約。
出力は **WebP（品質 0.85）**。サーバは受け取った MIME のまま base64 data URI で保存する
（`api/ui/common._read_image_data`、変換はしない）。PC アバターだけは `cropCanvasToDataURL` の data URL を
`pc_slots` JSON に直接入れる（`_read_image_data` を通らない）。

- 対面モードの背景画像は切り抜きを通らず、元ファイルのまま保存される（一覧 API には載らない）。

#### 設計メモ（画像トリミング）
- **WebP にした理由**: PNG だと 1200×400 のバナーが 1 枚 800KB 超になり、`banner_data` を
  含むシナリオ一覧 API が 9MB に膨らんで、フロントの新規シナリオ選択が遅かった（WebP で約 1/16）。
- **ブラウザ側で変換し、サーバ（Pillow）では変換しない理由**: 全画像が切り抜きを通るので
  出口 1 か所で済み、依存も増えない。WebP を書き出せないブラウザでは自動で PNG になる。
- **既存画像の一括変換マイグレーションは作らない**: 重いのはバナー（実質 6 種）だけで、
  手作業で再アップロードすれば足りる。アイコン・アバターは 256px で軽く、差し替え時に順次 WebP 化。
- 未採用: 一覧 API から画像を外して `/scenarios/{id}/banner` で別配信する案。WebP 化だけで
  一覧が約 0.75MB に収まり実用上十分なため見送り。

### 3.10 翻訳

思考ブロック（`ThinkingBlock`）の翻訳ボタンが `POST /api/translate`（`api/translation.py`）を叩き、
指定プリセット（省略時は設定キー `translation_preset_id`）で日本語へ翻訳する。翻訳結果は保存せず、
レスポンスとして返して画面に出すだけ（リロードで消える）。キャラクターの記憶・履歴には一切影響しない。

### 3.11 ログ UI

- `/ui/logs`（`api/logs_ui/routes.py`）: デバッグログの一覧と詳細（`/{message_id}/detail`）、生ファイルの表示
  （`/{message_id}/raw/{filename}`・`/{message_id}/view/{filename}`）。一覧は DB（`debug_log_entries`）から作り、
  生ファイルは `debug/{request_id}/` にあるときだけ読む（§2「debug/」）。
- Chotgor 起点の 1on1 応答（能動配達・発話予約。`log_context.SYSTEM_MAIN_SOURCE_TYPES`）もメイン行として Chat タブに出し、発信元は system。
- `GET /api/logs/entry/{log_message_id}`: フロントのバブル下ログ（1 レスポンスのログ）を JSON で返す。
- ツール使用の表示は `tool_call_events` を読む（§3.1「ツール実行の二経路」）。

### 3.12 モデルプリセットの項目

`llm_model_presets`（`/ui/model-presets`）の項目と意味。

| 項目 | 意味 |
|---|---|
| `name` | 表示名。`model_id` = `{char_name}@{preset_name}` の後半になる |
| `provider` / `model_id` | プロバイダーとそのモデル ID |
| `thinking_level` | `default` / `low` / `medium` / `high`。プロバイダーごとに写し方が違う: anthropic は新しいモデルで effort・古いモデルで budget_tokens、claude_cli は `--effort`（`default` は CLI 既定）、google は thinking budget、openai は reasoning_effort。`default` は「指定しない」 |
| `timeout_seconds` | API リクエストのタイムアウト（既定 300）。現状 Ollama だけが読む |
| `context_window_tokens` | このプリセットで使ってよいコンテキスト長。シナリオ GM の履歴窓・あらすじの振り分けに使う（§3.2）。NULL=未設定 |

Ollama の思考を切る `ollama_no_think` はプリセットではなくグローバル設定（§5）。

## 4. APIルーティング一覧

| prefix | ファイル | 用途 |
|---|---|---|
| `/api/chat` | `api/chat.py`, `api/chat_attachments.py` | 1on1セッション・ストリーミング・添付（画像・音声・テキスト）・引き直し候補の切替。`GET /sessions/{id}?limit=` と `GET /sessions/{id}/messages?before=&limit=` が履歴ウィンドウ。`GET /settings/user-name` はユーザ呼称 |
| `/api/scenario_chat` | `api/scenario_chat/` | シナリオ（scenarios / sessions / stream / presets）。詳細は scenario_chat.md |
| `/api/characters` | `api/characters.py` | キャラクターCRUD・アイコン画像 GET・対面背景画像 GET・`PUT /{id}/face_to_face_mode`・`POST /{id}/pressure_interview`（体質インタビュー）・`GET /{id}/pressures`・`POST /{id}/weekly_schedule/rebuild`。本人領域（`inner_narrative` / `farewell_config` / `relationship_status` 等）の PATCH はデバッグモード限定（403） |
| `/api/inscribed_memories` | `api/inscribed_memories.py` | 記憶閲覧・手動バッチ（§3.6）。記憶の削除・復元はデバッグモード限定（外からの介入を塞ぐ） |
| `/api/mcp` | `api/mcp_tools.py` | MCPプロキシ用ツール定義・実行（内部API） |
| `/api/translate` | `api/translation.py` | 翻訳（§3.10） |
| `/api/logs` | `api/logs_ui/` | デバッグログ JSON（§3.11） |
| `/ui` | `api/ui/` | 管理UI（Jinja2。画面は §2「管理UIの画面」）。ほかに `/ui/providers/{id}/models`・`/ui/providers/{id}/embedding-models`（プリセット・embedding 選択用のモデル一覧）、`POST /ui/settings/reindex` |
| `/ui/logs` | `api/logs_ui/` | ログ閲覧UI（§3.11） |
| `/v1` | `adapters/openai/router.py` | OpenAI互換（`{char_name}@{preset_name}` をモデルIDとして解決）。`/v1/models` は SPA も使う |
| `/app` | `main.py`（`SpaStaticFiles`） | ビルド済み SPA |
| `/static` | `main.py`（`ImmutableStaticFiles`） | 管理UI・共有の静的資産 |
| `/health` ・ `/favicon.ico` | `main.py` | 死活確認・ファビコン |

名前/UUID→キャラクター・プリセットの解決は `api/resource_resolver.py` に一元化する（現状の例外は §7）。

**モデルの使い分け**: `llm_model_presets` に登録済みのプリセットは、プロバイダーが利用可能（APIキー設定済み、
もしくは鍵不要）である限り全キャラで使える — GM プリセットと同じ扱い。キャラ固有のモデル指定は
`ghost_model`（そのキャラらしいモデル。システムがキャラへ問い合わせるとき＝Chronicle・忘却・週次バッチなどに使う）と `judge_preset_id`（なりゆき judge）の2つだけ。

## 5. global_settings のキー一覧

`global_settings`（key/value。値は JSON として読めれば復元、だめなら文字列のまま）に入るキー。
読み書きは `SettingsStoreMixin.get_setting` / `set_setting` / `get_all_settings`。キー名に `api_key` / `secret` /
`token` / `password` を含むものはログでマスクする。

### 5.1 UI（`/ui/settings`）から設定できるもの

| キー | 意味 | 既定 |
|---|---|---|
| `user_name` | ユーザの呼称（1on1 の会話テキスト・通知・履歴インデックスで使う） | `ユーザ` |
| `anthropic_api_key` / `openai_api_key` / `xai_api_key` / `google_api_key` / `openrouter_api_key` / `sakura_api_key` / `sarashina_api_key` | 各プロバイダーの API キー（`google_api_key` は Gemini Embedding にも使う） | 空 |
| `tavily_api_key` | web_search / web_read（Tavily）のキー。未設定なら起動時に環境変数 `TAVILY_API_KEY` から写す | 空 |
| `jev_api_key` | Jev（なりゆき judge のエンジン）のキー。未設定なら環境変数 `JEV_API_KEY` | 空 |
| `chronicle_time` | Chronicle の実行時刻（HH:MM） | `03:00` |
| `enable_time_awareness` | 時刻認識（§3.1）の ON/OFF | ON |
| `context_window_max_chronicled` | 1on1 で LLM へ渡す chronicle 済み発話の件数（0〜200、§3.1「履歴の長さ」） | `10` |
| `spontaneous_initiative_daily_cap` | キャラ自発リクエスト（reach_out・行動権 push・発話予約）の日次上限（0〜200。0 で自発接触オフ） | `12`（`DEFAULT_DAILY_CAP`） |
| `translation_preset_id` | 翻訳（§3.10）に使うプリセット | 空 |
| `instruments_judge_preset_id` | 計器の判定モデル（Tier 3 判定巡回のプリセット）。空なら Tier 3 はスキップ | 空 |
| `ollama_base_url` | Ollama の接続先 | `http://localhost:11434` |
| `ollama_no_think` | Ollama で思考を切る | `false` |
| `embedding_provider` / `embedding_model` / `infinity_base_url` | embedding の設定（embedding フォーム。保存すると全記憶を再インデックスする） | `infinity` / 空 / `http://localhost:7997` |

### 5.2 UI が無く、DB に直接書いて変えるもの

| キー | 意味 | 既定 |
|---|---|---|
| `usual_days_daily_cap` | うつつシーンの日次起動上限（全キャラ合算。突発イベント・臨時うつつ・push 再開と共有） | `24` |
| `sudden_event_daily_cap` | 突発イベントの日次発火上限（全キャラ合算） | `3`（`_DEFAULT_SUDDEN_EVENT_CAP`） |
| `action_inquiry_daily_cap` / `action_exec_daily_cap` | 行動権の本人問い合わせ／実行の日次上限 | `6` / `3` |
| `weekly_schedule_time` | 週次バッチ（日曜夜）の実行時刻 | `20:00` |
| `instruments_patrol_time` | 計器巡回の実行時刻 | `05:00` |
| `scenario_chat_default_history_max_turns` / `scenario_chat_default_history_max_chars` | シナリオ GM の履歴窓の既定（§3.2。`history_max_turns` 未設定時・プリセットの `context_window_tokens` 未設定時） | `100` / `80000` |
| `claude_model` | 起動時に環境変数 `CLAUDE_MODEL`（既定 `claude-sonnet-4-6`）から写される。現状読む処理は無い | — |

### 5.3 実行時に書かれる値（人が触らない）

| キー | 書き手 | 意味 |
|---|---|---|
| `scheduler_heartbeat_{name}` | スケジューラ（§3.5） | ループ生存の痕跡（毎周上書き） |
| `{name}_last_run_date` | 日次スケジューラ | 日次の冪等キー（chronicle / forget / instruments / debug_archive） |
| `instruments_started_at` | 起動時（初回のみ） | 計器の稼働開始時刻（静音期間の起点） |
| `last_interaction_{character_id}` | `build_character_request`・`/v1` | 時刻認識の「前回のやり取り」 |
| `escrow_ready_{session_id}` | 能動配達・発話予約 | 預かり配達の準備時刻 |
| `usual_push_pause_{character_id}` | `reach_out` | うつつのポーズ要求（JSON: sent_at / resume_at / visit） |
| `usual_scene_running_{character_id}` | うつつ | シーン進行中の印（availability が見る） |
| `usual_days_scene_count_{date}` | うつつ・突発イベント・臨時うつつ | `usual_days_daily_cap` の消費数 |
| `usual_days_last_run_{character_id}_{slot}` / `usual_days_entry_run_{entry_id}` / `usual_scene_selection_{character_id}_{date}` | うつつ | 手動スロット・予定から選んだシーンの冪等キー、当日のシーン選出の固定 |
| `weekly_schedule_done_{character_id}` | 週次バッチ・手動再生成 | 生成済みの ISO 週（冪等キー） |
| `sudden_event_fire_count_{date}` | 突発イベント | `sudden_event_daily_cap` の消費数 |
| `spontaneous_initiative_count_{date}` | `lib/initiative_budget.py` | 自発リクエスト予算の消費数 |
| `action_eval_{character_id}` / `action_inquiry_count_{date}` / `action_exec_count_{date}` | 行動権 | スロット評価済みの印・日次カウンタ |
| `speech_reservation_cap_decision_{reservation_id}_{date}` | 発話予約 | cap 到達の決定ログを1日1回だけ残す印 |
| `face_to_face_asleep_{character_id}` / `face_to_face_woken_{character_id}` | 眠ったままの対面 | 眠り・起床マーカー（schedule.md §7.7） |
| `ui_last_character_id` | 予報・ダイヤル画面 | 最後に選んだキャラ |
| `timeline_backfill_done` | `migrations.py` | 封筒バックフィルの実行済み marker |

## 6. 関連ドキュメント

文書の索引と、置き場・書き方のルールは [docs/README.md](../README.md) にだけ置く（索引の二重管理をしない）。
機能ごとの詳細は、§3 の各節の冒頭「詳細:」からその機能の仕様書（`docs/spec/<機能>.md`）へリンクしている。

## 7. 制約・将来枠

- **backend の Docker 化はしない**（§1。subprocess の事情）。
- **SSE の自動復帰・SQLite の WAL 設定**などの残課題は [sse_disconnect_resilience.md](sse_disconnect_resilience.md) を参照。

### 既知の不整合（2026-12-10 棚卸し・未対応）

詳細は `docs/history/spec_audit_2026-12-10.md` を参照。

- **GM の履歴窓のレスポンス単位**: GM 履歴窓は `raw_response` が NULL の行（PC 発話・intro）を1行ずつ数えるが、フロントと
  `_find_response_group` は連続する NULL 行をまとめるため「同じ単位」になっていない。
- **うつつのポーズ待機中**: 判定が `main.py` のうつつ起動にしか無く、突発イベント・臨時うつつが待機中に起動しうる（推定）。
- **不在ユーザの3段ルール**: GM 向けブロックは `characters.user_label` だけを見て `user_name` に戻らないため、`user_label` が空だと出ない。
- **対面中の行動権**: 聖域化は「突発イベント・自主リスケ保留」だが、行動権（`_action_tick`）は対面を見ない。（キャラ編集画面の対面チェックが
  起動ガードを通らないのは意図どおり。[schedule の経緯](../adr/2026-12-13_schedule_legacy.md)）
- **heartbeat 監視**: Tier 1 `scheduler_heartbeat` と予報の監視リストに `speech_reservation`・`debug_archive` が無い。
- **シナリオ履歴窓の既定値**: `scenario_chat_default_history_*` は設定 UI に無いが、コードコメント・シナリオ編集画面は「設定で変えられる」と書く。
- **バッチ問い合わせと 1on1 の差分**: WM heat 想起のクエリ（1on1=直近数件の連結 / バッチ=呼び出し元のクエリそのまま）、記憶縮退告知が
  バッチでは出ない、`ask_character_with_tools` は長期記憶を想起しない。意図した差分か未確認。
- **OpenAI 互換経路**: `/v1/chat/completions` は共通ファクトリ（`build_character_request`）を使わず、`user_label`・うつつ注釈・対面が渡らない。
- **名前解決の一元化**: `api/chat.py`・`gate/delivery.py`・`chat/indexer.py`・`chat_store.py` が resolver を通さず直接解決し、
  `api/chat.py` の一部は `split("@")[0]`（resolver は `rsplit("@", 1)`）で `@` を含むキャラ名でずれる。
- **添付の能力宣言**: anthropic・ollama は画像を宣言（基底の既定 `{"image","text"}`）するが実際は渡らない（ollama は黙って捨てる）。
- **Docker 残骸**: backend は Docker 不可だが、ルートに `Dockerfile` が残っている。
- **LanceDB `definitions`**: 類似 estranged 検査が REST 作成経路にしか無く、estranged で登録する経路も無い（§2「data/」）。

## 8. 変更履歴
- 2026-06-11 ツール実行を `tool_call_events` へ実行時記録するように。生ログの逆解析（`tag_extract.py`）は過去ログ互換へ降格
- 2026-06-17 ユーザの呼称・位置づけをキャラ設定の一級フィールドへ（旧 `usual_user_label` / `usual_user_position` / `usual_user_visibility_note` → `user_label` / `user_position` / `user_visibility_note`。`7a2f983`）
- 2026-06-18 うつつのシーン上限を「ターン」から LLM 呼出回数（`max_responses_per_scene`）へ（`dac531d`）
- 2026-06-28 うつつ GM の不在ユーザの扱いを主語ベースの3段ルールに一本化
- 2026-07-11 うつつに reach_out（本人発プッシュ）とシーンポーズ、予定コンテキストを追加（要件: プッシュ送信・予定の通知）
- 2026-07-12 スケジューラ8本を共通ループ2本（`_run_daily` / `_run_every_minute`）へ集約（`38ad635`）
- 2026-07-31 シナリオ履歴の遡りをボタンから無限スクロールへ（`b0a11cd`）
- 2026-08-01 うつつの偶発イベント（混合抽選・ダイスプール）を「口火の種（形容詞×名詞）」へ置き換え（`820b59a`）
- 2026-08-10 キャラ設定画面を章立て（めぐり・なりゆき章を新設）。うつつは Chapter 3 → Chapter 5 へ（`cdd68a0`）
- 2026-08-27 意図圧から源圧を外す（起点からの経過日数のみ）
- 2026-09-03 キャラ単位の「利用可能モデル」設定（`characters.enabled_providers`）を撤去し、登録済みプリセットを全キャラで使えるように（`730e213`）
- 2026-09-07 引き直しを「新しい応答が確定するまで旧応答を消さない」方式へ（旧: 先に消してから再送。`41def4b`）
- 2026-09-21 `intent.settled`（一区切り）を意図圧の唯一の減衰源として導入
- 2026-09-23 1on1 の会話テキストを「タグ＝話者」形式へ（発話者取り違え対策）
- 2026-09-28 1on1 の最新ターンの引き直し候補を `chat_message_variants` へ退避し ◀ ▶ で選び直せるように（`93132bb`）
- 2026-10-07 1on1 の予想タグ（ANTICIPATE_RESPONSE）を「必ず1つ」から任意へ。記憶の削除・復元 API をデバッグモード限定に
- 2026-10-26 対面中の二つの時計（`peek_at_schedule` 追加、対面中は `override_schedule` / `speak_later` を出さない。`53ebbbb`）
- 2026-11-02 claude_cli で claude.ai コネクタの自動同期を止める（`ENABLE_CLAUDEAI_MCP_SERVERS=false`。`6d44ae9`）
- 2026-11-03 1on1 に履歴ウィンドウと無限スクロールを横展開
- 2026-12-03 claude_cli を `--setting-sources=` 等で起動し、Claude Code の settings 由来の注入をキャラクター応答から外す（`5610685`）
- 2026-12-09 プッシュ通知を LocalLauncher のハブ経由に（`2f67f0d`）
- 2026-12-10 テンプレ整形・棚卸し反映（スケジューラ一覧・ツール出し分けの集約、global_settings キー一覧・仕様の空白の補完、表セル内の経緯を設計メモ・変更履歴へ移動）
- 2026-12-11 部屋と体の書き留め（`look` / `note`・`data/character_files/`）
- 2026-12-11 1on1 のメッセージへのリアクション（両方向・`chat_message_reactions`・`react` ツール・`reaction_delivery` tick）
- 2026-12-11 キャラ削除で紐づくデータを全部消すように（引き直し候補・添付実体・めぐり系・うつつシナリオ・キャラ別設定キー。ログ・計測系は残す）
- 2026-12-11 棚卸しの不具合を修正: うつつ PC 履歴窓の幕引きをレスポンス単位で数える、TRPG／うつつの棚卸し経路から非活性の枝を除く、`wake_up` を claude_cli の許可リストへ（`tests/test_tool_permissions.py` で突き合わせを固定）
- 2026-12-11 1on1 の引き直し中にプロバイダーがエラーを返したら、旧応答を残して失敗を返すように
