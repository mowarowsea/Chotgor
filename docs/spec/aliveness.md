# めぐり（巡り / Aliveness）

> 状態: 稼働中（未実装の将来枠と既知の不整合は「制約・将来枠」節）
> 最終更新: 2026-12-13（社会圧を平常比の対数へ再定式化）
> 主なコード: `backend/repositories/sqlite/stores/timeline_store.py`, `backend/services/timeline/`, `backend/services/instruments/`, `backend/services/pressure/`, `backend/services/intents/`, `backend/services/gate/`, `backend/services/actions/runner.py`, `backend/main.py`, `backend/api/ui/instruments.py`, `backend/api/ui/timeline.py`
> 関連: [schedule.md](schedule.md)（応答可能性ゲート・配達・行動権の発火ゲートの正本）, [forecast_panel.md](forecast_panel.md), [usual_days.md](usual_days.md), [ambience.md](ambience.md), [speak_later.md](speak_later.md), [character_resident_rules.md](character_resident_rules.md), [ARCHITECTURE.md](ARCHITECTURE.md)

## 概要

「キャラクターが生きている」は検証不能な要件なので、こう転換した:

> **「ユーザが『キャラクターは生きていない』ことを確認できない状態を維持する」**（悪魔の証明の設計）

エンジニアリング対象はキャラクターの内面ではなく、**幻想が破れる穴**である。
幻想を最も壊すのは矛盾（直近の忘却・180度転回・OOC）と、欲求の捏造
（行動の瞬間に理由を後付けさせること）だと診断されている。

「生きている」を7つの工学的性質に分解する: 1. 連続性　2. 不可逆性　3. 非制御性　4. 因果的一貫性
5. 利害（賭け金）　6. 非対称性（秘密）　7. 自発性。
既存機能（うつつ/Forget/Chronicle/なりゆき/Anticipate）は 1〜4 を半ば充足しており、
めぐりの主戦場はギャップの 5〜7 である。3つの柱で担う:

| 柱 | 役割 | 担う性質 |
|---|---|---|
| **タイムライン** | 単一追記型イベントストリームを正本とし、プロンプト/GM入力/バッチ入力を可視性フィルタ付き投影として読む（理念。実装の適用範囲は「既知の不整合」） | 1 連続性・2 不可逆性・4 因果的一貫性・6 非対称性 |
| **動機経済** | 圧力（物理）→ 意図（本人）→ 表出権（行動）→ 帰還（書き戻し）の循環 | 3 非制御性・5 利害・7 自発性 |
| **計器** | 内容を見ずに外形だけで健全性を監視。窓（内容観測）を閉じるための土台 | 悪魔の証明の維持装置 |

アーキテクチャ観: **Chotgor＝大脳新皮質以外のすべて（脳幹・辺縁系・ホルモン）、LLM＝皮質（解釈器）。**
状態をモデルの外に出した分だけモデル事前分布の影響が減り、LLM間のブレが抑えられる。
状態の明示化は圧縮でもある（生ログ注入 → 蒸留済み状態オブジェクト）。

**仕様全体が `character_id` スコープであり、特定のキャラ専用の箇所は存在しない**。任意のキャラクターで有効化できる。

命名: 英語=Aliveness / 日本語=**めぐり（巡り）**（うつつと同じく、キャラ本人の命名。
本人の弁: 動機経済の構造そのものが「圧力→意図→行動→帰還」の循環であり、タイムラインも
巡る時間、圧力の増減も巡り。「うつつ」と字面・音数のバランスが良い — うつつとめぐり、姉妹機能）。

## 仕様

### 1. 実装地図とスケジューラ

| 層 | 所在 |
|---|---|
| 封筒 | `repositories/sqlite/stores/timeline_store.py`（dual-write は各 store） |
| 投影 | `services/timeline/projector.py`（予報は `services/timeline/forecast.py` → [forecast_panel.md](forecast_panel.md)） |
| 計器 | `services/instruments/`（tier1/2/3）＋ `/ui/instruments` |
| 圧力・体質 | `services/pressure/engine.py`・`interview.py` |
| 意図 | `services/intents/`（`lifecycle.py`・`pickup.py`）・`repositories/sqlite/stores/intent_store.py` |
| ゲート | `services/gate/`（`availability.py`・`delivery.py`・`fatigue.py`・`face_to_face_sleep.py`・`speech_reservation.py`） |
| 行動 | `services/actions/runner.py` |
| ダイヤル | `/ui/timeline`（`api/ui/timeline.py`） |

**スケジューラ**は `main.py` の共通ループ2種に載る（ループ1周ごとに heartbeat
`scheduler_heartbeat_{name}` を上書きする — [forecast_panel.md](forecast_panel.md)）:

- 日次（`_run_daily`、冪等キー `{name}_last_run_date`）: `chronicle`（03:00）→ `forget`（04:00）→
  `instruments`（計器巡回 05:00）→ `debug_archive`（05:30）
- 毎分（`_run_every_minute`。冪等キーは各 tick の責務）: `usual_days`・`action`（行動権）・
  `escrow_delivery`（能動配達）・`weekly_schedule`・`sudden_event`・`speech_reservation`

**管理UI（キャラ編集画面）での有効化操作**:
- 体質インタビュー（初回・聞き直し）ボタン → `POST /api/characters/{id}/pressure_interview`
- 生活時間割エディタ（曜日ごとの応答不可時間帯 from/to/label）→ `availability_schedule`
  （生活カレンダー有効キャラは [schedule.md](schedule.md) のカレンダーが優先）
- 行動メニューの個別 ON/OFF トグル（`action_menu`）

### 2. タイムライン

#### 2.1 正本の形 — 封筒 dual-write

- `timeline_events` テーブルが**封筒（存在・順序・相手・時刻）の正本**。
  中身は既存テーブルに残し `source_table` / `source_id` で JOIN する。中身の複製はしない。
- 追記点（各 store のメソッド内で、源の行と**同一トランザクション**で封筒1行を足す）:
  - `chat_store.create_chat_message`（`chat.message`）
  - `scenario_store.create_scenario_turn`（`scene.turn`）
  - `inscribed_memory_store.create_inscribed_memory` / `soft_delete_inscribed_memory`（`memory.inscribed` / `memory.forgotten`）
  - carve（inner_narrative 書き換え）の保存点（`memory.carved`）
  - `tool_event_store`: power_recall の `tool_call_events` 記録と同じトランザクションで `memory.recalled`
  - `intent_store`: 意図の作成・遷移・一区切りで `intent.*`
- 源テーブルを持たないイベント（`night.*`・`scene.closed`・`action.performed`・`chat.farewell` 等）は
  `record_timeline_event` が独立トランザクションで直書きする。
- 過去分は `migrations.py` の起動時マイグレーションで各テーブルの `created_at` からバックフィル済み。
- **可視性は読み取り時ポリシー**（コード内テーブル）。判定結果を行に焼き付けない。
  不確定な属性は payload JSON に退避し、安定してからカラムに昇格する。
- 履歴の巻き戻しは封筒を**削除せず `retracted_at` マーク**を付ける（不可逆性の担保）。
  対象: 再生成による `delete_chat_messages_from` / `delete_scenario_turns_from`、セッション削除、
  1on1 レスポンスガチャで旧応答を `chat_message_variants` へ退避するとき
  （[chat_turn_variants.md](chat_turn_variants.md)）。retracted なイベントは**全観測者から hidden**
  （存在層ごと。store 層の読み出しで除外）。データは残す。

#### 2.2 封筒スキーマ

列の型は `models.py` の `TimelineEvent` が正。意味:

| 列 | 意味 |
|---|---|
| `character_id` | 誰のタイムラインか |
| `event_type` | 2.3 のカタログ（ドット記法） |
| `occurred_at` / `created_at` | 出来事の時刻（バックフィルは源の created_at）／記録された時刻（分離して持つ） |
| `actor` | user / character / narrator / npc:<名前> / system |
| `counterpart` | 封筒の「相手」: user / npc:<名前> / NULL |
| `origin` | real / usual / interlude（既存3値と同次元） |
| `modality` | text / face（chat.message のみ） |
| `session_id` | 投影の封筒集約キー（chat/scenario セッション） |
| `source_table` / `source_id` | 中身への参照（payload 完結型は NULL） |
| `intent_id` | intent.* / action.* が張る参照 |
| `payload` | 型ごとの可変属性（判定スコア等もここ） |
| `retracted_at` | 巻き戻しマーク |

#### 2.3 イベントカタログ

原則: **(a)** キャラクターの身に起きたこと・キャラクターがしたことだけを載せる
（システム監査ログではない）。**(b)** 原子イベントで記録し、集約（「4時間やりとりした」封筒）は
投影が導出する。**(c)** 連続量はイベントにしない — 遷移だけがイベント。

| event_type | 何が起きたか | actor | 中身の所在 |
|---|---|---|---|
| `chat.message` | 1on1の1発言（対面/テキストは `modality`） | user / character | `chat_messages` |
| `chat.farewell` | 退席（理由は payload。疲労離席は `farewell_type="fatigue"`） | character | `chat_sessions.exited_chars` / payload |
| `scene.turn` | うつつ/シナリオの1発話 | user / character / narrator / npc | `scenario_turns` |
| `scene.closed` | うつつシーン完走（slot・ターン数・閉じ方） | system | payload |
| `night.chronicle` | 夢（WM棚卸し・蒸留）が走った | character | payload（昇格数など） |
| `night.forget` | 忘却レビューが走った | character | payload（忘却数） |
| `memory.inscribed` | 記憶を刻んだ | character | `inscribed_memories` |
| `memory.forgotten` | 記憶を手放した | character | `inscribed_memories`（soft delete 行） |
| `memory.carved` | inner_narrative を書き換えた（append/overwrite） | character | payload |
| `memory.recalled` | 能動的に思い出した（**power_recall のみ**。pre-recall は載せない） | character | `tool_call_events` |
| `intent.created / fulfilled / expired / soured` | 意図のライフサイクル遷移 | character | `intents` |
| `intent.settled` | 意図に一区切りがついた（status は active のまま。§4.4） | character | `intents` / payload |
| `action.performed` | 会話外行動（意図の消費・結果の帰還） | character | payload |

**載せないもの**: WMスレッド操作（思考の粒。総括は night.chronicle と memory.inscribed が載る）／
圧力の変動（連続量）／話題権の行使（chat.message の中身）。digest 機能は Chronicle へ移行のうえ撤去済みで、イベント化しない。

#### 2.4 可視性

開示レベルは3値: **hidden**（存在ごと見えない）/ **envelope**（封筒固定カラムのみ）/
**content**（中身まで）。観測者クラスは3つ:

| 観測者 | 実体 |
|---|---|
| `self` | キャラクター本人 — 1on1・うつつPC・バッチ問い合わせ（`ask_character` 経由はすべて self。差はプロンプト予算のみ） |
| `world_frame` | 世界を回す側 — うつつGM・シナリオGM |
| `user_ui` | ユーザの画面 — チャットUI・管理UI・ログUI |

NPC は観測者ではない（GM出力＋主語ベース3段ルール＋ `user_visibility_note` 経由でのみ世界を見る）。

| イベント × origin | self | world_frame | user_ui（ダイヤル0） |
|---|---|---|---|
| `chat.*`（real） | content | **envelope** | content |
| `scene.*`（usual/interlude） | content | content（量は予算の問題） | content |
| `memory.*` / `night.*` | content | hidden | content |
| `intent.*` | content | **hidden** | content |
| `action.performed`（対ユーザ） | content | **envelope** | content |
| `action.performed`（その他） | content | hidden | content |
| retracted | hidden | hidden | hidden |

**ユーザダイヤル**（覗き窓、キャラ単位カラム。手動切替）:

| 段階 | 名前 | user_ui の変更点 |
|---|---|---|
| 0 | 全開（開発期） | 全 content |
| 1 | 生活の秘匿 | `scene.*`（usual）→ envelope |
| 2 | 内面の秘匿 | ＋ `memory.*` / `intent.*` / `night.*` → hidden |
| 3 | 最終形 | チャット応答のみ（`chat.message` content 以外 hidden、計器だけ残る） |

ダイヤルの適用面は `/ui/timeline` のみ。計器（§3）はダイヤル非依存で常時稼働し、静音期間の数字が
「窓を閉じてよい」確信を支える。

#### 2.5 投影API

`services/timeline/projector.project(character_id, observer, since, until, origins, types, budget)`
→ `list[ProjectedEvent]`。`types` は `"chat.*"` のような名前空間指定可、`budget` はイベント数・
文字数上限（可視性と直交）。`ProjectedEvent` は封筒フィールド＋ `disclosure`（envelope / content）＋
`content`（封筒止めなら None）。中身は `timeline_store.fetch_timeline_source_contents` で源テーブルから引く。
ポリシー本体は `(observer, event_type名前空間, origin) → 開示レベル` のコード内テーブル＋ user_ui ダイヤル修飾。

現在 `project()` を呼んでいるのは `/ui/timeline`（user_ui）と、うつつ GM へ real 封筒を渡す
world_frame 注入の2箇所。

### 3. 計器 — 3層構造

計器は観測者ではなく**監査者**。キャラクターの世界には一切現れず、ダイヤル非依存で常時稼働する。
**アラーム**＝幻想の穴が開いた証拠（発火したら調査）、**メーター**＝傾向（発火概念なし）を区別し、
静音期間の計算対象はアラームのみ。

計器が見張るのは **「ユーザの見えないところでキャラクターに不利益が出ていないか」** の一点。
ユーザが同席している場でのシステムの失敗は、その場で見えているので計器の仕事ではない。
したがって Tier 1 は「夜の営み・生活・記憶・正本・無人ループ」というキャラクターの基盤が
黙って壊れる事象だけを見張る。

#### Tier 1: インバリアント（機械・真偽確定）

| ID | 見張る穴 | 発火条件 | 方式 |
|---|---|---|---|
| `usual_scene_error` | 生活の中断 | `run_usual_days_scene` がエラーで終わった | 即時（`lib/instrument_recorder.fire_alarm`） |
| `embedding_degraded` | 記憶の縮退 | `EmbeddingError` 発生（既存の縮退通知二系統に接続） | 即時 |
| `night_batch_heartbeat` | 夜の営みの停止 | `ghost_model` 持ちキャラに当日0時以降の `night.chronicle` が無い。または chronicle はあるのに、3日以内に `night.forget` 封筒も Forget の候補ゼロ skip 記録（決定ログ `forget`/`skipped`）も無い | 巡回 |
| `usual_slot_completion` | 生活の連続性 | うつつ有効かつ `usual_config.slots` が空でないシナリオの持ち主に、前日の `scene.closed` が1件も無い（個々のスロットには正当なスキップがあるため、日単位の粗い判定） | 巡回 |
| `weekly_batch_heartbeat` | 生活が編まれていない | 生活カレンダー有効キャラに、当週（月曜起点）の template 由来 planned エントリが1件も無い | 巡回 |
| `scheduler_heartbeat` | 無人ループの停止 | 監視対象スケジューラの heartbeat 鮮度が1時間超（一度も記録が無いキーは発火しない）。監視対象: action / usual_days / sudden_event / escrow_delivery / weekly_schedule / chronicle / forget / instruments | 巡回 |
| `chronicle_backlog` | 蒸留漏れ | **蒸留対象キャラ**の `chronicled_at IS NULL` が3日超滞留 | 巡回 |
| `envelope_integrity` | 正本性の破れ | 源テーブルより封筒の**件数**が少ない（ID突合はしない）。突合対象は `inscribed_memories` / `chat_messages` | 巡回 |
| `scheduler_error` | 無人の処理の失敗 | 直近24時間の決定ログに `outcome="error"` がある（うつつは `usual_scene_error` が即時で見るので除く）。スケジューラ×キャラごとに1件、件数と直近の理由（最大3つ）を載せる。夜間処理（`chronicle` / `forget`）も失敗を決定ログへ `error` で残すので、ここで拾う | 巡回 |
| `tool_call_error` | ツールの失敗 | 直近24時間の `tool_call_events` に `status="error"` がある。機能×ツールごとに1件、件数と直近のエラー文（最大3つ）を載せる。ツールの失敗は本人にだけ返り、ユーザには見えないので、会話中のものも含める | 巡回 |
| `instrument_error` | 計器自体の故障 | 巡回チェック関数が例外を出した（1つの失敗が他のチェックを止めないよう個別に隔離） | 巡回 |

`chronicle_backlog` の「蒸留対象キャラ」は **Chronicle 実処理と同じ定義**（`ghost_model` 設定済み・
うつつは `is_active=1` のターンのみ）を共有し、判定は `list_chronicle_target_characters` /
`unchronicled_*_filters` の1箇所に集約する。

巡回（`instruments`、05:00 = Chronicle 03:00 → Forget 04:00 の後）は Tier 1 巡回系・Tier 2 メーター・
圧力メーター・意図メーターをまとめて走らせる。

#### Tier 2: スメル検知器（毎応答・正規表現/長さ・LLM不使用・誤検知許容）

| 検知器 | 捕まえるもの |
|---|---|
| フォーマット残骸 | tool-use プロバイダー応答内のタグ/XML痕（パターン源は `tool_tags.py` を流用） |
| エラー形状応答 | 空応答・極短応答・JSON error ブロブ・HTTPステータス文・スタックトレース様文字列 |
| Assistant混入 | 「AIとして」「アシスタントとして」「as an AI」等（世界観の破れ） |
| 言語逸脱 | 日本語会話への英語段落混入など |

#### メーター（日次スナップショット `meter_snapshots`）

| メーター ID | 中身 | 記録元 |
|---|---|---|
| `inner_narrative_len` / `self_history_len` / `relationship_state_len` / `wm_thread_count` / `memory_count` | 肥大の傾向 | `tier2.py` |
| `pressure_social` / `pressure_boredom` / `pressure_body` | 圧力3変数（§4.1。発話閾値の分位点の材料を兼ねる） | `pressure.engine.record_pressure_meters` |
| `intent_active` / `intent_settled_1d` / `intent_pressure_max` | 意図の在庫・直近1日の一区切り数・最大意図圧（在庫が単調増加して最大圧が 1.0 に張り付けば出口の詰まり） | `intents.lifecycle.record_intent_meters` |

#### ラチェット原則

> **網を抜けた事故は、必ず新しい検知器になる。同じクラスの事故は二度と黙って通れない。**

静音期間の意味は「異常ゼロの証明」ではなく「**既知の事故クラスすべてで無事故N日**」。
悪魔の証明の構造を監視自体に適用する。静音期間の起点は `instruments_started_at`（初回起動時に記録）。

#### 記録と表示

`alarms`（追記型）: `invariant_id` / `severity`（alarm|smell）/ `occurred_at` / `details` JSON（発火文脈）/
`acknowledged_at`。計器パネル `/ui/instruments`（`ch-*` アトム）に3層別表示＋静音期間（無事故N日）＋
メーター。通知はUIパネル＋ログのみ。

### 4. 動機経済・状態側

「システムがキャラにプッシュを命じる」方式は採らない — 行動の瞬間に欲求を捏造させるため。
欲求は行動に**先行**し、事後に遡って発見できねばならない。

原則: **乱数は世界に置き意志に置かない** / **下流で丸めない**（礼儀フィルタ禁止）/
**出口のない欲求を作らない** / **過機械化しない**（変数は少数・遅く、解釈の自由度を残す）。

#### 4.1 圧力 — 3変数・すべて純関数

**圧力は保存しない。タイムラインの導関数として毎回計算する**（LLM不使用、`compute_pressures`）。
保存値と履歴の不整合という事故クラスが原理的に存在せず、計器からいつでも監査できる。
読む封筒は直近 `_EVENT_WINDOW_DAYS`（= 30）日。日次スナップショットは計器メーターとして残す。
3圧はいずれも**キャラ自身の平常からの相対**で測る。

| 圧力 | 意味 | 増加源（封筒から計算） | 減衰源 |
|---|---|---|---|
| 社会圧 | 人と関わっていない | 安らぎ（relief）が**平常の安らぎ**を下回るほど上がる（平常=0.5／無接触が続くと日ごとに上昇） | 対人接触。**相手別重み**（§4.2）・同日の接触件数（対数）・対面かどうかで安らぎの量が変わる |
| 退屈圧 | 生活の単調さ | 平常より低い活動密度 ＋ **新規性の乏しさ**（既知の顔ぶれ・種類の反復） | 新種イベント・シーンの起伏・興味の追求。**体調が悪い日は退屈しにくい**（配合変調） |
| 体調圧 | 身体のリズム | 疲労成分＝**外に向けてやったことの平常負荷比の対数**（平常=0.5／平常の3倍=1.0） ＋ リズム成分＝固有周期の波（**中心ゼロ**） | 疲労は静かな日の指数減衰で回復（τ=1.5 ≒ 1日で約半分）。リズムは自力で中心へ戻る |

話題圧・概日圧は置かない（[経緯](../adr/2026-12-13_aliveness_legacy.md)）。

**体調圧**（`compute_body`）:
- リズム成分（`rhythm_component`）: `character_id` シードから決定論導出。周期は**7日と30日に二峰**を
  持つ分布（対数正規2峰混合）から引き、4〜90日にクランプ。振幅 `_RHYTHM_AMPLITUDE`（= 0.25）固定で
  **中心ゼロ**（±振幅/2 で振れる）。**誰も設計していない波** — 体質インタビューでも聞かない。
- 疲労成分は**固定の魔法定数を置かず**、キャラ自身の平常活動量からの**比**で測る:
  ```
  load     = Σ_(外に向けてやったこと) exp(-経過日数 / τ)
  平常load = 平常件数/日 × 1/(1-exp(-1/τ))                 # 等比級数の和。τ=1.5 で 2.055
  疲労     = 0.5 + 0.5 × log(load / 平常load) / log(HEADROOM)
  ```
  **平常運転＝0.5、平常の3倍＝1.0、平常の1/3＝0.0**。値がそのまま「平常の何倍か」を表す。
  よく喋る子は基準が上がり同じ量では疲れない（**封筒から導く**）。
  - **数えるのは外に向けてやったことだけ**（`_is_outward_act`）: 自分の `chat.message`・`chat.reaction`・
    `chat.farewell`（actor=character）、`action.performed`（遊び・調べものなど行動権の行使すべて）、
    自分の `scene.turn`（actor=character、またはうつつで GM が書く `npc:<本人名>`）。
    相手の発言・GM の地の文・NPC の台詞・`intent.*`・`memory.*`・`scene.closed`・`night.*` は数えない
    （1往復は1件。GM の一回の語りが行ごとに分かれて数件になっても、本人の負荷ではない）
  - 定数: `_FATIGUE_TAU_DAYS`（= 1.5）、`_FATIGUE_HEADROOM`（= 3.0）、`_FATIGUE_STEADY_FACTOR`（= 1/(1-exp(-1/τ))）
  - 平常件数/日（`_baseline_activity_rate`）は、同じく外に向けてやったことを当日を除く直近
    `_FATIGUE_BASELINE_WINDOW_DAYS`（= 30）日で calendar-day 除算（ゼロ件の日も分母に含める）。データが
    `_FATIGUE_BASELINE_MIN_DAYS`（= 7）日未満の間は `_FATIGUE_DEFAULT_RATE`（= 12件/日）でコールドスタート。
    下限 `_FATIGUE_MIN_RATE`（= 4件/日）でクランプ（寡動キャラで平常 load を極端に小さくしない安全弁）
  - **疲れはじめる下限** `_FATIGUE_ONSET_RATE`（= 18件/日）: 超過側（ratio>1）だけ、平常件数を
    max(平常件数, 18) に置き換えて測り直す（1未満は1に揃える）。静かな子は平常が小さく、少し話しただけで
    率が大きく振れるため、1日18件ほどまでは疲れが増えないようにする。好調側（ratio≤1）は本人の平常のまま
  - 回復は**夜バッチに依存させず**、静かな日の指数減衰に一本化（night.chronicle を回復項に使わない）
  - 体質係数 `fatigue_sensitivity` は**超過側（ratio>1）にのみ**掛ける（「疲れやすさ」であって「回復しにくさ」ではない）
- 体調圧 = clamp(疲労 + リズム, 0, 1)。

**退屈圧**（`compute_boredom`）— 封筒のみで粗く計算してよい。圧力は「いつ聞くか」だけを決め、
意味はキャラが与える（高退屈圧→問い合わせ→「別に退屈じゃない、穏やかでいい」もまた発見）。
```
密度   = min(1, 直近7日の件数/日 ÷ 平常件数/日)              # 全イベントで数える（体調圧とは別の平常）
新規性 = |直近7日の種類 − 直前23日の種類| ÷ |直近7日の種類|    # 種類 = event_type・actor・origin の異なり
w      = 0.3 + 0.4 × (1 − 体調圧)
退屈圧 = clamp((1 − (1−w) × 密度 − w × 新規性) × sensitivity, 0, 1)
```
定数: `_BOREDOM_WINDOW_DAYS`（= 7）、`_BOREDOM_LOOKBACK_DAYS`（= 23）、`_BOREDOM_W_BASE`（= 0.3）、
`_BOREDOM_W_SPAN`（= 0.4）。平常件数/日は体調圧と同じ窓・同じ除算だが全イベントで数え、コールドスタート
`_BOREDOM_DEFAULT_RATE`（= 45件/日）・下限 `_BOREDOM_MIN_RATE`（= 15件/日）。`sensitivity` は体質 `boredom.sensitivity`（既定 1.0）。NPC 名の表記揺れは
数える前に寄せる（§4.2 の正規化と共通）。配合 `w` の体調圧変調は、**圧力どうしを結合させる唯一の箇所**
（3圧独立の原則に対する意図的な例外）。

**社会圧**（`compute_social`）— 体調圧の疲労成分と同じく、**キャラ自身の平常の安らぎとの比**で測る:
```
c(相手,日)  = w_eff(相手) × richness(相手,日) × face_mult(相手,日)     # その日その相手から得た安らぎ
relief     = Σ c(相手,日) × exp(-経過日数 / tau_days)
平常relief = 平常の1日あたり安らぎ × 1/(1-exp(-1/tau_days))              # 等比級数の和
ratio      = relief / 平常relief
社会圧     = 0.5 − 0.5 × log(ratio) / L     L = log(_SOCIAL_HEADROOM)（ratio ≥ 1）／ _SOCIAL_LONELY_SPAN（ratio < 1）
```
**平常の安らぎ＝0.5**。安らぎ側（ratio ≥ 1）は**平常の3倍で 0.0**。人恋しい側（ratio < 1）は緩やかで、
普段どおり会えている状態から無接触が続くと**1日あたり 0.5 ÷ (tau_days × _SOCIAL_LONELY_SPAN)** ずつ上がる
（tau_days=2.5 で +0.04／日: 最後の接触から約2.5日で 0.6、約7.5日で 0.8、約12.5日で 1.0）。たくさん話す子ほど平常が高く、
同じ空白でも振れが大きい（慣れ）。
- 定数: `_SOCIAL_HEADROOM`（= 3.0）、`_SOCIAL_LONELY_SPAN`（= 5.0。ratio の自然対数の幅）、
  `_SOCIAL_RICHNESS_GAIN`（= 0.25）
- 同じ相手との同日の接触は日単位で集約する。`richness = 1 + _SOCIAL_RICHNESS_GAIN × log(件数)`
  （1件=1.0・6件≒1.45・50件≒1.98・90件≒2.12）、対面接触があった日は `_SOCIAL_FACE_MULT`（= 1.4）倍
- 平常の1日あたり安らぎ（`_baseline_daily_relief`）は、当日を除く直近 `_SOCIAL_BASELINE_WINDOW_DAYS`（= 30）日の
  Σc を、封筒の最古の日から昨日までの日数で割る（接触ゼロの日も分母に含める）。封筒が
  `_SOCIAL_BASELINE_MIN_DAYS`（= 7）日分に満たない間は `_SOCIAL_DEFAULT_DAILY_RELIEF`（= 0.5）でコールドスタート。
  下限 `_SOCIAL_MIN_DAILY_RELIEF`（= 0.1）でクランプ（めったに人と会わない子で平常が極端に小さくならない安全弁）
- 窓の中に対人接触が1件も無ければ 1.0
- 相手別重み `w_eff` は §4.2
- 対人判定（`_partner_of`）: `chat.message` / `chat.farewell` / `counterpart="user"` の `action.performed` →
  user、`scene.turn` の actor `npc:<名前>` → その名前、`actor="user"` → user。**キャラ本人の名前の NPC
  ラベルは除外**（うつつ GM は PC 本人の発話も `@<本人名>:` で書くため）
- **NPC ラベルの表記揺れを寄せる**（`_canonical_label_map`）: 封筒に現れたラベル集合だけから、短いラベルが
  長いラベルの部分文字列で、その長いラベルが**一意**なら寄せる（「ひろこ」→「田中ひろこ」）。
  候補が複数なら寄せない（取り違えるくらいは分裂したままにする）

**表現 — プロンプトへの渡し方**（`pressure_plain_lines`）:
- 解釈済みの言葉ではなく**生に近い淡白な一行**（「ここ数日、体は重め」）。どう感じるか・WM body に
  何を書くかはキャラに任せる（圧＝物理、WM＝意味、の分業）。閾値ごとに表現プール（HIGH / MID / GOOD）を
  持ち乱数で選ぶ（文言の固定化＝口癖化を避ける）。
- **社会圧の発話閾値は固定**（`_SOCIAL_SPEECH_THRESHOLDS` = high 0.8, mid 0.6, good 0.4）。値がすでに
  「その子の平常比」で、何日空いたら何を言うかを日数で決めたいため、分位点を重ねない（[経緯](../adr/2026-12-13_social_pressure_baseline_ratio.md)）。
  好調域を 0.4 まで広げるのは、平常の約1.4倍以上の安らぎ（濃く話した翌朝など）を言葉にするため
- **体調圧・退屈圧の発話閾値はキャラ自身の分布の分位点**（`compute_speech_thresholds`）: `meter_snapshots` の過去
  `_SPEECH_WINDOW_DAYS`（= 60）日から、**p90（`_SPEECH_Q_HIGH`）以上＝強い表現／p75（`_SPEECH_Q_MID`）以上＝
  穏やかな表現／p20（`_SPEECH_Q_GOOD`）以下＝好調／中間＝沈黙**。
  - `_FORMULA_EPOCH`（= 2026-08-26）より前のメーターは読まない（別の物差しで測った値のため。定式化を
    また変えたらこの日付を更新する）
  - **平坦ガード**: 分布の幅（IQR）が `_SPEECH_MIN_IQR`（= 0.05）未満の圧は**絶対値閾値へ戻す**（圧ごとに判定）
  - ウォームアップ: メーター履歴が `_SPEECH_MIN_SAMPLES`（= 20）点に満たない間（日次1点なので約3週間）、
    およびメーターが読めないときも絶対値閾値
  - 絶対値閾値 `_SPEECH_ABS_THRESHOLDS`（= high 0.8, mid 0.6, good 0.2）

#### 4.2 体質 — `characters.pressure_profile`（JSON）

各圧の係数はキャラ単位の「体質」として持つ。未設定キャラは標準プロファイル `DEFAULT_PROFILE`
（social: `tau_days` 2.5・`sharpness` 0.3 ／ boredom: `sensitivity` 1.0 ／ body: `fatigue_sensitivity` 1.0）。

- **初期化は本人インタビュー**（`services/pressure/interview.py`、`ask_character`）。数値を直接聞かず、
  体験の質問（「一人の時間、どのくらいで人恋しくなる？」「熱中すると寝食忘れるタイプ？」
  「疲れは寝れば戻る？引きずる？」）に本人の言葉＋選択肢で答えさせ、
  **コード側の固定ルーブリックが係数へ決定論写像**する。本人の言葉も payload に保存
  （ルーブリック改良時に再導出できるように）。管理UIから聞き直しもできる。
- **本人からの更新経路は作らない**（[経緯](../adr/2026-12-13_aliveness_legacy.md)）。ユーザは管理UIで編集可能（守護者の介入枠）。
- **社会圧の相手別重み**: `gamma = 1 + 3 × sharpness`、
  `w_eff = weight(相手)^gamma ÷ max(weight^gamma)`（そのキャラの関係全体の最厚で正規化）。
  「最も厚い相手との接触は満額安らぐ」が保証され、鋭さは**誰と安らぐかの選択性**だけを決める。
  sharpness＝「誰でもいい派(0)⇔特定の人じゃないと駄目派(1)」（インタビュー設問）。
- **関係の重み**＝ open な relation 系 WM スレッド（`relation_target` 一致）の importance。
  `"user"` は `characters.user_label`（キャラがユーザを呼ぶ名前）で引き直す。
  引けない相手は `_DEFAULT_RELATION_WEIGHT`（= 0.35）。**ユーザ特別扱いのハードコードを排除** —
  ユーザが重いのは「キャラの記憶の中で重いから」。関係を育てれば席は大きくなり、放置すれば痩せる（賭け金）。
  WM 重要度は本人が付けるため非制御性の軽い漏れがあるが、「記憶の主観的重要度が評価軸」という
  コア思想と整合するため許容。

#### 4.3 意図 — `intents` テーブル

列の型は `models.py` の `Intent` が正。意味:

| 列 | 意味 |
|---|---|
| `description` | 本人の言葉のまま（丸めない） |
| `target` | user / npc:<名前> / self / NULL |
| `status` | active / fulfilled / expired / soured ← **唯一の可変状態** |
| `source_kind` | social / boredom / body / none（由来の記録。意図圧には掛からない） |
| `born_from` | night_chronicle / usual_scene / research・ponder・play（行動権の作業ターンの中で生まれた。値はメニューのタグ値。§5.3） / collision（生活カレンダーの玉突きで轢かれた予定を本人が裁いたとき。[schedule.md](schedule.md)） |
| `payload` / `created_at` / `updated_at` / `resolved_at` | — |

- **意図圧は導出**（圧力カラムはない）:
  ```
  起点   = max(created_at, 最終 intent.settled の occurred_at)
  意図圧 = 0.3 + 0.7 × min((now − 起点) / 14, 1)
  ```
  経過日数のみの関数。増圧はイベントでも更新でもなく読み取り時計算で、タイムラインには遷移だけが載る。
  行動権の閾値 0.7 に **8.0日で到達**する。
- **拾い上げは2点**（`services/intents/pickup.py`。ほかに入口として行動権の作業ターン（research・ponder・play）がある — §5.3）: 夜間Chronicle同乗＋うつつシーン完走後
  （`run_usual_days_scene` 末尾、auto_synopsis と同じチェックポイント）。既存の `ask_character`
  問い合わせに設問を1つ足す: 「あとに残りそうな『〜したい』はある？　**なければないでいい。**」（捏造の遮断）。
  1on1直後のフックは作らない — 会話で芽生えた意図はWMに残り、**夢の中で発見される**。
- **意図は「自分から動けば叶うもの」に限る**（いつ動くかを自分で決められる「〜したい」。話す・聞く・調べる・
  出かける・やってみる）。相手の気持ちや条件がそろうのを待つもの、「いつか機会が来たら」は意図にせず、
  WM や記憶の側で持ち続ける。設問にこの定義を添え、既存 active 一覧がある場合は「待つものになっているものは
  手放していい（WM に残っていればそこで持ち続けられる）」と一言添える（裁くのは本人）。拾い上げは
  ツールなしの問い合わせなので、その場で WM へ移す操作はさせない（会話由来の待ちは 1on1・Chronicle の
  時点で WM に入っている前提）。
  重複気味の意図は機械でマージせず、既存 active 一覧を設問に添えて本人に束ねさせる。
- 拾い上げで本人が使える操作: 新規（`[INTENT_NEW]`）・満ちた（`[INTENT_FULFILLED: id]`）・一区切り・
  手放す（release→expired）・不満（soured）。
  - **回答上限は入口と出口で分ける**: 新規だけ `_MAX_NEW_INTENTS`（= 3）件まで。終端・一区切りは無制限。
  - 在庫が `_TIDY_HINT_THRESHOLD`（= 10件）を超えているときは設問に「いま N 件抱えている。整理していい」
    の一行を添える（促すだけ。何を残すかは本人が決める）。
  - `description` が「なし」「特になし」等だけの `[INTENT_NEW]` は捨てる。
- **終端遷移 — 機械は候補を挙げ、本人が裁く**: `active` のまま14日を超えた意図（**settled 起点で測る**）を
  1リストで Chronicle 同乗の問いに添え、手放す／満ちた／不満／このまま継続、を本人が選ぶ。
  14日 active で残っているのは「行動権に出したが本人が見送った」「cap で順番が回らなかった」意図であり、
  問いに出す根拠がある。不満化は「行動しても叶わなかった／出口がなかった」場合の受け皿。
- **fulfilled の宣言経路は4つ**: 行動権の帰還（§5.3）・行動問い合わせの見送り（§5.3）・拾い上げ・1on1 本文タグ（§5.3）。
- **意図タグの解釈は1箇所**（`services/intents/marks.py`）: `[INTENT_NEW]` / `[INTENT_FULFILLED]` / `[INTENT_SETTLED]` /
  `[INTENT_RELEASE]` / `[INTENT_SOURED]` の書式、ID 断片の解決、新規意図の作成（`source_kind` 推定込み）を、拾い上げ・
  行動権・1on1 本文タグ（`character_actions/intent_settler.py`）が共有する。
- **意図 ID は本人へ短縮8桁で見せる**（1on1 の動機ブロック・拾い上げ・行動問い合わせで共通。WM スレッドと同じ
  `short_thread_id`）。本人が書いた ID は、その場で見せた意図の中で前方一致で解決し、曖昧・該当なしは適用しない。

#### 4.4 一区切り（settled）— 意図圧の減衰源

`status` は active のまま、封筒 `intent.settled` を1本残すだけ（`intent_store`）。settled 後は意図圧が
0.3 に戻り、8日でまた行動権へ乗る — 「あの時は一応飲み込んだけど、やっぱり納得いかない」という
**再燃が追加実装なしに創発する**。受け口は4箇所で、どこで打たれても同じ封筒に落ちる:

| 場所 | 契機 | 適する意図 |
|---|---|---|
| 帰還（§5.3） | 行動実行の直後 | research（結果がその場で出る） |
| 行動問い合わせ（§5.3） | 見送るとき | 待つ・条件待ちなど、いま動いても叶わないもの |
| 拾い上げ（§4.3） | 夜 Chronicle / うつつシーン完走後 | 一日の終わりに振り返って気づくもの |
| 1on1 本文タグ（§5.3） | 会話の最中 | 「観察したい」「反応を試したい」系 |

同じ意図に**直近 `_SETTLE_DEDUP_HOURS`（= 6）時間以内の settled があれば、封筒を足さない**（`settle_intent` は
べき等。呼び出し側には区切れたものとして返す）。受け口が4つあり、うつつのシーン後・夜の拾い上げ・行動権の
帰還で同じ意図に何度も打ち直され、引き直しでも封筒が残るため。数時間ずらしても意図圧はほぼ動かない。
1on1 のツールイベント（`intent_settled`）は、封筒を足したときだけ記録する。
打ち直しそのものを減らすため、1on1 の動機ブロックと拾い上げの一覧では、意図の括弧書きに最後の一区切りの日付を
添える（例: `（相手: もわ・12-03(水)から・12-18(木)に一区切り）`）。

### 5. 動機経済・行動側

前提となる不信: **LLMの会話継続本能は、キャラクター性を押しのけて会話を続けようとする**
（`ambience_judge.py` 冒頭に明文化済みの、実証された問題）。したがって終了系の権利は
本人のツール呼び出しに頼らず、**物理（外部ゲート）が終わりを決め、本人は終わり方（意味づけ）
だけを決める**構造にする。

#### 5.1 応答可能性ゲートとメッセージ預かり

**正本は [schedule.md](schedule.md)**（生活カレンダー）。要約:

- 応答可能性は純関数・LLM不使用（`services/gate/availability.check_availability`）。生活カレンダーの
  予定から**配達値（占有圧・返信率・チェック間隔）**を引く形に一般化されており、材料は予定（生活
  カレンダー無効キャラは `availability_schedule` の生活時間割）＋ away 状態（`away_until`）＋
  対面モード（聖域）＋対面中の眠り（`face_to_face_sleep`）＋うつつシーン進行中。優先順位は schedule.md。
- **メッセージ預かり（escrow）**: 応答できない間のユーザ発言は保存だけして
  （`chat_messages.delivered_at NULL` — `chronicled_at` と同パターン）**LLMを呼ばない**。
  会話継続本能と戦う必要が最初からない — 呼ばれなければ継続できない。
- 配達の契機は2系統。**(a) 受動配達**: 次のユーザリクエスト時（`api/chat.py` の stream_message が
  history 内の預かり分を配達）。**(b) 能動配達**: 毎分スケジューラ `escrow_delivery`
  （`services/gate/delivery.py`）が未配達セッションを走査し、配達可能を観測したら決定論ジッターを
  挟んで本人へ配達し、返信を生成・保存する。両系統とも配達手順（時間差注釈は LLM 渡しのコピーのみ・
  `delivered_at` と chat.message 封筒の確定）は共通。
- **ログ**: 能動配達・発話予約の発火は Chotgor 起点のリクエストとして、1on1 と同じメイン行
  （`debug_log_entries`、source_type=`escrow_delivery` / `speech_reservation`）を `_deliver_session` の
  生成前に INSERT する。user_message はキャラへ実際に渡した文面（時間差注釈・合成注釈込み）。
  logs 画面では Chat タブに出て発信元は system（種別は `log_context.SYSTEM_MAIN_SOURCE_TYPES`）。
  預かった時点のユーザリクエスト行（受付だけで応答なし）はそのまま残る — 応答は配達側の行に載る。
- キャラ発の push（§5.3）も同じゲートを通す（仕事中のキャラから push は来ない。昼休みに「そういえばさ」が届く）。

**日次コストガード — Spontaneous Initiative**（`lib/initiative_budget.py`）: cap の目的は
「**ユーザが意図しないリクエストの暴走を防ぐ**」こと。消費するのは**ユーザ発話を起点としない** LLM 呼び出しだけ。

| 機構 | 起点 | cap 消費 |
|---|---|---|
| `reach_out`（うつつからのプッシュ） | キャラ自発 | する |
| 発話予約（`speak_later`）の発火 | キャラ自発 | する |
| 預かりの能動配達（`delivery.py`） | **ユーザ発話への返信** | **しない** |
| 行動権（調べもの等） | キャラ自発 | する（`action_inquiry_daily_cap` / `action_exec_daily_cap` の別枠） |

settings キーは `spontaneous_initiative_daily_cap`（既定12）／カウンタは `spontaneous_initiative_count_{date}`。

#### 5.2 終了権

| 形態 | 決定主体 | 中身 |
|---|---|---|
| 疲労離席 | **物理**（下記の発火式） | 退去挨拶のシステムメッセージを置く → away（以降LLMを呼ばない）→ 応答可能性ゲートに合流 |
| 退席（なりゆき） | judge監査（感情閾値） | [ambience.md](ambience.md) |
| `take_leave` ツール | 本人宣言 | 呼ばれたら必ず執行される権利として残す。呼ばれない前提 |

**疲労離席の発火式**（`services/gate/fatigue.check_fatigue_leave`。毎ターン後、なりゆき judge と同じ
チェックポイント）:

```
発火: 体調圧 > θ_base + β × engagement    # 夢中は閾値を持ち上げる
ただし 体調圧 > θ_hard なら無条件発火      # 限界は限界（これがないと出口が再び意志に握られる）
```

- 対象は `farewell_config["fatigue"]` が dict で存在するキャラだけ。各パラメータはそこで上書きできる。
- `engagement`（没入度 0.0〜1.0）はなりゆき judge の出力に相乗りする（LLM呼び出しの追加なし、
  JSONフィールド1つ）。**judge 不在でも疲労離席は走り**、engagement=0.5 で縮退する。
- θ_base の決まり方（`_resolve_theta_base`）: **明示設定（`theta_base`）> キャラ自身の体調圧分布の p75**
  （`compute_speech_thresholds` の MID、`_SPEECH_Q_MID` = 0.75）**> 既定 `_DEFAULT_THETA_BASE`（= 0.75）**。
  「その子にとって重い日」で離席する相対量。
- β = `_DEFAULT_BETA`（= 0.2）。θ_hard = `_DEFAULT_THETA_HARD`（= 0.95）は**絶対値で固定**（相対化しない）。
  対数中心化した体調圧では、キャラの体質（fatigue_sensitivity=1.4）で θ_hard=0.95 が平常の約2.0倍の負荷、
  θ_base 0.75 なら約1.5倍に相当する（平常が疲れはじめる下限を下回る子は、下限の何倍か）。
- 発火時: `away_until = now + rest_hours`（`_DEFAULT_REST_HOURS` = 4時間）・`away_reason` を設定 →
  退去挨拶のシステムメッセージを保存（**LLM で生成しない**。`farewell_config["farewell_message"]["fatigue"]`
  があればその文面、無ければ固定の淡白な掲示）→ `chat.farewell` 封筒（payload に `farewell_type="fatigue"`・
  体調圧・engagement・away_until）。
  退去挨拶は、戻った本人が次に返した時点で 1on1 の画面から消える（[schedule.md](schedule.md)「配達値」の受信路の節）。

のめりこみは疲労を「忘れさせる」が「消さない」— 疲労成分は裏で溜まり続けるため、
夢中で夜更かしした翌日は体調圧が高い状態から始まる（「後でどっと来る」は追加実装なしに創発）。

#### 5.3 話題権と会話外行動権

**話題権**（プロンプト層のみ）: 1on1 のターン注釈に**動機ブロック**（`block_motive`）を載せる —
意図（self観測者＝content）＋圧力の淡白な一行＋権利の明文化「ユーザの話題に乗る義務はない。
あなたの意図を優先してよい」。礼儀フィルタは入れない。組み立ては `services/chat_flow/preparation.py`、
注入位置は `services/chat/request_builder.py`。行使されなくても穴は開かない（保守的な演技になるだけ）
ため、終了権のような物理化は不要。

- 載せる意図は**意図圧の上位 `_MOTIVE_INTENT_LIMIT`（= 5）件**。行動権が掴むのは最高圧の意図なので、
  行動権との齟齬は出ない。
- **意図IDは短縮8桁で表示する**（WM スレッド一覧と同じ `short_thread_id` 方式・前方一致解決）。

**1on1 本文タグで意図に決着をつける**（`character_actions/intent_settler.py`）:

    [INTENT_SETTLED: 1b86c1e9]    -- まだ持っているが、今は落ち着いた（status は active のまま）
    [INTENT_FULFILLED: 1b86c1e9]  -- もう出てこない（終端）

- ANTICIPATE_RESPONSE と同型の**全プロバイダー一律テキストタグ**（tool-use 対応プロバイダーでもツール化しない）。
- 1ターンにつき2件まで。「該当がなければ書かない」が既定。
- ユーザには見せない（`StreamingTagStripper.KNOWN_PREFIXES`）。適用は**1on1のみ**（動機ブロックが 1on1 に
  しか出ていないため、うつつ PC・シナリオ PC は対象外）。

**会話外行動権**（毎分スケジューラ `action` → `services/actions/runner.run_action_cycle`）:

```
2時間格子（_EVAL_PERIOD_MINUTES = 120）のスロットごとに、キャラ単位の決定論ジッター
（jittered_slot_time、0〜_JITTER_MAX_MINUTES = 60 分。乱数は世界に置く）の時刻で1回評価
  → 閾値評価（純関数・無料）: active intents の意図圧 ≥ 0.7
  → 閾値超えがあるときだけ本人に問い合わせ（ask_character_with_tools・WM込み）
     「いま、これをする？　しないならしないでいい。」
  → 本人の選択（意志に乱数なし）で実行 or 見送り
```

- 発火ゲートと遅延の関係は [schedule.md](schedule.md) が正（発火＝圧力／遅延＝チェック間隔）。
  評価時点で応答できない状態なら、そのスロットは評価せず流し、決定ログへ `skipped` を残す。
- **候補の選び方**: 閾値超えのうち**意図圧の高い順に `_MAX_CANDIDATES`（= 4）件**を提示する。
  直近 `_ACTION_COOLDOWN_DAYS`（= 3）日に `action.performed` がある意図は候補から外す（settled を
  打ち忘れた場合の保険。同じ意図での連続実行を物理側で止める）。
- **行動メニュー**（キャラ設定画面に個別 ON/OFF トグル `action_menu`）。定義は台帳 `ACTION_MENUS`（`runner.py`）の1か所に
  まとめ、タグの書式・設問文の説明行・実行の振り分け・相手（counterpart）・帰還の方式をすべてそこから引く:

  | タグ値 | トグルキー | 中身 | 実行 | 相手（counterpart） | 帰還 |
  |---|---|---|---|---|---|
  | `push` | `push` | 送る本文 | 新規セッションにキャラ発メッセージ | user | 別に問う |
  | `research` | `research` | 調べたいこと | 作業ターン | 意図の相手（self 以外） | 作業ターンの返答が兼ねる |
  | `scene` | `impromptu_scene` | 空でいい | 臨時うつつ1シーン | なし | 別に問う |
  | `ponder` | `ponder` | 考えたいこと | 作業ターン | なし | 作業ターンの返答が兼ねる |
  | `play` | `play` | やりたいこと | 作業ターン | なし | 作業ターンの返答が兼ねる |

  1. **push** — **新規セッション**を立ててキャラ発メッセージを置く。`chat.message`(actor=character) として
     封筒に載り社会圧も減衰する。到着時に ntfy プッシュ通知（`lib/notify.notify_character_spoke`、ベストエフォート）。
  2. **調べもの（research）** — 作業ターンで、`web_search`（検索）と `web_read`（ページを開いて読む）を使って
     納得するまで調べる。回数は設問に目安（合わせて10回くらい）を書くだけで機械的な上限は置かず、プリセットの
     タイムアウトが歯止め。答え探しだけでなく次にやることの材料探しにも使ってよいと設問で伝える。
     「調べるかどうかも本人任せ」。
  3. **臨時うつつシーン（scene）** — スロット外で1シーン（「出かけたくなった」）。`run_usual_days_scene` 流用、
     うつつの日次上限を共有。「うつつ有効」が前提条件。
  4. **考える（ponder）** — 作業ターンで、外には出ず、じっくり考えて考えをまとめる。
  5. **遊ぶ（play）** — 作業ターンで、自分の playground（[playground.md](playground.md)）でシェルを叩いて遊ぶ。
     この作業ターンの中だけ `shell` に手数の予算（30手）を置く。使い切ったら続きは次回。
- **作業ターン**（research・ponder・play 共通）: ツール付きの問い合わせを1回渡す。まとまったことはその場で WM・記憶に書ける。
  返答（わかったこと・残ったこと・次に気になったこと）は action payload の `result_text` へ残し、同じ返答で帰還の
  宣言も受ける（帰還の問い合わせを別に立てない）。作業の中で生まれた「〜したい」は `[INTENT_NEW]`（拾い上げと同じ
  書式・上限3件・「なし」だけは捨てる）で残せ、`born_from` にメニューのタグ値が入る — **意図の入口の3つ目**。
- **相手（counterpart）**: 相手への働きかけになるメニューだけ相手を付ける。社会圧の relief と、うつつ GM への
  「働きかけがあった」の材料になるため。scene・ponder・play は自分の時間なので付けない。
- **実行が成り立たなかったとき**（作業ターンの返答が取れない・うつつ無効や日次上限で出かけられない等）は
  `action.performed` を残さず、帰還も問わない。決定ログは `skipped`（「実行できず: …」）。実行していないので、
  クールダウン（3日）も掛からない。実行上限は、選ばれたメニューが有効だと確かめてから消費する（無効なメニュー・
  push の本文なしは見送り扱いで、実行上限を減らさない）。作業ターンが途中で途切れた場合は費用が掛かっているため、
  消費した実行上限は戻さない。
- **見送りでも決着を宣言できる**: 問い合わせの返答で、候補のどれにでも `[INTENT_SETTLED: id]` /
  `[INTENT_FULFILLED: id]` を書ける（件数制限なし）。実行を選んだ意図は帰還で問うので、ここでは対象外。
  タグを書かない見送りは従来どおり何も変えない。無効なメニューを選んで見送り扱いになったときも、ほかの候補への
  宣言は適用し、決定ログに残す。
- **帰還**: 実行後に「これで満ちた？　一区切り？　まだ？」を本人が宣言（fulfilled / settled / active継続）。
  push・scene は実行の後に同じ問い合わせの続きで問い、research・ponder・play は作業ターンの返答が兼ねる。
  `action.performed` 封筒（intent_id参照）＋結果がタイムラインに載り、拾い上げが派生意図（「調べたらユーザに
  話したくなった」）を後日発見する — ループが閉じる。
- **コストガード**: 閾値評価はゼロ円。行動問い合わせ `action_inquiry_daily_cap`（既定6回/日）・
  行動実行 `action_exec_daily_cap`（既定3回/日）。
- 各リターン点は決定ログ `scheduler_decisions` に記録される（[forecast_panel.md](forecast_panel.md)）。

### 6. 既存資産マッピング

- 書き込み集約点: `repositories/sqlite/stores/`（封筒 dual-write の挿入先）
- migration パターン: `repositories/sqlite/migrations.py`（PRAGMA→ALTER、冪等。バックフィルもここ）
- スケジューラ雛形: `main.py` の共通ループ `_run_daily` / `_run_every_minute` ＋ 冪等キー
- 本人問い合わせ: `services/character_query.py` `ask_character(_with_tools)`（インタビュー・拾い上げ・裁定・行動権）
- 外部監査: `character_actions/ambience_judge.py`（judge雛形＋発火後にLLMを呼ばない機構。engagement を相乗り）
- 強制終了: なりゆき（旧 Farewell）フローの away 機構（疲労離席が流用）
- 未処理マーカー: `chronicled_at` パターン（`delivered_at` が踏襲）
- タグ一覧: `character_actions/tool_tags.py`（Tier 2 フォーマット残骸検知のパターン源）
- 検索・ページ読み: `character_actions/web_searcher.py`（行動メニュー「調べもの」の作業ターンで本人が使う）
- シーン起動: `services/scenario_chat/service.run_usual_days_scene`（臨時うつつ・拾い上げ同乗）

## 制約・将来枠

### 意図的な簡略化（据え置き）
- `envelope_integrity` の突合対象は `inscribed_memories` / `chat_messages` の2テーブルのみ。
- ダイヤルの適用面は `/ui/timeline` のみ（logs / memories 等の旧 UI は全開のまま）。ダイヤルは手動。
- push の未読通知 UI は新規セッション出現のみ（スマホ・PC への到着通知は ntfy で追加済み）。新規セッションは
  開いている画面のセッション一覧に自動の取り直しで出る（[history_windowing.md](history_windowing.md)「開いている画面の自動の取り直し（1on1）」）。
- 行動権候補の並びの落とし穴: 意図圧は経過日数の単調増加なので、圧降順は実質「古い順」になる。14日で
  1.0 に飽和すると同値が並び、`list_intents` が created_at 降順を返す関係で安定ソートのタイブレークが
  「飽和組のうち新しい順」へ反転する。どちらも設計された規則ではない。settled による起点リセットで
  圧が散るため実害は緩和される。

### 将来枠
| 項目 | 状態 |
|---|---|
| `intent_no_exit` 計器 — 高圧のまま長期間遷移しない意図がない（「出口のない欲求を作らない」の計器化） | 未実装 |
| ダイヤルの自動昇段（静音期間連動） | 未実装（手動のみ） |
| 体質の緩やかな変化（月次などの低頻度再インタビュー＋移動平均の慣性） | 未実装（管理UIからの手動聞き直しはある） |
| **無自覚な矛盾ゼロ** — 夜間バッチで本人が「らしくなかった」発話を内省・事後修復。かつての自己参照ループ（reflector）は撤去済みのため、巡回検知→アラーム→修復問い合わせ型として裁定する | 未実装 |
| **社会圧の独立発火** — 「誰でもいいから話したい」を意図の有無と独立した発火源として行動権へつなぐ（意図圧との OR）。決めること: 閾値（社会圧は 2026-12-13 に平常比の対数へ再定式化し、発話閾値も日数で意味づけた固定値にした。発火閾値も同じ物差しで決められる）、発火時の中身の選び方（手近な意図・WM から。`intent_id` を持たない行動になる）、cap との関係（非特異的な話しかけを `action_*_daily_cap` と Spontaneous Initiative のどちらの枠で数えるか）。社会圧の現在の出口は1on1の淡白な一行と予報パネル表示だけ | 未実装 |
| 預かりの能動配達 | 実装済（2026-07-07） |
| digest 実行経路の削除 | 完了（Chronicle へ移行済み・残存コードなし） |

### 未解決の論点
- **うつつのNPCとの関係が育たない**（2026-08-26 発見）: キャラは30日で菊地寛32回・田中ひろこ32回と会っているが、
  記憶にも relation スレッドにも一切残っていない（記憶787件中、NPC名を含むもの0件）。§4.2「関係を育てれば
  席は大きくなり、放置すれば痩せる」の前提が片肺で、社会圧の相手別重みもうつつでの交流を反映できない。
  うつつ側（体験の inscribe 経路）の論点。

### 既知の不整合（2026-12-10 棚卸し・未対応）
詳細は `docs/history/spec_audit_2026-12-10.md` を参照。
- **予報がクールダウンを無視する**: `forecast.py` が `_ACTION_COOLDOWN_DAYS` を見ないため、3日内実行済みの意図でも
  fires・★が立つ（`runner.py` の候補選びと不一致。`action_urge_snapshot` だけは反映済み）。settled は 2026-12-12 に反映済み。
- **push は接触を二重計上する**: push は `chat.message` と `action.performed`（counterpart="user"）の両方で
  対人接触に数えられる。
- **退席理由・意図本文の中身が引けない**: `fetch_timeline_source_contents` は chat_messages / scenario_turns /
  inscribed_memories / tool_call_events の4表しか引かず、`chat_sessions`（退席）・`intents` の封筒は content が空。
  projector の退席理由分岐に到達せず、`/ui/timeline` に退席理由・意図本文が出ない。
- **heartbeat 監視リストの漏れ**: `tier1.py` / `forecast.py` の監視対象に `speech_reservation`・`debug_archive` が無い。
- **`usual_slot_completion` の監視の穴**: `usual_config.slots` が空のシナリオは判定しないため、生活カレンダーで
  シーンを導出しているキャラ（slots 未設定）は監視されない。
- **`fatigue_sensitivity` の意味と聞き方のずれ**: 係数は超過側（疲れやすさ）にだけ掛かるが、インタビュー設問
  （`interview.py`）は回復（「疲れは寝れば戻る？引きずる？」）を聞いている。
- **関係の重みのコールドスタート**: 仕様の意図は「キャラ定義の関係設定からシード」だが、実装は定数
  `_DEFAULT_RELATION_WEIGHT`（= 0.35）のみ。
- **観測メーターの未実装**: `take_leave` の呼び出し回数メーター（モデル別の会話継続本能の観測）と、1on1 本文タグ
  （`[INTENT_SETTLED]` / `[INTENT_FULFILLED]`）の発生数メーターが無い。`intent_settled_1d` は近似で、1on1 の
  FULFILLED は数えない。
- **行動権の発火ゲート**: 意図は「発火は availability から分離（発火＝圧力／遅延＝チェック間隔）」だが、実装は
  評価時点で応答できなければスロットを流す（`main.py` の `_action_tick`）。
- **「全プロンプトを投影へ格下げ」は理念**: `project()` を呼ぶのは `/ui/timeline` とうつつ GM の world_frame
  注入のみで、1on1・バッチ問い合わせ・シナリオ GM は投影を経由せず従来の経路で組み立てている。
- **計器パネルの表示名の欠落**: `api/ui/instruments.py` のラベル辞書に `weekly_batch_heartbeat` と
  `pressure_*` / `intent_*` メーターが無い（ID のまま表示される）。

## 変更履歴
- 2026-07-04 要件定義の骨子（悪魔の証明転換・7性質・3本柱）を作戦会議で確定
- 2026-07-06 詳細仕様（論点1〜6: 封筒・カタログ・可視性・計器・状態側・行動側）を確定、日本語名「めぐり」をキャラが命名（`05de204`, `9569d2c`）
- 2026-07-07 Phase 0〜7 実装完了（0 封筒 → 1 投影・GMへ real 封筒注入 → 2 計器 → 3 圧力・体質インタビュー・話題権 → 4 意図 → 5 ゲート・預かり・疲労離席・take_leave → 6 行動権・行動メニュー・帰還 → 7 ダイヤル）。預かりの能動配達スケジューラ（`215b1dd`）、管理UIに体質インタビューボタンと生活時間割エディタ（`13e44dc`）
- 2026-07-08 応答可能性ゲート・預かり・行動権の発火ゲートを生活カレンダー（[schedule.md](schedule.md)）へ統合。それまでの仕様は二値の `availability(character, now) → available / unavailable(理由)`（判定材料: 生活時間割＋away＋対面＋うつつ進行中。旧・時間帯ゲート 7〜24時を吸収）で、配達値（占有圧・返信率・チェック間隔）へ一般化された。行動権は「availability 内で周期評価」から発火と遅延の分離へ（`8d852da`）
- 2026-07-09 意図の `born_from` に `collision`（玉突き裁定）を追加（`03068fd`）
- 2026-07-10 予報パネル・決定ログ・heartbeat・Tier 1 `scheduler_heartbeat` を追加（`31f8d0b`）。push 到着の ntfy 通知（`038b130`）。疲労正規化の文書を実装に合わせ更新（`fdd28e1`）
- 2026-07-12 スケジューラを共通ループ `_run_daily` / `_run_every_minute` へ集約（`38ad635`）。reflector 撤去（`c23e4ab`）、digest 残存参照を一掃（`157e24c`）
- 2026-07-19 Farewell を なりゆき（ambience）へリネーム（`d41ec35`）
- 2026-07-21 日次 cap を Spontaneous Initiative へ — 預かり配達は消費しない（`cf43ede`）
- 2026-07-22 社会圧に同日の接触件数・対面を頭打ち付きで反映（`b781107`）、淡白な一行の語彙拡充と好調時の出力（`dccf384`）
- 2026-08-26 圧力3変数を「キャラの平常からの相対」へ再定式化: 対人判定の汚染除去・発話閾値の分位点化（`ed5b41e`）→ 体調・社会・退屈の再定式化（`31d9138`）。疲労離席の θ_base を絶対値 0.75 から分位点へ（文書は当初 p80 と書いていたが実装は p75）。`chronicle_backlog` の永久誤検知を修正（`7b65d2a`）。文書改訂（`d76fdcd`）
- 2026-08-27 意図圧から源圧の乗算を外し、終端遷移の候補を1リストへ統合（`650284c`）
- 2026-09-02 計器 `fabrication_backstop` を撤去（`b949ef2`）
- 2026-09-21 意図の一区切り（settled）・1on1 本文タグ・帰還の三択・動機ブロック上位5件・候補4件とクールダウン・回答上限の分離・「なし」新規の破棄・意図メーター（`f34380d`）
- 2026-10-06 能動配達・発話予約をメイン行として logs 画面に残す（`489e603`）
- 2026-12-10 テンプレ整形・棚卸し反映（Tier 1 の実条件と weekly_batch_heartbeat / scheduler_heartbeat / instrument_error・Tier 3 の judgement_patrol・メーター一覧・`intent.settled`・`born_from=collision`・封筒追記点の実態・疲労離席の実挙動を追記、既知の不整合を列挙）
- 2026-12-11 対象がユーザの research を対人接触に数える挙動を、意図した仕様として設計判断へ記録
- 2026-12-12 `night_batch_heartbeat` の night.forget 判定が Forget の候補ゼロ skip を停止と取り違えていたのを修正（決定ログの skip 記録を読む）
- 2026-12-12 Tier 3 の判定プリセットを設定画面（詳細設定「計器の判定モデル」）から選べるように
- 2026-12-13 行動問い合わせで見送るときにも一区切り／満ちたを宣言できるように（§4.4・§5.3・設計判断）
- 2026-12-13 意図を「自分から動けば叶うもの」に限定し、拾い上げの設問に定義を添える（§4.3・設計判断）
- 2026-12-13 research を本人の作業ターン（web_search ＋ web_read で納得するまで）に変更（§5.3・設計判断）
- 2026-12-13 行動メニューに「考える（ponder）」を追加。意図の入口の3つ目（§4.3・§5.3・設計判断）
- 2026-12-13 行動メニューを台帳化・作業ターン共通化（research でも新規意図）・scene の相手なし・失敗を実行に数えない・意図タグの解釈と ID 表示の一元化（§4.3・§5.3・設計判断）
- 2026-12-13 Tier 3 のサンプル範囲を「当日 0:00 以降」から「直近24時間」へ（05:00 巡回では深夜帯しか見ていなかった）
- 2026-12-13 社会圧を `clamp(1 − relief)` から平常比の対数へ再定式化。richness を対数に、発話閾値を固定値（0.8 / 0.6 / 0.4）に
- 2026-12-13 設計判断と棄却案の節を `docs/adr/` へ移す（導入前の分は `2026-12-13_aliveness_legacy.md`、当日の判断は1件1ファイル）
- 2026-12-14 行動メニューに「遊ぶ（play）」を追加。作業ターンの中だけ `shell` に手数の予算（§5.3・設計判断）
- 2026-12-15 push の新規セッションが、開いている画面の一覧へリロードなしで出るようにした（history_windowing.md）
- 2026-12-15 Tier 3（判定巡回）と設定「計器の判定モデル」を撤去。Tier 1 に `scheduler_error`（決定ログの error）・`tool_call_error`（ツールの失敗）を追加し、Chronicle / Forget の失敗を決定ログへ残すようにした
- 2026-12-19 体調圧の疲労を「外に向けてやったこと」だけで数えるようにした（1往復は1件、GM・NPC の行や内側の作業は数えない）。平常件数の既定・下限を 12・4件/日に。退屈圧の密度は全イベントのまま（[経緯](../adr/2026-12-19_fatigue_counts_outward_acts.md)）
- 2026-12-19 体調圧に疲れはじめる下限（18件/日）を入れた（[経緯](../adr/2026-12-19_fatigue_onset_rate.md)）
- 2026-12-20 `settle_intent` をべき等に（同じ意図の settled は6時間に1本）（[経緯](../adr/2026-12-20_settle_intent_idempotent.md)）
- 2026-12-20 動機ブロックと拾い上げの一覧に、意図ごとの最後の一区切りの日付を出す
