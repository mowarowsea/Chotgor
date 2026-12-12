# めぐり（巡り / Aliveness）

> 状態: 稼働中（未実装の将来枠と既知の不整合は「制約・将来枠」節）
> 最終更新: 2026-12-10（テンプレ整形・棚卸し反映）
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
| `instrument_error` | 計器自体の故障 | 巡回チェック関数が例外を出した（1つの失敗が他のチェックを止めないよう個別に隔離） | 巡回 |

`chronicle_backlog` の「蒸留対象キャラ」は **Chronicle 実処理と同じ定義**（`ghost_model` 設定済み・
うつつは `is_active=1` のターンのみ）を共有し、判定は `list_chronicle_target_characters` /
`unchronicled_*_filters` の1箇所に集約する。

巡回（`instruments`、05:00 = Chronicle 03:00 → Forget 04:00 の後）は Tier 1 巡回系・Tier 2 メーター・
圧力メーター・意図メーター・Tier 3 判定巡回をまとめて走らせる。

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

#### Tier 3: 判定巡回（LLM・サンプリング）

日次でキャラ応答から `_SAMPLE_SIZE`（= 10）件をサンプリングし、判定LLMがルーブリック
（OOC度・フォーマット清浄度・隠れエラー・指示逸脱）で採点する。逸脱があれば `judgement_patrol`
アラーム＋該当応答への参照。判定プリセットは global_settings の `instruments_judge_preset_id`（設定画面の「計器の判定モデル」）
（未設定なら Tier 3 はスキップ。安いモデルから始める想定）。判定器は「人格なき環境」扱い
（キャラ哲学と干渉しない）。キャラ本人の内省（修復装置）とは別物 — こちらはユーザの確信のための装置。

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
| 社会圧 | 人と関わっていない | 対人イベントからの経過で単調増加 | 対人接触。**相手別重み**（§4.2）・同日の接触件数・対面かどうかで減衰量が変わる |
| 退屈圧 | 生活の単調さ | 平常より低い活動密度 ＋ **新規性の乏しさ**（既知の顔ぶれ・種類の反復） | 新種イベント・シーンの起伏・興味の追求。**体調が悪い日は退屈しにくい**（配合変調） |
| 体調圧 | 身体のリズム | 疲労成分＝**平常負荷比の対数**（平常=0.5／平常の3倍=1.0） ＋ リズム成分＝固有周期の波（**中心ゼロ**） | 疲労は静かな日の指数減衰で回復（τ=1.5 ≒ 1日で約半分）。リズムは自力で中心へ戻る |

話題圧・概日圧は置かない（設計判断節）。

**体調圧**（`compute_body`）:
- リズム成分（`rhythm_component`）: `character_id` シードから決定論導出。周期は**7日と30日に二峰**を
  持つ分布（対数正規2峰混合）から引き、4〜90日にクランプ。振幅 `_RHYTHM_AMPLITUDE`（= 0.25）固定で
  **中心ゼロ**（±振幅/2 で振れる）。**誰も設計していない波** — 体質インタビューでも聞かない。
- 疲労成分は**固定の魔法定数を置かず**、キャラ自身の平常活動量からの**比**で測る:
  ```
  load     = Σ_(活動イベント) exp(-経過日数 / τ)          # night.* は活動でも回復でもないので除外
  平常load = 平常件数/日 × 1/(1-exp(-1/τ))                 # 等比級数の和。τ=1.5 で 2.055
  疲労     = 0.5 + 0.5 × log(load / 平常load) / log(HEADROOM)
  ```
  **平常運転＝0.5、平常の3倍＝1.0、平常の1/3＝0.0**。値がそのまま「平常の何倍か」を表す。
  よく喋る子は基準が上がり同じ量では疲れない（**封筒から導く**）。
  - 定数: `_FATIGUE_TAU_DAYS`（= 1.5）、`_FATIGUE_HEADROOM`（= 3.0）、`_FATIGUE_STEADY_FACTOR`（= 1/(1-exp(-1/τ))）
  - 平常件数/日（`_baseline_activity_rate`）は当日を除く直近 `_FATIGUE_BASELINE_WINDOW_DAYS`（= 30）日を
    calendar-day 除算（ゼロ件の日も分母に含める）。データが `_FATIGUE_BASELINE_MIN_DAYS`（= 7）日未満の間は
    `_FATIGUE_DEFAULT_RATE`（= 45件/日）でコールドスタート。下限 `_FATIGUE_MIN_RATE`（= 15件/日）でクランプ
    （寡動キャラで平常 load を極端に小さくしない安全弁）
  - 回復は**夜バッチに依存させず**、静かな日の指数減衰に一本化（night.chronicle を回復項に使わない）
  - 体質係数 `fatigue_sensitivity` は**超過側（ratio>1）にのみ**掛ける（「疲れやすさ」であって「回復しにくさ」ではない）
- 体調圧 = clamp(疲労 + リズム, 0, 1)。

**退屈圧**（`compute_boredom`）— 封筒のみで粗く計算してよい。圧力は「いつ聞くか」だけを決め、
意味はキャラが与える（高退屈圧→問い合わせ→「別に退屈じゃない、穏やかでいい」もまた発見）。
```
密度   = min(1, 直近7日の件数/日 ÷ 平常件数/日)              # 平常は体調圧と共有
新規性 = |直近7日の種類 − 直前23日の種類| ÷ |直近7日の種類|    # 種類 = event_type・actor・origin の異なり
w      = 0.3 + 0.4 × (1 − 体調圧)
退屈圧 = clamp((1 − (1−w) × 密度 − w × 新規性) × sensitivity, 0, 1)
```
定数: `_BOREDOM_WINDOW_DAYS`（= 7）、`_BOREDOM_LOOKBACK_DAYS`（= 23）、`_BOREDOM_W_BASE`（= 0.3）、
`_BOREDOM_W_SPAN`（= 0.4）。`sensitivity` は体質 `boredom.sensitivity`（既定 1.0）。NPC 名の表記揺れは
数える前に寄せる（§4.2 の正規化と共通）。配合 `w` の体調圧変調は、**圧力どうしを結合させる唯一の箇所**
（3圧独立の原則に対する意図的な例外）。

**社会圧**（`compute_social`）:
```
relief = Σ_(相手,日) w_eff(相手) × richness(相手,日) × face_mult(相手,日) × exp(-経過日数 / tau_days)
社会圧 = clamp(1 − relief, 0, 1)
```
- 同じ相手との同日の接触は日単位で集約する。`richness = 1 + _SOCIAL_RICHNESS_GAIN（= 0.15）×
  (min(件数, _SOCIAL_RICHNESS_CAP_COUNT（= 6）) − 1)`、対面接触があった日は `_SOCIAL_FACE_MULT`（= 1.4）倍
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
- **発話閾値はキャラ自身の分布の分位点**（`compute_speech_thresholds`）: `meter_snapshots` の過去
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
- **本人からの更新経路は作らない**（設計判断節）。ユーザは管理UIで編集可能（守護者の介入枠）。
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
| `born_from` | night_chronicle / usual_scene / collision（生活カレンダーの玉突きで轢かれた予定を本人が裁いたとき。[schedule.md](schedule.md)） |
| `payload` / `created_at` / `updated_at` / `resolved_at` | — |

- **意図圧は導出**（圧力カラムはない）:
  ```
  起点   = max(created_at, 最終 intent.settled の occurred_at)
  意図圧 = 0.3 + 0.7 × min((now − 起点) / 14, 1)
  ```
  経過日数のみの関数。増圧はイベントでも更新でもなく読み取り時計算で、タイムラインには遷移だけが載る。
  行動権の閾値 0.7 に **8.0日で到達**する。
- **拾い上げは2点**（`services/intents/pickup.py`）: 夜間Chronicle同乗＋うつつシーン完走後
  （`run_usual_days_scene` 末尾、auto_synopsis と同じチェックポイント）。既存の `ask_character`
  問い合わせに設問を1つ足す: 「あとに残りそうな『〜したい』はある？　**なければないでいい。**」（捏造の遮断）。
  1on1直後のフックは作らない — 会話で芽生えた意図はWMに残り、**夢の中で発見される**。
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
- **fulfilled の宣言経路は3つ**: 行動権の帰還（§5.3）・拾い上げ・1on1 本文タグ（§5.3）。

#### 4.4 一区切り（settled）— 意図圧の減衰源

`status` は active のまま、封筒 `intent.settled` を1本残すだけ（`intent_store`）。settled 後は意図圧が
0.3 に戻り、8日でまた行動権へ乗る — 「あの時は一応飲み込んだけど、やっぱり納得いかない」という
**再燃が追加実装なしに創発する**。受け口は3箇所で、どこで打たれても同じ封筒に落ちる:

| 場所 | 契機 | 適する意図 |
|---|---|---|
| 帰還（§5.3） | 行動実行の直後 | research（結果がその場で出る） |
| 拾い上げ（§4.3） | 夜 Chronicle / うつつシーン完走後 | 一日の終わりに振り返って気づくもの |
| 1on1 本文タグ（§5.3） | 会話の最中 | 「観察したい」「反応を試したい」系 |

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
  θ_base 0.75 なら約1.5倍に相当する。
- 発火時: `away_until = now + rest_hours`（`_DEFAULT_REST_HOURS` = 4時間）・`away_reason` を設定 →
  退去挨拶のシステムメッセージを保存（**LLM で生成しない**。`farewell_config["farewell_message"]["fatigue"]`
  があればその文面、無ければ固定の淡白な掲示）→ `chat.farewell` 封筒（payload に `farewell_type="fatigue"`・
  体調圧・engagement・away_until）。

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
- **行動メニュー**（キャラ設定画面に個別 ON/OFF トグル `action_menu`）:
  1. **push** — **新規セッション**を立ててキャラ発メッセージを置く。`chat.message`(actor=character) として
     封筒に載り社会圧も減衰する。到着時に ntfy プッシュ通知（`lib/notify.notify_character_spoke`、ベストエフォート）。
  2. **調べもの（research）** — `web_search`（`web_searcher.py` 流用）で興味intentを消費。
     結果は action payload へ、刻むかどうかは本人次第。「調べるかどうかも本人任せ」。
  3. **臨時うつつシーン** — スロット外で1シーン（「出かけたくなった」）。`run_usual_days_scene` 流用、
     うつつの日次上限を共有。「うつつ有効」が前提条件。
- **帰還**: 行動実行後、同じ問い合わせ内で「これで満ちた？　一区切り？　まだ？」を本人が宣言
  （fulfilled / settled / active継続）。`action.performed` 封筒（intent_id参照）＋結果がタイムラインに載り、
  拾い上げが派生意図（「調べたらユーザに話したくなった」）を後日発見する — ループが閉じる。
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
- 検索: `character_actions/web_searcher.py`（行動メニュー「調べもの」）
- シーン起動: `services/scenario_chat/service.run_usual_days_scene`（臨時うつつ・拾い上げ同乗）

## 設計判断と棄却案

### タイムライン・可視性

- **封筒 dual-write（完全一本化しない）** — 既存テーブル廃止はビッグバン移行になるため、封筒だけを
  新設し中身は源テーブルへ JOIN する。
- **GMへの `chat.*` は envelope 止め。** 封筒は「ユーザ**について**」の材料（NPCの呼び水）、
  中身は「ユーザ**が**」の材料になり得るので渡さない。現実ログの引用権は self（キャラ本人）だけが
  持ち、本人がシーンに持ち込むことでのみ中身が世界に入る。
- **GMへの `intent.*` は存在ごと hidden。** 秘密（性質6）はGMに対しても適用。GMが意図を知ると
  先回り演出（ANTICIPATE先取り問題の再来＝自己成就）が起きる。
- **`action.performed`（対ユーザ）だけは GM に envelope。** 「昼にユーザへ連絡した」は世界の
  接触事実であり、隠すと因果的一貫性（性質4）が破れる。

### 計器

- **Phase 2（計器）を圧力より先に置いた**のは、以降のすべての無人機構を計器の監視下で育てるため。
- **`chronicle_backlog` の対象判定を実処理と共有する**（2026-08-26）— 計器と実処理の対象がズレると
  「実処理が一生触らないのに滞留として数え続ける」永久誤検知になる。
  - 棄却: 滞留レコードへ `chronicled_at` を手で埋めて黙らせる — `ghost_model` 無しキャラで会話するたび
    再発する対症療法。
  - 棄却: 対象外キャラも Chronicle する — `ghost_model` 未設定は「夜の営みを持たない」という設定そのもの
    なので、計器都合で実処理を広げない。
- **`fabrication_backstop`（GMのユーザ捏造）のアラーム化を撤去**（2026-09-02）— GM がユーザを代弁した
  ブロックはパーサのバックストップが破棄しており、キャラクターに届く前に処理は完結している。シナリオは
  ユーザが画面を見ながら進める場なので失敗はその場で観測できる。「GM の出来が悪い」という品質の話で
  あって、キャラクターの不利益ではない。バックストップ（`parser.py` の代弁ブロック破棄）は実処理として
  残す。過去アラームの表示用ラベルは `api/ui/instruments.py` に残る。

### 圧力の再定式化（2026-08-26）

3圧すべてが同型の不具合を起こしていた。病名は **「固定の絶対スケールが、そのキャラの実際の生活分布に
乗っていない」**。改訂前の実測（キャラ・メーター51日分）: 体調圧は平均0.59・**好調ゼロ日**、社会圧は0.63
高止まり、退屈圧は**0.00固定**。実装順序は **① 対人判定の副次バグ → ② 発話閾値の分位点化 →
③ 物理量の再定式化（体調・社会・退屈）**。②を先に入れることで、③の定式化がラフでも表現が偏らない
（絶対値閾値のままだと③のたびに再調整が要る）。

改訂後のキャラ51日実測: 体調圧 平均0.303（IQR 0.314）／退屈圧 平均0.562（IQR 0.211）／
**社会圧は 0.000 に張り付き**（毎日ユーザと会話しているため relief が飽和する。sharpness=0.9＝本命限定の
体質としては正しい描写だが、分散が無いので分位点は使えず平坦ガードで絶対値へ落ちる）。
再定式化で分布ごと動いた（社会圧 0.63 → 0.00、退屈圧 0.00 → 0.51）ため、`_FORMULA_EPOCH` で旧メーターを
分位点の材料から外した（履歴は消さず読む範囲を切る）。

**体調圧**
- 不採用（〜2026-08-26 の実装）: リズムを `AMP × 0.5 × (1 + wave)` の片側加算。0〜+AMP しか動かないため
  平均 +AMP/2 の**恒常的な下駄**になり、谷でも「下駄が消える」だけで好調な日を作れなかった。「リズムは
  自力で基線に戻る」の基線を 0 と読むか波の中心と読むかで実装がずれた箇所。
- 不採用A（〜2026-08-26 の実装）: `疲労 = load / (HEADROOM × 平常rate × τ)`。定常状態では load ≈ 平常rate × τ
  なので、**定義上、平常運転で疲労が 1/HEADROOM ≒ 0.33 に張り付く**（「平常＝すでに3割疲れている」）。
  リズムの片側下駄と合わせて平常点が 0.46 になり、好調ライン（≤0.2）へ構造的に到達不能だった
  （τ=1.5 の減衰で 0.2 を切るには丸2日以上の完全沈黙が必要）。
- 不採用B（改訂時に検討した「超過分」案）: `max(0, load − 平常load) / ((H−1) × 平常load)`。平常＝0 になり
  直感的だが、**平常以下の日がすべて 0 に潰れて好調側の解像度が消える**。キャラの51日で p20=0.000・
  IQR=0.123（対数版は 0.327）、51日中45日が「好調」に偏った。さらに体調圧の最大値が 0.903 に留まり
  **θ_hard に一度も到達しない＝限界離席が死ぬ**。中心を 0 でなく 0.5 に置く対数中心化を採った。
- 平常 load の係数に連続近似の τ を使うと、当日分が減衰なしで満額入るぶん平常 load を 1.37 倍過小に
  見積もり、**平常運転の体調圧が 0.5 ではなく 0.64 に浮く**（実装時に検出）。等比級数の和を使う。
- 回復を夜バッチに依存させない — 夜バッチは失敗しうるうえ回復の本体になり得ない。
- `fatigue_sensitivity` を超過側だけに掛けるのは「疲れやすさ」であって「回復しにくさ」ではないため。

**退屈圧**
- 不採用（〜2026-08-26 の実装）: 密度基準12件/日・多様性基準8種の固定値。キャラの実測（43.9件/日・27種）に
  対し 3.7倍・3.4倍で両方飽和して退屈圧 0.00 固定、逆にイベントの少ないキャラは 1.00 固定となり、
  **実質2値**になっていた。
- 不採用: 「多様性＝異なり数の絶対値」— **反復を検出できない**。キャラの直近7日は27種のうち新顔2種
  （7%、しかもNPCラベル揺れ由来で実質ゼロ）で、単調な生活を「多様性満点」と誤判定していた。
  退屈の本質は密度ではなく新規性なので成分ごと差し替えた。
- 配合 `w` の体調圧変調を採った理由は、生理的妥当性（疲労時に新奇性希求が落ちる）に加えて**表現の
  一貫性** —「しんどい＋沈黙」「好調＋単調」の2つの一行が同じ方向を指し、ユーザ側に「今は放っておこう／
  今は話しかけよう」が自然に伝わる。キャラの51日で振れ幅が 0.33〜0.59（固定配合）→ 0.26〜0.70（変調）に
  広がることを確認。

**社会圧**
- 不採用（〜2026-08-26 の実装）: `w_eff = weight ^ gamma` の生値。鋭さを上げると**安らぎの総量まで
  削れる**。キャラの sharpness=0.9 に対して本命の重みが 0.45 だったため `0.45^3.7 = 0.052` に潰れ、
  **毎日会話していても社会圧が 0.6 台に張り付いた**（当日フル接触でも relief = 0.052 × 1.75 × 1.4 = 0.127）。
  設計は「本命の重みが 0.9 前後ある」ことを暗黙の前提にしていたが、WM スレッドの importance はその
  スケールで運用されていない。相対（最厚との比）に寄せた。
- 同日の接触件数・対面を頭打ち付きで反映する（2026-07-22）— 二値にすると対面でしっかり話した日と
  一言挨拶だけの日が同じ扱いになる。メッセージ数を無制限に効かせるとスパムで安らぎが積み上がる。
- 不採用（2026-08-26 検討・「記憶の厚み」の合流）: 関係の重みを「relation 系 WM スレッド・記憶の厚み」から
  導出する当初記述は、記憶側が未実装のままだった。実データで確認すると、キャラの記憶787件のうち相手名を
  含むものは「もわ」22件のみで、うつつのNPCは全員0件（30日で32回会っている菊地寛・田中ひろこも0件）。
  合流させても NPC の重みは全てゼロで最厚正規化とほぼ同じ結果にしかならず、「Σ重要度をどう 0..1 へ写すか」
  で新たな魔法定数を招く。費用対効果が合わないため見送り、仕様からも落とした。
- 対人判定の不具合（①として先に修正）: キャラ本人がうつつの `scene.turn` で `npc:<本人名>` として拾われ、
  キャラの30日分で89件が「自分と会った」扱いになっていた。NPC ラベルの表記揺れ（`ひろこ`/`田中ひろこ`、
  `美岬`/`遠藤美岬`）で relation スレッドと突合できずコールドスタート値へ落ちており、退屈圧の新規性判定も
  汚染していた（同一人物が「新顔」に見える）。

**発話閾値**
- 絶対値をやめて分位点にした理由: 物理量の定式化を変えても表現が偏らない（絶対値だと定式化を触るたびに
  「言いすぎ／言わなすぎ」の再調整が必要。上の不採用A・Bはどちらも絶対値閾値との噛み合わせで破綻した）。
  表現プールが HIGH / MID / GOOD の3段なので、高圧側を2段に割った（高圧域は上位25%、うち上位10%が強い表現）。
- 平坦ガードが必須な理由: 分位点は分布がどれだけ平坦でも必ず上位10%を作るため、素のままだと毎日どれかの
  圧が何かを言う（60日ずっと 0.44〜0.46 でも 0.46 の日は強い表現が出る）。下限 0.05 の根拠は実測の谷 —
  張り付いている圧の IQR は 0.000〜0.001、動いている圧は 0.118〜0.262。
- **「平坦なら黙る」ではなく「平坦なら絶対値」** — 張り付き先が中庸とは限らないため。中庸に平坦なら
  絶対値でもどの帯にも入らず沈黙する。端に張り付いている圧（毎日会えていて社会圧がゼロ、など）は
  その事実を言えたほうがよい。中間域だけは何も言わない＝沈黙も情報、は絶対値閾値の側が担保する。

**疲労離席の閾値**
- **θ_base を分位点にするのは必須であって好みではない**: 再定式化後のキャラの体調圧は平均0.303・最大0.834。
  絶対値の θ_base=0.75 だと β×engagement を足した実効閾値（engagement=0.5 で 0.85）を一度も超えず、
  疲労離席が機能しなくなる。
- **θ_hard は絶対値のまま**: 相対化すると「その子にとっての限界」になり、いくらでも慣れる＝限界が意志に
  握られる（本項の存在理由が消える）。対数中心化で値が「平常の何倍の負荷か」を表すので、絶対値のまま
  意味を保てる。改訂前は平常運転で体調圧が 0.46 に張り付いていたため、0.95 の校正根拠が存在しなかった。
  θ_hard=0.95 に届く日がまず無いのは仕様どおり — 限界は滅多に来ない。

### 置かない圧・体質の更新経路

- **話題圧は置かない。** 「未共有体験→ユーザに話したい」と方向を焼き込むと世界がユーザ中心になる。
  興味は **WM topic（意味層）＋ intent target=self（経済層）** が担い、「ユーザに話したい」は自分の興味からの
  派生として後から生まれる。
- **概日圧も置かない。** キャラは「寝る」を選べない（夜バッチは無条件に走る）ため出口のない欲求になる。
  時間帯は世界物理（応答可能性ゲート）へ。
- **体質の本人更新経路は作らない。** なりゆきの閾値（意志）は毎晩のChronicleで自己更新できるが、
  圧力係数（体質）を意志で書き換えられると「圧力は物理」が崩れる（非制御性）。

### 意図

- **意図圧から源圧を外した（2026-08-27）**。v1 の式は `意図圧 = age_term × src_term`
  （`age_term = 0.3+0.7×min(経過日/14,1)`、`src_term = 0.4+0.6×源圧`）で、源圧を掛ける根拠は当初の設計書に
  記載がなく実装時の暫定だった。
  - 破綻: `age_term` の上限が 1.0 なので意図圧は `src_term` を超えられず、`src_term の下限(0.4) < 閾値(0.7)`
    の間、源圧が低い意図は経過日数をいくら積んでも行動権にも不満化にも到達できない。3圧相対化で源圧の
    定常値が 0 近傍へ移り実害化した — キャラの active 6件が全て `source_kind=social`・社会圧 0.0 の下で
    意図圧上限 0.40、fulfilled 4件（最終 08-19）に対し expired 16件。
  - 設計上の誤り: 因果が逆だった。「もわと平常どおり会えているからこそ溜まった話したいこと」が、「会えていて
    社会圧が低いから」という理由で潰される。社会圧は「**誰でもいいから**話したい」（非特異的。中身は手近な
    意図・WM から選ぶ）、意図圧は「**これを**話したい」（特異的。意図そのものが中身）で、両者は独立した
    発火源として OR で結合されるべきだった。§4.1 の「圧力どうしの結合は退屈圧×体調圧が唯一の例外」に
    対し、ここだけ無自覚に結合していた。
  - 数値: 閾値 0.7 据え置きで 8.0日で発火。旧実装で源圧が最大（1.0）だったときの発火日数と同じ。
  - 副作用: 乗算は結果的に社会圧を行動権へ届ける唯一の配線でもあったため、社会圧の行動出口が無くなった
    （→ 制約・将来枠「社会圧の独立発火」）。
- **終端候補の種別を機械が決めるのをやめた（2026-08-27）** — 意図圧が経過日数のみになって低圧／高圧に
  よる「失効候補・不満化候補」の区別が成立しなくなったのが直接の理由。種別の判定を本人へ返すほうが
  「機械は候補を挙げ、本人が裁く」の原則に対して純度が高い。
- **一区切り（settled）を足した（2026-09-21）** — 源圧を外した結果、意図圧に減衰源が一本も残らず、3圧と
  比べて非対称だった。実害: 意図 `fb8891ee`（もわの癖をもう少し突いて反応を見たい）が 09-08 に生まれ、
  09-17・09-20・09-21 と3回 push されても active のまま、同じ話題で繰り返し話しかけていた。active 在庫は
  09-01 の 3件から 09-21 の 21件へ膨らんだ。欠けていたのは「決着のグラデーション」（「まだ納得していないが
  今は落ち着いた」の語彙）で、帰還の問いも二値だったため迷えば必ず保持側へ倒れた。終端を増やすのでなく
  遷移イベントを足すことで、「圧力は保存しない」「`status` が唯一の可変状態」を守る。
  - 不採用: 「満足度を本人に%で申告させる」案（`intents` に満足度カラム）— §4.1「圧力は保存しない」、
    §4.3「`status` が唯一の可変状態」、§4.2「数値を直接聞かず決定論写像」、§4 冒頭「過機械化しない」の
    4原則と衝突する。settled は同じ効果を封筒1本で得られる。「意図起点の会話の直後に本人へ問う」フックの
    位置づけ自体は正しく、帰還が既にその位置に居る（問いを二値から三値へ広げた）。
- **1on1 本文タグの受け口が要る理由** — push 直後の帰還はユーザがまだメッセージを読んでいない時点で走る
  ため、「反応を見たい」意図の決着はそこに無い。決着は実際に反応が起きた1on1 の中にしかない。行動権は
  2時間格子・実行上限3回/日で動くため、同じ日に同じ意図で2回話しかけることが構造的に起こり得る
  （実測: `7fd0a040` が 09-13 に2回）。
  - ツール化しない理由: 狙いは記憶への副作用ではなく、会話の最中に自分の欲求の決着を言葉にすること自体に
    ある（`anticipator.py` の設計意図に倣う）。MCP ツールを増やさない判断でもある。
- **fulfilled の宣言経路を行動権だけにしない** — v1 では帰還でしか fulfilled にできず、拾い上げの語彙も
  「手放す」しかなかった。「もう果たした」を「手放す」としか言えないのは意味がずれるので選ばれにくく、
  満ちた意図が active のまま滞留して毎ターン動機ブロックに載り続けた（＝同じ話題の反復）。
  なお実測では帰還が主経路（キャラの fulfilled 19件のうち13件が帰還・6件が拾い上げ、2026-09-21 時点）で、
  滞留の主因は回答上限と候補件数にあった。
- **拾い上げの回答上限を入口と出口で分けた（2026-09-21）** — パース側は新規のみ3件に制限し終端・一区切りは
  無制限だったのに、設問文が全操作まとめて「1〜3個まで」と書いていたため、本人は3枠しか使えないと読み、
  選択肢の筆頭が「新しく残したい」なので新規を3件書いた時点で整理枠がゼロになっていた。
- **「なし」だけの新規を捨てる（2026-09-21）** — 捏造遮断の「なければないでいい」に素直に従った返答が
  そのまま意図として登録されていた（キャラの実測で1件混入）。
- **動機ブロックを上位5件に絞った（2026-09-21）** — 不採用（〜2026-09-21 の実装）: active 全件を `limit=100` で
  無条件に載せていた。意図圧が計算されているのにプロンプト層では使われず、キャラの active 21件・説明文だけで
  1,269文字（同時期のユーザ発話の中央値 121文字の10倍）。注釈はユーザメッセージ末尾へ連結されるため、
  user ロールの中で本人の一人称の言葉がユーザの発話を埋め、**発話者の取り違え**を誘発する。圧で絞ることは
  「圧力は『いつ聞くか』だけを決め、意味はキャラが与える」とも整合する。
- **行動権の候補を4件にした（2026-09-21）** — 不採用（〜2026-09-21 の実装）: `_MAX_CANDIDATES = 2`。キャラの実測で
  閾値超えが10件あっても上位2件しか候補に出ず、3位以下は行動権に一度も出ないまま14日へ到達していた
  （「14日 active で残るのは行動権で見送られた／cap で回らなかった意図」という前提が成立していなかった）。
  候補の選び方はそれまで仕様に無く、実装の副作用で決まっていた。

### 行動・ゲート

- **push は新規セッションを立てる** — 既存セッション追記は文脈カーブ事故のもとになるため不採用。
- **日次コストガードを Spontaneous Initiative にした（2026-07-21）** — 修正前は能動配達も同じカウンタを
  消費していたため、キャラ発の接触で始まった会話をユーザが続けると1往復ごとに cap を1消費し、12往復で
  当日の予算が枯渇 → それ以降ユーザが何を送っても配達自体が止まり、返事が来なくなっていた。旧名
  `escrow_delivery_*` は「escrow 配達には掛からない cap を escrow の名で呼ぶのは嘘になる」ためリネーム。
  - 棄却: 行動権 cap（`action_inquiry_daily_cap` / `action_exec_daily_cap`）との統合 — 行動権は問い合わせ／
    実行の2段で別々に絞る設計意図があり、1本化すると「調べもの1回で発話予約が枯れる」干渉が起きる。
    名前は既に受け皿になっているので、将来まとめたくなったら統合できる。
  - 棄却: 会話ウィンドウ（直近のキャラ発話から N 分以内のユーザ発話を OnTime 扱いで同期応答）— キャラ発の
    接触 → ユーザ返信 → 返答 のラリーで返答が escrow 経由で遅れる件の対処案。「同期で返るのは OnTime と
    対面だけ」の変更になるため入れない。遅延は生活カレンダーの正しい挙動として許容する。
- **能動配達に日次コストガードを掛けない** — ユーザ発話への返信＝ユーザ起点のため。
- **疲労離席の退去挨拶を LLM で生成しない** — 発火後は LLM を呼ばないのが終了権の核（会話継続本能に
  終わり方を委ねない）。本人の言葉にしたい場合は `farewell_message.fatigue` に設定する。

### 対象がユーザの research も対人接触に数える（2026-12-11）

行動権の research（調べもの）でも、意図の対象がユーザなら `action.performed` は counterpart="user" で記録され、
社会圧の relief になり、うつつ GM にも「ユーザへの働きかけ」として伝わる。相手のことを考えて何かをしただけでも
満たされることはあるため、これを意図した挙動とする。「対ユーザ接触は push だけ」にそろえる案は採らなかった。

## 制約・将来枠

### 意図的な簡略化（据え置き）
- `envelope_integrity` の突合対象は `inscribed_memories` / `chat_messages` の2テーブルのみ。
- ダイヤルの適用面は `/ui/timeline` のみ（logs / memories 等の旧 UI は全開のまま）。ダイヤルは手動。
- push の未読通知 UI は新規セッション出現のみ（スマホ・PC への到着通知は ntfy で追加済み）。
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
| **無自覚な矛盾ゼロ** — 夜間バッチで本人が「らしくなかった」発話を内省・事後修復。かつての自己参照ループ（reflector）は撤去済みのため、巡回検知→アラーム→修復問い合わせ型の Tier 3 として裁定する | 未実装 |
| **社会圧の独立発火** — 「誰でもいいから話したい」を意図の有無と独立した発火源として行動権へつなぐ（意図圧との OR）。決めること: 閾値（決め打ちせず、相対化後の `meter_snapshots` が溜まってからキャラ自身の分布の分位点で）、発火時の中身の選び方（手近な意図・WM から。`intent_id` を持たない行動になる）、cap との関係（非特異的な話しかけを `action_*_daily_cap` と Spontaneous Initiative のどちらの枠で数えるか）。社会圧の現在の出口は1on1の淡白な一行と予報パネル表示だけ | 未実装 |
| 預かりの能動配達 | 実装済（2026-07-07） |
| digest 実行経路の削除 | 完了（Chronicle へ移行済み・残存コードなし） |

### 未解決の論点
- **うつつのNPCとの関係が育たない**（2026-08-26 発見）: キャラは30日で菊地寛32回・田中ひろこ32回と会っているが、
  記憶にも relation スレッドにも一切残っていない（記憶787件中、NPC名を含むもの0件）。§4.2「関係を育てれば
  席は大きくなり、放置すれば痩せる」の前提が片肺で、社会圧の相手別重みもうつつでの交流を反映できない。
  うつつ側（体験の inscribe 経路）の論点。

### 既知の不整合（2026-12-10 棚卸し・未対応）
詳細は `docs/history/spec_audit_2026-12-10.md` を参照。
- **予報が settled・クールダウンを無視する**: `forecast.py` が `intent_pressure()` に settled 起点を渡さず、
  `_ACTION_COOLDOWN_DAYS` も見ないため、一区切り済み／3日内実行済みの意図でも fires・★が立つ
  （`runner.py` の候補選びと不一致。`action_urge_snapshot` だけは反映済み）。
- **push は接触を二重計上する**: push は `chat.message` と `action.performed`（counterpart="user"）の両方で
  対人接触に数えられる。
- **退席理由・意図本文の中身が引けない**: `fetch_timeline_source_contents` は chat_messages / scenario_turns /
  inscribed_memories / tool_call_events の4表しか引かず、`chat_sessions`（退席）・`intents` の封筒は content が空。
  projector の退席理由分岐に到達せず、`/ui/timeline` に退席理由・意図本文が出ない。
- **Tier 3 のサンプル対象が「当日0時以降」**: 巡回が 05:00 なので 0〜5時の応答しか採点されない
  （意図は直近1日の応答）。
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
