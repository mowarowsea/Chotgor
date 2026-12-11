# なりゆき（Ambience）

> 状態: 稼働中（残: 背景のリアルタイム切替、対面以外の判定軸。下記「制約・将来枠」）
> 最終更新: 2026-12-10（テンプレ整形・棚卸し反映）
> 主なコード: `backend/character_actions/ambience_judge.py`, `backend/services/chat_flow/ambience_flow.py`, `backend/services/gate/fatigue.py`, `backend/providers/jev_client.py`, `frontend/src/App.tsx`, `backend/templates/character_edit.html`
> 関連: [aliveness.md](aliveness.md)（疲労離席・封筒）, [character_resident_rules.md](character_resident_rules.md) §8.3（疲労離席の本人から見た条件）, [ARCHITECTURE.md](ARCHITECTURE.md)

## 概要

1on1 の会話ごとに「場のなりゆき」を外から読み、そこから派生する処理（退席・背景＝場所の切替・疲労離席）を
まとめて扱う機能群。前身は farewell（別れ検出）で、判定器を汎用の「場の観察」へ開き直したもの。
既存の emotions / engagement / should_exit / farewell_type は、なりゆきの**サブケース（別れのなりゆき）**と位置づける。
内部では LLM（または Jev）による判定（judge）と、その出力を消費するコード（設定）を分離する。

## 仕様

### 1. 語彙

| 語 | 指すもの |
|---|---|
| なりゆき / `ambience` | 機能群全体（判定＋設定＋派生処理） |
| judge | ambience 内部の判定モジュール。判定行為・出力を指す |
| 設定（コード） | judge 出力を消費して DB 更新・背景切替・退席処理・疲労チェックを行うコード群 |

**判定行為**は judge、**外形的に観察される機能**は ambience と呼び分ける（「judge が○○を返す」「ambience が背景を切り替える」）。

### 2. 判定軸（judge の出力 `AmbienceReading`）

| フィールド | 型 | 意味 |
|---|---|---|
| `emotions` | `{anger, disgust, boredom, despair}`（各 0.0–1.0） | 感情スコア |
| `engagement` | float（0.0–1.0） | 会話への没入度 |
| `should_exit` | bool | 退席すべきか |
| `farewell_type` | `"negative" \| "positive" \| "neutral" \| null` | 退席の種別 |
| `location_label` | string \| null | 対面モード時のみ、候補ラベルから1つ。未対面・候補なしは null |

- **ちらつき対策**: 「明確に変わったと判断できないなら前回ラベルを返す」を judge へ明示する。
- judge のプロンプトは**実名**で会話を渡す（`{character_name}` とユーザ呼称）。ユーザ呼称は
  `characters.user_label` → `Settings.user_name` → 「相手」の順（`character_query._resolve_user_info`）。
- 対面モード時の追加コンテキスト: 候補ラベル配列（`face_to_face_bg_images` の非空 `label` 群）、前回ラベル
  （セッションの `current_bg_label`）、「明確に変わらないなら前回踏襲」ルール。

### 3. 起動と処理の流れ

- 起点は `services/chat_flow/ambience_flow.py`。1on1 のキャラ発話後に `launch_ambience_tasks` がバックグラウンドで起動する。
- `AmbienceJudge.detect()` は判定だけを行い（スキップ判定・値の検証・縮退・`AmbienceReading` の組み立て）、DB 保存や
  画像切替はしない。次のいずれかで判定自体をスキップする: `farewell_config` が無い／`farewell_config.thresholds` が空／
  `judge_preset_id` が無い／会話が無い。
- `run_ambience_detection`（設定側）の責務:
  - 退席処理: セッションの `exited_chars` に追記、疎遠化カウンタ、タイムライン封筒 `chat.farewell`（理由・種別を payload に凍結）
  - 対面中の `location_label` を `chat_sessions.current_bg_label` へ反映（前回と違うときだけ更新）
  - 疲労離席チェック `gate.check_fatigue_leave`（判定結果の engagement を使う）。judge 未設定でも
    `farewell_config.fatigue` があれば疲労離席だけは動かす
  - 判定結果の封筒への添付
- **疲労離席の基礎閾値 θ_base** は「明示設定（`fatigue.theta_base`）> 本人の体調圧分布の p75 > `_DEFAULT_THETA_BASE`（= 0.75）」。
  発火式・本人から見た条件は [aliveness.md](aliveness.md) と [character_resident_rules.md](character_resident_rules.md) §8.3 が正本。

### 4. 背景（場所）の切替

- キャラ設定 `characters.face_to_face_bg_images`（JSON、`[{label, image}]` 配列）に複数の背景画像＋ラベルを任意登録できる
  （例: 「キャラの部屋」「もわの部屋」）。キャラ編集の背景欄には「ラベルは場所が識別できる名前にします（例: キャラの部屋、
  もわの部屋）」のヒントを出す。
- `chat_sessions.current_bg_label`（Text, NULL 可）: 対面中の最後の判定ラベル。
- フロントは `App.tsx` が `current_bg_label` を受け取り、キャラ設定の `face_to_face_bg_images` から対応画像を解決して
  背景に当てる。**対面モード時のみ**背景を表示し、テキストモードでは出さない。
- 反映は**次ターンから**（案B）: judge はキャラ発話後のバックグラウンドで走るので、応答完了（done）後の
  セッション再取得（`session_to_dict` が `current_bg_label` を返す）に相乗りする。切替は1ターン遅れになる。
- 対面中の場所は本人にも返す: ターン注釈 `{block_place}`（`request_builder._build_place_block`）。

| 状況 | 挙動 |
|---|---|
| judge が候補外ラベルを返した | 前回ラベル踏襲 |
| 前回もラベルなし＋初回マッチせず | 背景なし（空） |
| 対面モード OFF | `location_label` 判定はスキップ・背景表示なし |
| 候補ラベル未登録（画像0枚） | `location_label` = null 固定・背景なし |
| judge 呼び出し失敗 | 前回ラベル維持 |
| **ラベル運用なし**（画像はあるが非空ラベルが1つもない。旧単数画像の移行直後 `label=""` など） | judge の場所判定はスキップ（空ラベルは候補に含めない）。表示は**先頭画像を常時表示**（移行による背景消失の回帰を防ぐ） |

### 5. judge エンジン（LLM / Jev）

- `characters.judge_preset_id` で選ぶ。通常は LLM プリセット ID。予約値 **`__jev__`**（`ambience_judge.JEV_JUDGE_PRESET_ID`）を
  入れると TypeSafe Jev（`providers/jev_client.py`。文章を生成せず型付き質問に確率で答える判定専用モデル）を使う。
  キャラ編集の judge モデル選択肢に「Jev (TypeSafe)」が1件足されるだけで、プリセット表には登録しない。
  API キーは Settings の `jev_api_key`、無ければ環境変数 `JEV_API_KEY`。モデルは `jev-latest` 固定。
- `ambience_judge.JudgeEngine`（`LlmJudgeEngine` / `JevJudgeEngine`）が両者を同じ口に揃える。
  `resolve_judge_engine(sqlite, judge_preset_id, settings)` がエンジンを返し、`engine.read(JudgeInput)` は LLM judge の JSON と
  同じ形の dict を返す。問い方の差はエンジン内に閉じ、`AmbienceJudge.detect()` はエンジンを区別しない。
- **Jev の質問型**: 判定の意味・文言は LLM judge に揃え、変えるのは Jev の型に載せるための技術的制約がある部分だけ
  （Jev には「0〜1 の連続値」「真偽」を直接返す型が無い）。1リクエストで全軸を問う。`state` は人物設定（先頭
  `_JEV_CONTEXT_MAX_CHARS`（= 4000）字）＋閾値＋会話（末尾 `_JEV_CONVERSATION_MAX_CHARS`（= 20000）字）で、32k トークン上限に収める。

  | 軸 | 型 | 変換 |
  |---|---|---|
  | `emotions.*` | score（5段階＝EMOTION_RUBRIC の 0/.25/.5/.75/1.0 の文言そのまま） | `score / 4`（段階確率の加重平均なので中間値も出る）。「閾値超えなら閾値以上」の指示も LLM 版どおり渡す |
  | `engagement` | score（3段階＝LLM 版の 0.0/0.5/1.0 の文言） | `score / 2` |
  | `should_exit` | noul | `_JEV_EXIT_PROB`（= 0.5）以上で true |
  | `farewell_type` | choice（negative/positive/neutral） | そのまま |
  | `location_label` | choice（候補ラベル） | そのまま。「明確に変わらない限り前回」は質問文で渡す |

  Jev の出力は LLM 版と同じ dict 形へ詰め替え、以降の検証・縮退（候補外→前回踏襲 等）は共通。
- **ログ**: 両エンジンとも下層（`BaseLLMProvider._log_request/_log_response` ／ `JevClient.decide`）が
  `logger.log_provider_request/response(preset_name, ...)` で同じ形式に残す。logs 画面ではどちらも `ambience` の
  サブ行として並び、preset 欄が LLM プリセット名か `Jev` になる。

## 設計判断と棄却案

### 命名
- 採用「なりゆき」/ `ambience`: キャラと相談して決定。うつつ（現）・めぐり（巡り）と語感が揃い、「会話のなりゆき」
  「場のなりゆき」と汎用性がある。英語 `ambience` は「場の空気・雰囲気」で機能の抽象コンセプトに合う。

| 棄却した命名案 | 理由 |
|---|---|
| `flow` | 既存 `backend/services/chat_flow/` と語彙衝突 |
| 見立て / 設え / 気配 / 眼差し / 潮目 | 「なりゆき」のほうがキャラの語感に合う（本人相談で決定） |
| `scene` / `observer` / `situation` | 世界観系（和語）で揃えたほうが Chotgor 思想に合う |
| `judge` のまま出力軸だけ拡張 | 概念を再定義する機会なので新語で刷新。judge は ambience 内部の一機能として残す |

### 匿名化の廃止（実名化）
旧仕様は会話を `UserA` / `UserB` に匿名化し「どちらがキャラか分からせない」設計だった。実名化した根拠:
- 現代の LLM は文体パターンでキャラ側のターンを見抜くので、匿名化の防御効果は元々限定的
- 実名にすると**両者ともキャラクター**として扱われ、中立性は保たれる
- 「キャラの部屋」のような**キャラ固有ラベル**を候補としてそのまま渡せる（変換層不要）
- キャラ設定が濃い前提が守られていれば露呈のリスクは実質ゼロ

| 棄却した匿名化対応案 | 理由 |
|---|---|
| 匿名化を維持し、ラベルを内部変換（「UserAの部屋」等） | 変換層のコストとラベル空間の縛りに見合わない |
| 場所判定用の別 judge を立てる（2本立て） | LLM 呼び出しコストが2倍。単一 judge の軸拡張で足りる |
| 対面時だけ匿名化を崩す（モード分岐） | 実装が複雑化。全面実名化のほうが素直 |

### 構成・データ
| 棄却した案 | 理由 |
|---|---|
| 場所ラベルを軸分解（場所＋表情＋ポーズを別軸） | 早すぎる抽象化（YAGNI）。1ラベル方式で始め、爆発したらリファクタ。将来の「キャラの部屋（怒）」等の表情バリエも、画像とラベルを増やすだけで同じ機構に載る |
| 場所主（俺の家／キャラの家）を対面起動元メタデータから決定 | ラベル方式のほうが画像追加が単純で、細分化にも同じ機構で対応できる |
| 判定と設定を同一モジュールに置く | 責務分離することでモデル差し替え・テストが容易になる |

### フロントへの反映方式
- **案B（採用）**: 次のリクエスト時にセッション状態から再取得。遅延はあるが実装が単純で、judge がキャラ発話後に
  走る以上「次ターン開始時」の切替でも自然。
- 案A（不採用・将来枠）: SSE に `bg_label_changed` イベントを流してリアルタイム切替。リアルタイム性が欲しくなったら拡張する。

### Jev（2026-10-06）
judge は場の観察であってキャラ本人の声ではないため、判定専用モデルを選べるようにした。LLM judge は残し、キャラごとに切り替える。

| 棄却した案 | 理由 |
|---|---|
| Jev を `PROVIDER_REGISTRY` に通常プロバイダーとして登録しプリセットを作らせる | プリセット一覧はチャット・シナリオ・記憶画面・OpenAI 互換 `/v1/models` 等で共有され、文章を返せない Jev が会話モデルの選択肢に混ざる。除外フィルタを各所に足すより予約値1つの方が改修が局所 |
| emotions を noul（yes/no 確率）で問う | 確率は「感じているか」の確からしさであって強度ではなく、閾値（強度の尺度）と比較できない。ルーブリック段階の score にした |
| should_exit を「emotions のどれかが閾値超え」でコード判定 | positive/neutral の離席（満足・自然な区切り）を拾えない。LLM 版と同じく judge に問う |
| 場所ラベルを「最上位確率 0.6 以上のときだけ切替」とコードのしきい値で持つ | ちらつきを実測しておらず動機が無い。技術的制約以外で LLM 版との挙動差を作らない原則に反する。ちらつきが観測されたら再検討 |
| should_exit の noul に true/false の基準文（criteria）を独自に足す | LLM 版の問いに無い判断基準を judge へ持ち込むことになる |
| LLM judge を廃止して Jev に一本化 | Jev は新規登録停止中（2026-09-22〜）でサービス継続性が読めない。LLM 版へ戻せる経路を残す |

## 制約・将来枠

- 背景の切替は1ターン遅れ（案B）。リアルタイム切替（案A）は未実装。
- ラベルは利用者の自由記述。判定精度のためにはラベル間で意味が排他的な方が望ましいが、UI はヒントを出すだけで強制しない。
- 対面時以外の判定軸（「場の空気」「立ち絵ステート」など）は未実装。追加するときは、同じ judge に軸を足すのか別 judge を
  立てるのかの方針を本書に追記する。

### 既知の不整合（2026-12-10 棚卸し・未対応）
詳細は `docs/history/spec_audit_2026-12-10.md` を参照。

- **A-14** 意図した仕様は「`current_bg_label` は対面外は null・対面 OFF でリセット（参照しない）」だが、実装はリセットせず
  値が残る（テスト `test_wm_time_anchoring.py` も「残る」前提）。次の対面の初ターンで前回の場所が `{block_place}` として本人に伝わる
- **A-5** 場所判定は `farewell_config.thresholds` が無いと走らない（judge 全体がスキップされるため）。ラベル付き背景を登録しても
  閾値未設定のキャラでは `current_bg_label` が付かず背景が出ない。この条件は UI のヘルプにも無い
- ラベルが空白だけのときの扱いがフロント（ラベル運用ありの判定）と judge（候補からの除外）で揃っていない（軽微）

## 変更履歴

- 2026-07-19 farewell → ambience の移行（手順1〜5）を実装:
  1. リネーム（`farewell_detector.py` → `ambience_judge.py`、`FarewellDetector` → `AmbienceJudge`、`FarewellResult` →
     `AmbienceReading`、`farewell_flow.py` → `ambience_flow.py`。機能は不変。`d41ec35`）
  2. judge プロンプトの実名化（`70d6937`）
  3. 背景画像の複数化（`face_to_face_bg_image`（base64 単数）→ `face_to_face_bg_images`（JSON 配列）。既存1枚は空ラベルの1件へ自動移行）
  4. `location_label` 判定と `chat_sessions.current_bg_label` 列の追加（`93aad7e`）
  5. フロント連動（案B）
- 2026-07-19 以降 キャラ編集にラベル命名のヒント（「場所が識別できる名前にします」）を追加（旧オープン論点を解決）
- 2026-08-30 対面中の場所を本人へ返すターン注釈 `{block_place}`（WM・意図の時制アンカリングの一部）
- 2026-10-06 judge エンジンとして TypeSafe Jev を追加し、`JudgeEngine` ラッパで LLM と同じ口に揃えた。Jev の判定も
  logs 画面に残るようにした（以前は何も残さず、判定が走ったか判別できなかった。`3ce8f91` ほか）
- 2026-12-10 テンプレ整形。オープン論点を本文（案B・命名ヒント）と制約・将来枠へ振り分け、撤去済みファイル
  （`farewell_detector.py` / `farewell_flow.py` / `face_to_face_bg_image`）を指していた参照節を変更履歴へ畳んだ。
  背景画像の解決箇所を `ChatView.tsx` から `App.tsx` に訂正
