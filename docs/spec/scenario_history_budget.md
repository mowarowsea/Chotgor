# シナリオの GM へ渡す履歴窓・あらすじ上限（Scenario history budget）

> 状態: 稼働中
> 最終更新: 2026-12-10（テンプレ整形・棚卸し反映）
> 主なコード: `backend/services/scenario_chat/context.py`（`resolve_history_limits` / `group_responses` / `slice_history` / `format_history_for_gm`）, `backend/services/scenario_chat/synopsis.py`（`SYNOPSIS_TO_HISTORY_RATIO` / あらすじ上限の算出）, `backend/services/scenario_chat/auto_synopsis.py`, `backend/services/scenario_chat/engine.py`, `backend/templates/model_presets.html`
> 関連: [scenario_chat.md](scenario_chat.md)（あらすじの作り方・UI）, [usual_days.md](usual_days.md), [history_windowing.md](history_windowing.md)（画面側の履歴ウィンドウ。こちらは GM プロンプト側）

## 概要

GM は毎レスポンス、直近の生ログ（`slice_history`）とあらすじ（`synopsis_auto` ＋ ユーザの補足メモ
`synopsis_manual`）を受け取る。長いセッションでも過去を取りこぼさないよう、生ログ窓を
「レスポンス単位」で数え、文字数の予算を GM プリセットのコンテキスト長から生ログとあらすじへ
振り分ける。通常シナリオとうつつで共通。

## 仕様

### 1. 生ログ窓 — レスポンス数上限 AND 文字数上限

- **レスポンス** ＝ 1 回の LLM 呼び出しで生まれたバブル群。`raw_response` が同じで連続する行を 1 レスポンスに束ねる
  （`context.group_responses`）。`raw_response` が NULL の行（ユーザ発話・intro・PC 発話）は 1 行で 1 レスポンス
- `slice_history` は直近側からレスポンス単位で詰め、**レスポンスの途中で窓が切れない**。レスポンス数上限と
  文字数上限の AND（先に届いた方が利く）。**直近 1 レスポンスだけは文字数上限を超えていても入れる**（何も渡らない事態を避ける）
- 整形は `format_history_for_gm`: `@名前:` の次の行から本文、ターン間は空行区切り（GM の出力規則・パーサと同じ `@名前:` 規約に揃える）
- 空送信（`auto_advance`）で末尾が GM 以外の発話なら、その発話は窓から抜いて「今回のリクエスト本文」として渡す（→ [scenario_chat.md](scenario_chat.md)）

### 2. 上限の解決（`context.resolve_history_limits`）

| 上限 | 解決順 |
|---|---|
| レスポンス数 | `scenarios.history_max_turns` → 設定 `scenario_chat_default_history_max_turns` → `DEFAULT_HISTORY_MAX_TURNS`（= 100） |
| 生ログ文字数 | GM プリセットの `context_window_tokens` × `HISTORY_SHARE_OF_CONTEXT`（= 1/2）× `RAW_LOG_SHARE`（= 6/10）→ 設定 `scenario_chat_default_history_max_chars` → `DEFAULT_HISTORY_MAX_CHARS`（= 80000） |

- 列名 `history_max_turns` は据え置き、意味はレスポンス数。シナリオ編集画面（うつつはキャラ編集のうつつ欄）で設定する
- `llm_model_presets.context_window_tokens`（NULL 可）はモデルプリセット画面で設定する。モデル本来の最大値でなく
  「このプリセットで使ってよい長さ」として入れてよい（コスト調整のノブ）
- 振り分け: 履歴に使う総量 ＝ コンテキスト長 × 1/2（残りはシステムプロンプト・シナリオ本文・出力・思考の余白）。
  総量を**生ログ 6：あらすじ 4** に割る。日本語は 1 トークン ≒ 1 文字と見なしてトークン数をそのまま文字数に読み替える（概算）。
  例: 200,000 トークン → 総量 100,000 字 → 生ログ 60,000 字・あらすじ 40,000 字
- 基準は**セッションの GM プリセット**（`scenario_sessions.gm_preset_id`）。同じシナリオでもモデルごとに読める量が変わる。
  うつつは `ensure_usual_session` が記録した GM プリセット。あらすじ蒸留に別プリセット（`synopsis_preset_id`）を使っていても
  基準は GM プリセット（あらすじを読むのは GM のため）

### 3. あらすじ上限 ＝ 生ログ上限 × 4/6（ラチェット付き）

- `synopsis_cap = max(生ログ上限 × SYNOPSIS_TO_HISTORY_RATIO, 既存あらすじの長さ)`（`SYNOPSIS_TO_HISTORY_RATIO`（= 4/6））
- 蒸留プロンプトは「最大 N 字を超えない」とだけ示し、目標値（「〜字前後」）は置かない
- **圧縮は上限に収めるための手段であって目的ではない**。上限に余裕があるうちは台詞・固有名詞・やりとりの経緯を省略・要約せず
  具体的に残し、足りなくなったら古い経緯から順に畳む（そのときの省略・要約は歓迎）
- **ラチェット** — 小さい窓のモデルへ切り替えても、既存あらすじの長さを下回る上限にはしない。あらすじは上書き保存で前世代を
  残さないため、上限を縮めた蒸留は不可逆に情報を失う（大きいモデルへ戻しても復元できない）
  - 代償: 一度広がった上限は自動では戻らない。縮めたいときはユーザが UI であらすじを手で削る
  - モデルが上限をわずかに超過すると、次回上限がその分だけ広がる（漂流）。許容する

### 4. 蒸留の閾値と進捗

前回蒸留以降のレスポンス数・文字数を、上の生ログ上限 × `SYNOPSIS_AUTO_TRIGGER_RATIO`（= 0.5）と比べる。
うつつはこれでシーン完走ごとに自動蒸留し、通常シナリオは同じ数字を進捗（`synopsis_progress`）として画面に出して
ユーザに作成を促す（自動では蒸留しない。→ [scenario_chat.md](scenario_chat.md)）。進捗バーの「レスポンス」も同じ単位で数える。

## 制約・将来枠

- 1 トークン ≒ 1 文字は概算。モデルやプロンプトの言語によってはずれる
- 生ログを蒸留境界で切り落としてキャッシュを効かせる案は未実装（上記「見送り」）

### 既知の不整合（2026-12-10 棚卸し・未対応）

詳細は `docs/history/spec_audit_2026-12-10.md` を参照。

- **「レスポンス」の単位がフロントとずれる** — GM 窓（`group_responses`）は `raw_response` が NULL の行を 1 行ずつ数えるが、
  フロントのレスポンスグループと `response_rewrite` のグループ判定は「ユーザ以外で `raw_response`（指紋）が同じ連続行」をまとめる
  ので、PC → PC の連続や複数行の intro は画面では 1 レスポンス、GM 窓では複数レスポンスになる。PC ターンは `raw_response` を
  持たない（`loop_strategies.ScenarioTurnExecutor._run_pc`）。PC に `raw_response` を持たせるか、本書の「同じ単位」を改めるか判断が要る
- **既定値の設定キーが設定画面に無い** — `scenario_chat_default_history_max_turns` / `scenario_chat_default_history_max_chars` は
  設定 UI に項目が無く、実質 `DEFAULT_HISTORY_MAX_TURNS` / `DEFAULT_HISTORY_MAX_CHARS` で決まる。`context.py` のコメント
  「settings UI で上書き可能」とシナリオ編集画面のヘルプ「空欄なら設定の既定値」が実態と合わない

## 変更履歴

- 2026-10-15 履歴上限をレスポンス単位で数える・あらすじ上限を生ログ上限 × 4/6（ラチェット付き）・蒸留プロンプトから目標値と無条件の圧縮指示を外す。同日中に、プリセットへ持たせた生ログ文字数 `history_budget_chars` を `context_window_tokens` へ置き換え（旧列は DROP、値は未設定で移行なし）、`scenarios.history_max_chars` を DROP してシナリオ編集・うつつ欄の入力を撤去（`8fc424c`）。`history_max_turns` の既存値は全シナリオ NULL（既定 100）だったので読み替え不要
- 2026-12-10 テンプレ整形。GM へは `synopsis_manual` も渡すこと・直近 1 レスポンスは文字数上限を超えても入れることを明記
