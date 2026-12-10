# シナリオチャット（Scenario Chat）

> 状態: 稼働中
> 最終更新: 2026-12-10（テンプレ整形・棚卸し反映。基本仕様を新規に書き起こし）
> 主なコード: `backend/services/scenario_chat/`（`service.py` / `loop_strategies.py` / `engine.py` / `mention.py` / `prompt_builder.py` / `auto_synopsis.py` / `turns.py`）, `backend/api/scenario_chat/`, `backend/api/ui/scenarios.py`, `frontend/src/hooks/useScenarioChat.ts`, `frontend/src/components/ScenarioChatView/`, `frontend/src/components/NewSessionPicker.tsx`
> 関連: [ARCHITECTURE.md](ARCHITECTURE.md)（シナリオチャット節: タグ二層・スケッチ・タグ除去順・ターンの明け渡し）, [scenario_turn_variants.md](scenario_turn_variants.md), [history_windowing.md](history_windowing.md), [scenario_history_budget.md](scenario_history_budget.md), [usual_days.md](usual_days.md), [character_resident_rules.md](character_resident_rules.md)

## 概要

GM（語り手）・NPC・PC（プレイヤーキャラクター）が `@名前:` 記法で発話を重ねていく
物語セッション。ユーザはシナリオの PC 枠の 1 つを演じ、ほかの PC 枠を Chotgor の
キャラクターに演じてもらうこともできる（TRPG モード）。GM と NPC は人格を持たない
舞台装置で、キャラクターが PC として参加するときだけ、1on1 と同等のシステムプロンプト
（想起・WM・ツール）でキャラクター本人に話しかける。

データは 2 層。**シナリオテンプレート**（`scenarios` ＋ `scenario_npcs`）が世界と配役の
定義で、そこから起動した**プレイセッション**（`scenario_sessions` ＋ `scenario_turns`）が
1 回ぶんの遊びの記録になる。同じテンプレートから何本でもセッションを起動できる。

## 仕様

### 用語 — ターンとレスポンス

- **ターン** — `@話者:` ブロック 1 つ。`scenario_turns` の 1 行
- **レスポンス** — LLM 1 回の呼び出しで生まれたターン群（GM 1 回・PC 1 回をそれぞれ 1 と数える）。
  GM の 1 レスポンスは `raw_response` を共有する複数ターン（Narrator・NPC…）に割れる

両者は別の軸で、上限や数え方はどちらで数えるかを明示する（`service.py` の
`_MAX_RESPONSES_PER_USER_TURN` 付近の注記）。

### シナリオテンプレート

| 項目 | 意味 |
|---|---|
| `title` | 一覧・セッション名の既定値 |
| `scenario` | 世界観・場所・空気感・語り口など自由記述。GM プロンプトの `{scenario}` に入る |
| `intro` | 導入部（`@名前:` 記法）。セッション起動時に固定ターンとして先頭に保存する（下記） |
| `custom_system_prompt` | GM システムプロンプトの全文差し替え。空なら既定テンプレートを使う（下記） |
| `banner_data` | バナー画像（base64 data URI）。一覧・編集画面の見栄え用で、プロンプトには載らない |
| `pc_slots` | PC 枠の定義 `[{slot_id, name, description, image_data?}]`。ユーザが演じる枠もこの 1 枠として表す。`image_data` は表示専用アバター（プロンプトに載らない） |
| `dice_pool_spec` | ダイスプール仕様 `{"d6": 10, "d100": 5}` 等。TRPG モードでのみ使う（下記） |
| `history_max_turns` | GM へ渡す生ログの**レスポンス数**上限。空なら既定（→ [scenario_history_budget.md](scenario_history_budget.md)） |

- 作成・編集は管理 UI（`/ui/scenarios`、`backend/api/ui/scenarios.py`・`scenario_edit.html`）と
  REST（`/api/scenario_chat/scenarios`）の 2 経路。管理 UI の編集フォームは楽観ロック
  （`scenario_fingerprint`）で端末間の先祖返りを防ぐ。バナーは管理 UI でだけ登録できる
- **複製** — `POST /ui/scenarios/{id}/duplicate` がテンプレート定義（本文・GM プロンプト・PC 枠・
  ダイス・バナー）と NPC を 1 トランザクションで写し、`「<元タイトル>（コピー）」` の編集画面へ
  遷移する（`scenario_store.duplicate_scenario`）。セッション・ターンは複製しない。
  `custom_system_prompt` は元の値をそのまま写す（空なら空のまま）。モデルごとにプロンプトを
  微調整した派生版を作る用途。うつつ専用シナリオは「1 キャラ 1 世界」なので複製できない
- **削除** — テンプレートを消すと、紐づく NPC・セッション・ターンも一括で消える
  （`scenario_store.delete_scenario`）。テンプレートの編集はプレイ中のセッションに影響しない
  （intro は起動時に展開済み、それ以外は毎レスポンス読み直す）

**値タグ** — シナリオ本文・intro・PC 枠／NPC の description では `{user_alias}` /
`{pc_name[1]}` / `{npc_name[1]}` などの値タグが使える。タグの二層構造と展開規則は
ARCHITECTURE.md のシナリオチャット節が正本。

### intro（導入部）

`turns.seed_intro_turns` がセッション起動の直後に 1 度だけ intro を値タグ展開し、
`turns.parse_intro_to_turns` でターン列にして保存する。

- 行頭 `@名前:` でブロックを区切る。先頭の `@` なし地の文は Narrator に吸収する。本文が空のブロックは捨てる
- 話者の解決: ユーザ PC 名 → `user`、`Narrator`（大小無視）→ `narrator`、登録済み NPC 名 → `npc`、
  それ以外 → 未登録の NPC（ephemeral NPC）
- intro のターンは `raw_response` も `generation_id` も持たない（枝の外）
- 展開後の本文がターンとして残るので、あとから枠名を変えても既存セッションの導入部は変わらない

### NPC

| 項目 | 意味 |
|---|---|
| `name` | `@タグ` に使う名前。**同一シナリオ内で一意**（DB の一意制約・API と管理 UI の両方で 400／無視） |
| `description` | 人物像・口調・話し方を自由記述。GM プロンプトの `{npc_details}` に入る |
| `image_data` | アバター（base64 data URI）。バブルのアバターと NPC 詳細ダイアログに使う |
| `bubble_color` | バブルの配色スロット（0〜9）。NULL は名前ハッシュで自動。管理 UI でだけ設定できる |
| `promoted_character_id` | NPC を常駐キャラクターへ昇格させる将来枠の予約列。**現在は常に NULL**（使う処理は無い） |

- CRUD は `POST/PATCH/DELETE /api/scenario_chat/scenarios/{sid}/npcs[/{nid}]` と管理 UI
- NPC を消しても過去の発話は残る（`speaker_name` は保存時点のスナップショット）
- GM は登録していない名前でも `@名前:` で喋らせてよい（ephemeral NPC）。画面ではアバター無しの
  NPC として出る。登録済み NPC だけアバターのクリックで詳細ダイアログが開く

### エンジン種別（`scenario_sessions.engine_type`）

| 値 | 呼び名 | 振る舞い |
|---|---|---|
| `ensemble` | 通常 | GM のみ。ユーザの 1 発話に GM が 1 レスポンス返してユーザ入力待ちへ戻る。ユーザ PC は `pc_slots` の先頭枠（起動時に `player_type="user"` を自動で割り当てる） |
| `ensemble_pc` | TRPG モード | GM ＋ PC 配役。発話末尾のメンションで次の話者を決めながら GM↔PC を連鎖させる（下記「ルーティング」） |
| `usual_days` | うつつ | キャラクターの無人生活シーン。GM↔PC の機構を `ensemble_pc` と共有し、無人ループ制御だけが異なる。→ [usual_days.md](usual_days.md) |

`POST /sessions` で起動できるのは `ensemble` / `ensemble_pc` だけ。`usual_days` のセッションは
`ensure_usual_session` が作り、セッション一覧には出さない（`CHOTGOR_DEBUG=1` のときだけ一覧に含める）。

### プレイセッションの起動

`POST /api/scenario_chat/sessions`（UI は `NewSessionPicker`）。

- `gm_preset_id` と `synopsis_preset_id` は**両方必須**（同じプリセットでもよい）。どちらもセッション単位
- `ensemble_pc` では `pc_assignments` を受け、次を検査する（違反は 400）
  - シナリオに PC 枠が 1 件以上あること・全枠が割り当て済みであること・slot_id の重複が無いこと
  - `player_type` は `user` か `character`。`character` は `character_id` 必須（存在確認する）。
    `preset_id` は任意で、ID でも名前でも受けて ID へ正規化する
  - **名前衝突**: PC 枠名・PC キャラ本名・NPC 名・Narrator の間に重複が無いこと（`mention.detect_name_conflicts`）。
    `@タグ` の宛先が曖昧になるため
- 起動時の `title` は省略するとテンプレートのタイトル
- 起動直後に intro を固定ターンとして保存する

### PC 配役と player_type

`pc_assignments` は `[{slot_id, player_type, character_id?, preset_id?}]`。PC の名前（`@タグ`）は
常にテンプレート側の PC 枠の `name`。

- `player_type="user"` — その枠をユーザが演じる。ユーザの `@タグ` 名はこの枠の名前
  （`serializers.resolve_user_speaker_name`。枠が無ければ「プレイヤー」）
- `player_type="character"` — Chotgor のキャラクターが演じる。プリセットは `preset_id` →
  キャラの `ghost_model` の順に解決する（`service._resolve_pc_preset_id`）。解決できなければその PC の
  レスポンスはエラーで終わる
- PC キャラの応答は `pc_runner.stream_pc_response` が、1on1 と同じシステムプロンプト
  （想起・WM・ツール）に「いま劇中で誰を演じているか（配役名）」を足して呼ぶ。記憶・WM スレッドは
  `origin="interlude"` で保存される（うつつでは `usual`）。キャラクターから見た条件は
  [character_resident_rules.md](character_resident_rules.md)
- GM はどの PC も代弁しない。GM プロンプトの PC 名簿（`{pc_summary}`）は全 PC を同じ扱いで並べ、
  中の人がユーザかキャラクターかを区別しない
- GM が代弁してはならない名前（`suppress_names`）＝ 全 PC 枠名 ＋ PC キャラ本名 ＋ ユーザ PC 名。
  GM がこれらの名前で `@名前:` を書くと、そこでターンの明け渡しになる（下記）

### ルーティング（誰が次に喋るか）

ループは `SceneLoop`（`chat_flow/scene_loop.py`）が回し、`loop_strategies.ScenarioRouter` が次の話者を、
`ScenarioTurnExecutor` が GM／PC の 1 レスポンスを担う。共有状態は `ScenarioLoopState`。

**初動**（`service.run_scenario_turn`）:
- TRPG モードでユーザが発話したとき — 発話末尾の最後のルーティングメンション
  （`mention.find_last_routing_mention`）で決める
  - `@<PC枠名>` / `@<PCキャラ本名>` → その PC（本名は枠名へ正規化）
  - `@ALL` → PC から 1 名を抽選
  - `@GM` / `@Narrator` / `@<NPC名>` / メンション無し → GM
- 通常モード（`ensemble`）は常に GM

**2 回目以降**:
- **GM の後** — 優先順に
  1. GM が `@<PC名>:` を書いてターンを明け渡していれば、その PC（`ScenarioLoopState.yielded_to_name`。
     パーサの `yielded_to` が運ぶ）。指名先がユーザ PC ならループを終えてユーザ入力待ちへ。
     ルーティング候補に居ない名前なら @ALL へ倒す。明け渡しの仕組み（ストリームの打ち切り）は
     ARCHITECTURE.md シナリオチャット節
  2. 通常モード → 終了（ユーザ入力待ち）
  3. GM の生出力の末尾メンション。`pc` / `all` 以外（NPC 名・Narrator・無し）は @ALL へ倒す
     （GM が NPC を呼び合うだけのループを防ぐ）
- **PC の後** — PC 発話末尾のメンションで決める。メンションが無ければユーザ入力待ちで終了
  （うつつだけは GM へ続ける）

**@ALL 抽選**（`mention.pick_at_all_target`）: 直前の話者を除いた PC から一様に 1 名。候補が尽きたら
除外を緩める。選ばれたのがユーザ PC ならループを終えてユーザ入力待ちへ。

**上限** — 1 ユーザターン（1 ストリームリクエスト）あたりのレスポンス数は
`service._MAX_RESPONSES_PER_USER_TURN`（= 10、GM と PC の合計）で打ち切る（無限連鎖の防止）。
うつつは別の上限（[usual_days.md](usual_days.md)）。

**エラー** — GM のプロバイダエラーはそのレスポンスを保存せず、ループを止める。PC のプロバイダエラーは
間を置いて 1 回だけ引き直し（`_PC_PROVIDER_ERROR_ATTEMPTS`（= 2）、`_PC_RETRY_WAIT_SECONDS`（= 2.0 秒））、
それでも駄目ならループを止める。

### ユーザの送り方（auto_advance・宛先・ターンを譲る）

`POST /sessions/{sid}/stream` の本文は `{content, auto_advance, yield_to}`。

- **通常の発話** — ユーザ発話を `speaker_type="user"` のターンとして保存してから GM／PC を回す
- **空送信（`auto_advance=true`）** — 入力欄を空のまま送ると「ユーザは無言で続きを促す」。ユーザターンは
  保存しない。GM へは次の形で渡す（`engine.EnsembleEngine.generate_stream`）:
  - 履歴の末尾がユーザ／PC など**GM 以外の発話**なら、それを「今回のリクエスト本文」へ昇格させ、
    履歴本文からは取り除く（同じ発話を二重に載せない）。GM から見ると、ユーザの発話も PC キャラの発話も
    等しくプレイヤーの入力
  - 末尾が GM の発話なら、「プレイヤーは無言。場面を進めて」の OOC 指示を付ける
- **宛先トグル**（TRPG モード、入力欄の送信ボタン横）— クリックで OFF → キャラクター PC 枠 … → ALL → OFF と
  循環し、ON なら本文の先頭に `@<宛先> ` を付けて送る。送信のたびに OFF へ戻る
- **ターンを譲る**（TRPG モード、入力欄の上のチップ）— キャラクター PC 枠名 / `@ALL`（PC が 2 名以上のとき）/
  `@GM` を押すと、`auto_advance=true` ＋ `yield_to` で送る。初動ルーティングを本文のメンションではなく
  指定先で決める。ユーザ PC・不明な値は GM へ倒す。通常モードでは無視される

### ダイスプール

TRPG モードの GM レスポンスごとに `engine.generate_dice_pool` が乱数列を作り、GM プロンプトの
`{dice_pool}` に「必要なときだけ左から順に使ってください」と添えて渡す。

- 仕様はテンプレートの `dice_pool_spec`（`dN` キー → 本数）。空なら `DEFAULT_DICE_POOL_SPEC`（= `{"d6": 10}`）。
  キーが `d` で始まらない・面数が 2 未満・本数が 0 以下のエントリは捨てる
- GM が振るのではなく、Chotgor が先に振った目を GM が順に消費する形。LLM に乱数を作らせない
- 通常モードとうつつでは渡さない

### GM システムプロンプト

`prompt_builder.build_gm_system_prompt` が組み立てる。

- テンプレートの `custom_system_prompt` が空なら既定テンプレート `DEFAULT_GM_SYSTEM_PROMPT_TEMPLATE` を使う。
  `GET /api/scenario_chat/default-system-prompt-template` が既定テンプレートを返し、編集画面の
  「デフォルトに戻す」が欄へ流し込む
- ブロックタグ（`{scenario}` / `{npcs_summary}` / `{npc_details}` / `{auto_synopsis}` / `{synopsis_manual}` /
  `{previous_anticipation}` / `{history_block}` / `{pc_summary}` / `{dice_pool}` / `{time_context}`）を
  置換する（`_replace_template_tags`）。中身が空になった節の見出しは消す（`_remove_empty_sections`）
- カスタムプロンプトが `{pc_summary}` / `{dice_pool}` / `{time_context}` を含まなくても、値があれば末尾へ補う
  （既存のシナリオを TRPG モードで遊んでも PC 名簿とダイスが必ず届くように）
- `{previous_anticipation}` は直前の GM がレスポンス末尾に書いた `[ANTICIPATE_RESPONSE:...]` の予想
  （末尾ターンの `anticipation` 列）
- 文言は全文をコードに置く。ここには転記しない

### あらすじ

GM へ渡す生ログは直近の窓に限られるので、窓から押し出された過去を**あらすじ**で補う。
GM プロンプトには `synopsis_auto` と `synopsis_manual` の両方を渡す。

| 列（`scenario_sessions`） | 意味 |
|---|---|
| `synopsis_auto` | LLM が蒸留して更新していく主あらすじ。ユーザも UI から自由に直せる（捏造の混入を削るため） |
| `synopsis_manual` | ユーザが手で書く補足メモ。蒸留は**絶対に触らない**。GM への補正指示として働く |
| `synopsis_last_turn_index` | `synopsis_auto` がどの `turn_index` まで蒸留済みか。-1 は未蒸留 |

- **蒸留**（`auto_synopsis.maybe_update_auto_synopsis`）— `synopsis_last_turn_index` より後の新規ターン全体と
  既存の `synopsis_auto` をまとめて**全体を再蒸留**し、境界を新規ターンの最大 `turn_index` へ進める。
  押し出されたターンだけでなく新規ターン全体を対象にするので、あらすじは常に生ログの右端まで届く
  （直近は生ログと二重に持つ）。蒸留には `synopsis_preset_id` を使う。上限文字数とラチェットは
  [scenario_history_budget.md](scenario_history_budget.md)
- **閾値** — 前回蒸留以降のレスポンス数または文字数が、生ログ上限の `SYNOPSIS_AUTO_TRIGGER_RATIO`（= 0.5）に
  達したかで判定する（OR）
- **通常シナリオは自動では蒸留しない**。毎ターンの終わりに `synopsis_progress` イベント
  （`compute_synopsis_progress`: 前回蒸留以降のレスポンス数・文字数とそれぞれの上限）を送り、フロントが
  - 比率（レスポンス側・文字側の高い方）が 50% を超えたら、あらすじ作成モーダルを 1 度自動で開き、
    閉じた後は入力欄の上に「あらすじ未作成（X/Y…）」のバーを出し続ける。80% を超えたらバーを赤にする
  - モーダルで蒸留プリセットを選んで「作成」すると `POST /sessions/{sid}/synopsis/regenerate`
    （`force=True`、閾値を無視）を裏で走らせる。蒸留中もチャットは続けられる。選んだプリセットは
    セッションの `synopsis_preset_id` として記憶する
  - 蒸留に失敗したら 502 で理由を返し、GM ターン失敗と同じ上部エラーバナーに出す。失敗した蒸留は保存しない
- **うつつ**はシーン完走ごとに閾値判定つきで自動蒸留する（→ [usual_days.md](usual_days.md)）
- **手で直す** — `PATCH /sessions/{sid}/synopsis` が `auto` / `manual` を個別に書き換える（セッション設定
  モーダル）。`auto` を空文字にすると `synopsis_last_turn_index` も -1 に戻す（白紙＝最初から蒸留し直す意図。
  境界を残すと新規ターンが永久に空になり作り直せない）。`GET /sessions/{sid}/synopsis` で読む
- **区切り線** — 画面では、蒸留済み境界の直後（最初の未蒸留ターン）の上に区切り線（`SynopsisDivider`）を出す
- 境界と枝の関係（巻き戻し時のクランプ・書き換え時の繰り下げ）は [scenario_turn_variants.md](scenario_turn_variants.md)

### セッション単位のプリセット切替

`PATCH /sessions/{sid}` で `gm_preset_id` / `synopsis_preset_id` をチャット中に変えられる（存在しない ID は 400）。
GM プリセットは画面左上のヘッダーから、あらすじプリセットはあらすじ作成モーダルから変える。
同じテンプレートでもセッションごとに別のモデルで遊べ、GM の生ログ窓の大きさもその GM プリセットの
コンテキスト長で変わる（→ [scenario_history_budget.md](scenario_history_budget.md)）。

### セッションの終了と削除

- **終了** — `POST /sessions/{sid}/end` が `status="ended"` にする（`PATCH` の `status` でも変えられる）。
  終了したセッションでは
  - ストリーム（`/stream`）を 400 で拒む（`run_scenario_turn` も同じ検査を持つ）
  - 画面は入力欄の代わりに「このセッションは終了しています」を出し、ユーザ発話の編集・削除、
    GM バブルの再生成・破棄・書き換え、枝ナビ、ターンを譲るチップを出さない
  - 履歴の閲覧と削除はできる（あらすじの API も拒まない）。終了しても記憶やあらすじには何も起きない
  - 現在のフロントに終了ボタンは無い（API だけがある）
- **削除** — `DELETE /sessions/{sid}` がセッションとそのターンを消す。テンプレートには影響しない

### 履歴の表示と操作

- 枝分かれ（レスポンスガチャ）・再生成・破棄・GM 側レスポンスの手動書き換え・ユーザ発話の編集と削除
  → [scenario_turn_variants.md](scenario_turn_variants.md)
- 履歴のウィンドウ表示・無限スクロール・自動スクロール → [history_windowing.md](history_windowing.md)
- GM へ渡す生ログ窓・あらすじ上限 → [scenario_history_budget.md](scenario_history_budget.md)
- スケッチ（想起記憶・WM・思考）の表示、`[ANTICIPATE_RESPONSE]` / `[SCENE_CLOSE]` の除去順 → ARCHITECTURE.md シナリオチャット節

### `[SCENE_CLOSE]`（シーンの幕引き）

GM が書く幕引きマーカー。表示からは常に剥がし（`scene_close.extract_scene_close`、表記揺れに寛容）、
`raw_response` には残す。**停止条件として効くのはうつつだけ**で、通常・TRPG モードでは何も起きない
（ループはルーティングと上限で終わる）。

うつつでは、主人公 PC がまだ一度も発話していないうちの SCENE_CLOSE を「早すぎる」として抑止し、
次の話者を強制的に @ALL へ倒してシーンを続ける（`ScenarioTurnExecutor._run_gm` が
`scene_close_suppressed` を立て、`ScenarioRouter._next_after_gm` が消費する）。PC が一度でも
話した後の SCENE_CLOSE でシーンを閉じる。詳細は [usual_days.md](usual_days.md)。

### API 一覧（`/api/scenario_chat`）

| メソッド | パス | 内容 |
|---|---|---|
| GET | `/presets` | プリセット一覧（GM・あらすじ・PC のプリセット選択用） |
| GET | `/default-system-prompt-template` | 既定 GM プロンプト |
| POST / GET | `/scenarios` | テンプレート作成・一覧（新しい順） |
| GET / PATCH / DELETE | `/scenarios/{sid}` | 詳細（NPC 込み）・部分更新・削除（NPC・セッション・ターンごと） |
| POST / PATCH / DELETE | `/scenarios/{sid}/npcs[/{nid}]` | NPC 追加・更新・削除 |
| POST / GET | `/sessions` | 起動・一覧 |
| GET / PATCH / DELETE | `/sessions/{sid}` | 詳細（テンプレート・NPC 込み）・更新（title / status / プリセット）・削除 |
| POST | `/sessions/{sid}/end` | 終了 |
| POST | `/sessions/{sid}/stream` | 1 ユーザターンぶんを SSE で返す |
| GET | `/sessions/{sid}/turns` | 本線ターン（`?limit` / `?before_index`。→ [history_windowing.md](history_windowing.md)） |
| POST | `/sessions/{sid}/turns/activate` | 枝の切替（→ [scenario_turn_variants.md](scenario_turn_variants.md)） |
| DELETE | `/sessions/{sid}/turns/from/{turn_id}` | 指定ターン以降の巻き戻し（`?keep_variants`） |
| PUT | `/sessions/{sid}/responses/{turn_id}` | 1 レスポンスの手動書き換え |
| GET / PATCH | `/sessions/{sid}/synopsis` | あらすじの取得・部分更新 |
| POST | `/sessions/{sid}/synopsis/regenerate` | あらすじ作成（強制蒸留） |

SSE のイベント: `user_saved` / `turn_start` / `chunk` / `reasoning` / `turn_end` / PC 系（`pc_done` ほか）/
`error` / `turn_complete`（レスポンス連鎖が終わりユーザ入力待ちへ戻った合図）/ `synopsis_progress` / `done`。
ストリームは独立タスクで走り、クライアントが切断しても保存まで完走する（→ [sse_disconnect_resilience.md](sse_disconnect_resilience.md)）。

## 設計判断と棄却案

- **テンプレートとセッションの 2 層** — 世界の定義（NPC・PC 枠）を何度でも遊び直せるようにする。
  GM・あらすじのプリセットをテンプレートでなくセッションに持たせるのは、同じシナリオをモデルを変えて
  遊び比べるため
- **ユーザ PC も PC 枠の 1 つ** — 旧設計はテンプレートにユーザの呼び名（`user_alias`）を別に持っていたが、
  PC 枠と二重管理になるため廃止し、ユーザ PC を `pc_slots` の 1 枠 ＋ `player_type="user"` の割り当てに一本化した。
  GM プロンプトはユーザとキャラクターの PC を同じ名簿で扱い、中の人を開示しない
- **ルーティングを発話末尾のメンションで決める** — GM／PC 自身が「次に誰へ振るか」を書く TRPG の自然な
  作法に乗る。GM が NPC だけを呼び続けると PC の出番が来ないので、GM の後の PC 以外は @ALL へ倒す
- **@ALL は直前の話者を除いて抽選** — 同じ PC ばかりが応えるのを避ける
- **ダイスは Chotgor が先に振る** — LLM に乱数を作らせると偏る・都合よく振る。振った目を左から順に
  使わせることで、結果を GM の裁量から外す
- **通常シナリオのあらすじはユーザが作る** — 蒸留は LLM 呼び出しでレートリミットを食うので、ユーザが
  タイミングとプリセットを選ぶ。以前はターン開始前に同期で蒸留していたが、待たされるので裏で走らせる
  非ブロッキングに変えた
- **`synopsis_manual` を蒸留が触らない** — ユーザの補正指示が要約で薄まらないように

## 制約・将来枠

- `promoted_character_id`（NPC のキャラクター昇格）は予約列だけで未実装
- 終了（`ended`）はストリームと操作を止めるだけで、フロントに終了ボタンは無い。`PATCH` の `status` で
  `active` に戻せる
- 宛先トグル・ターンを譲るは TRPG モードだけ。画像・テキストの添付はシナリオでは使えない
- `_MAX_RESPONSES_PER_USER_TURN` は定数で、シナリオ単位では変えられない

### 既知の不整合（2026-12-10 棚卸し・未対応）

詳細は `docs/history/spec_audit_2026-12-10.md` を参照。

- **TRPG の棚卸し経路が選ばれなかった枝も読む** — `scenario_store.get_unchronicled_trpg_turns_for_character` /
  `get_trpg_turns_for_character_on_date`（共通部 `_fetch_trpg_turns_with_title`）と、うつつの
  `get_usual_turns_for_character_on_date` が `is_active` で絞らない。ガチャで選ばれなかった枝（PC キャラ本人の
  発話を含む）が Chronicle と 1on1 の外部シーン注入（`external_scenes.py`）へ流れる。`external_scenes.py` の
  SCENE_CLOSE 時刻探索も非活性行を読む（うつつのみ・影響小）
- **既定値の設定キーが設定画面に無い** — `scenario_chat_default_history_max_turns` /
  `scenario_chat_default_history_max_chars` は `global_settings` から読むが、設定 UI に項目が無い。
  `context.py` のコメント「settings UI で上書き可能」と編集画面のヘルプ「空欄なら設定の既定値」は
  実質 `DEFAULT_HISTORY_MAX_TURNS`（= 100）／`DEFAULT_HISTORY_MAX_CHARS`（= 80000）を指す

## 変更履歴

- 2026-05-17 シナリオチャットを追加（GM のみの `ensemble`）（`3a5d36e`）
- 2026-06-10 API を `api/scenario_chat.py` 単一ファイルからリソース別パッケージへ分割（`27a54dd`）
- 2026-06-11 バナー画像と NPC／PC アバターの登録・切り抜き（`3fb24a6`）
- 2026-06-18 「ターン」と「レスポンス」の語を分離し、上限名を `_MAX_RESPONSES_PER_USER_TURN` に統一（`dac531d`）
- 2026-06-21 TRPG モードに「ターンを譲る」（`yield_to`）を追加（`1964c78`）
- 2026-07-28 ログの枝分かれ（レスポンスガチャ）（`d3651ca`）
- 2026-08-20 GM の `@PC名:` をターンの明け渡しとして扱う（`1b44009`）
- 2026-10-14 GM 側レスポンスの書き換えを 1 レスポンス単位へ（`c023b3a`）
- 2026-10-15 生ログ窓をレスポンス単位・GM プリセットのコンテキスト長から振り分け（`8fc424c`）
- 2026-10-21 テンプレートの複製（`1ff4f07`）
- 2026-12-10 基本仕様を本書として新規に書き起こした（それまで仕様書が無く、ARCHITECTURE.md の節とコードの docstring に散在していた）
