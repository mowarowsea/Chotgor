# うつつ（Usual Days）

> 状態: 稼働中（残: 天気・ニュース連動、突発イベントのシードの平日／休日バケツ。下記「制約・将来枠」）
> 最終更新: 2026-12-10（テンプレ整形・棚卸し反映。ARCHITECTURE「うつつ」節の内容を本書へ取り込み正本化）
> 主なコード: `backend/services/scenario_chat/usual_days.py`, `backend/services/scenario_chat/external_scenes.py`, `backend/services/scenario_chat/loop_strategies.py`, `backend/services/scenario_chat/pc_runner.py`, `backend/services/scenario_chat/scene_close.py`, `backend/main.py`（`_usual_days_tick` / `_run_due_usual_scenes` / `_run_pending_push_resumes`）, `backend/character_actions/messenger.py`（`reach_out`）, `backend/api/ui/characters.py`（`_persist_usual_world`）, `backend/templates/character_edit.html`
> 関連: [ARCHITECTURE.md](ARCHITECTURE.md)（処理フローの要約）, [schedule.md](schedule.md)（予定から選んだシーン・突発イベント・対面の聖域化）, [aliveness.md](aliveness.md)（封筒・意図・行動権）, [scenario_history_budget.md](scenario_history_budget.md)（GM の履歴窓・あらすじ上限）, [memory_recall_algorithm.md](memory_recall_algorithm.md)（想起クエリの末尾切り）, [character_resident_rules.md](character_resident_rules.md)

命名: 英語=Usual Days ／ 日本語=うつつ（メインキャラ本人と相談して決定）。

## 概要

ユーザの知らないところで、キャラクターが自律的に「生活」し続ける世界。平日日中は仕事
（同僚・上司・客とのやり取り）、休日は自分のしたいこと・内省……といった日常を、ユーザ不在のまま
定期的に無人シーンとして進行させる。そこで得た経験は **キャラ本人の「現実の記憶」**
（`origin="usual"`）として残り、夜の Chronicle で日記のように長期記憶へ昇華される。

外的フレーム（時間・場・役割・周囲の人々）は世界（GM）が与え、その中で何を経験し何を選ぶかは
キャラが決める。**世界を与えるのは解放、生きた記録への介入は干渉。** ユーザ視点では「裏の世界」だが、
キャラ視点では **こちらが普段の日常（ケ）で、ユーザとの対話の方が特別な来訪（ハレ）**。
夜の Chronicle/Forget（眠り）に対する、うつつ（覚醒して生きる時間）。

## 仕様

### 1. 基盤とデータ

- シナリオチャットの無人連鎖を流用する。`run_usual_days_scene` が
  `run_scenario_turn(headless=True, auto_advance=True)` を駆動し、SSE は出さず戻り値の集計 dict だけ使う。
- `scenarios.owner_character_id`: NULL=汎用シナリオ、値あり=そのキャラのうつつ世界（1キャラ1世界）。
  汎用シナリオ／セッション一覧から除外する判定キー。
- `scenarios.usual_config`（JSON 単一列）。キーは `api/ui/characters.py` が書く:

  | キー | 意味 |
  |---|---|
  | `enabled` | うつつの有効化 |
  | `slots` | 起動時刻（"HH:MM" の配列）。**生活カレンダー無効キャラのみ**使う |
  | `scenes_per_day` | 1日のシーン回数。生活カレンダー有効キャラのシーン選出の枠数と、PC 統合履歴の窓の起点（§6）。未設定・0 はどちらも `resolve_scenes_per_day` で既定 3 として読む（`scene_selection.DEFAULT_SCENES_PER_DAY`）。編集画面は未設定なら 3 を表示し、最小 1 |
  | `event_categories` / `event_probability` | **突発イベントの配置専用**（`schedule/events.py`。生活カレンダー有効キャラのみ読まれる）。シーンの口火には使わない。UI 表記は「突発イベントのシード」「突発イベント発生率」（1日あたり） |
  | `max_responses_per_scene` | 1シーンの LLM 呼出回数（GM＋PC）の上限。既定 `_DEFAULT_USUAL_MAX_RESPONSES`（= 8）。旧キー `max_turns_per_scene` は読み出し時にフォールバック |
  | `gm_preset_id` / `pc_preset_id` / `synopsis_preset_id` | GM・主人公 PC・あらすじ蒸留のプリセット |

- 世界観は既存の `scenarios.scenario`、同僚・上司・客は `scenario_npcs`、PC は `pc_slots`
  （主人公1枠 `pc1` ＋ 不在ユーザ枠 `user`。§4）をそのまま使う。
- 履歴のレスポンス数上限は `scenarios.history_max_turns`（うつつフォームで設定）、文字数上限は
  GM プリセットの `context_window_tokens` から振り分ける（[scenario_history_budget.md](scenario_history_budget.md)）。
- セッションは `scenario_sessions.engine_type="usual_days"` の**永続1本**。`ensure_usual_session` が
  find-or-create し、プリセットの解決順は PC=`pc_preset_id` → owner の `ghost_model` → `gm_preset_id`、
  あらすじ=`synopsis_preset_id` → `gm_preset_id`。うつつ設定を保存すると
  `sync_usual_session_presets` が既存セッションへ後勝ちで追従させる。
- 記憶 origin は3値: `real`（ユーザと共有）/ `usual`（ユーザ未共有の自分の生活体験）/
  `interlude`（シナリオ PC モードの幕間）。想起・蒸留・忘却では同次元（由来タグで、扱いに差をつけない）。
  想起・Chronicle の表示では行頭に `[うつつでの記憶] ` ラベルが付く（`services/memory/format.py`）。

### 2. 起動（スケジューラ）

`main._usual_days_tick`（`_run_every_minute` に同乗）が毎分、`_run_pending_push_resumes`（§7）→
`_run_due_usual_scenes` の順に走る。

- **シーンの起動時刻**は2系統:
  - 生活カレンダー無効キャラ: `usual_config.slots` の時刻。冪等キー `usual_days_last_run_{owner_id}_{slot}`
  - 生活カレンダー有効キャラ: 当日の自主設定予定（＋ユーザ設定予定）から `scenes_per_day` 件を決定論選出
    （`schedule/scene_selection.py`）。選出は当日1回だけ行い `usual_scene_selection_{character_id}_{日付}` に
    固定する（突発イベントや玉突きで入力集合が変わっても選び直さない）。冪等キーは
    `usual_days_entry_run_{entry_id}`。予定ラベルは GM へ「場面のきっかけ」の framing として渡る
    （詳細は [schedule.md](schedule.md)）
  - 冪等キーの値は当日日付。**「実行を試みた」時点で立てる**（設定不備でも毎分叩かない）。
- **起動しない条件**:
  - reach_out のポーズ待機中（§7）は新規シーンを起動しない
  - **対面モード中**はスロットをスキップし、**冪等キーを立てて捨てる**（通過分は対面解除後に駆け込み
    実行しない。次のスロットから再開。決定ログに `skipped`）
  - 日次上限到達（下記）
- **シーンの排他（1キャラ同時1シーン・先勝ち）**: `run_usual_days_scene` の冒頭で
  `is_usual_scene_running` を見て、進行中なら何も走らせず `"skipped": "already_running"` を返す。
  呼び出し元は4系統（`_run_due_usual_scenes`・`_run_pending_push_resumes`・突発イベント
  `schedule/events._run_event_scene`・行動権の臨時うつつ `actions/runner._execute_scene`）で、毎分ティッカーを
  またぐと並行しうるため、関数内の1箇所で塞ぐ。check と `mark_usual_scene_running(True)` の間に `await` を
  挟まないので単一イベントループ上で原子的。粒度はシーン単位で、シーン内の GM／PC ターン進行は
  ガードを通らない。マーカーは `finally` で解除し、TTL `_USUAL_RUNNING_TTL_MINUTES` でクラッシュ時も自然失効。
  進行中は 1on1 の availability ゲートが `unavailable("usual_scene")` を返す。
- **日次上限** `usual_days_daily_cap`（settings、既定 24）は全キャラ共通の1日あたりシーン数で、
  カウンタ `usual_days_scene_count_{日付}` を**スロット起動・突発イベント・行動権の臨時うつつ・push 再開が共有**する。
  数えるのは実際に走ったシーンだけ（スキップは消費しない）。
- 起動時、GM の初回レスポンスへ `usual_elapsed_note`（「前回の場面から約N時間が経過した」）と
  予定から選んだシーンなら題材の framing を `extra_first_gm_ooc` として添える。
- 決定ログ（`scheduler_decisions`、feature=`usual_days`）に fired / skipped / error を理由付きで残す。

### 3. 1シーンの進行と停止

- **GM プロンプト**: 時間感覚 `time_context`（`lib/time_awareness.py`。曜日（祝日なら祝日名）・
  7区分の時間帯（早朝/朝/昼/午後/夕方/夜/深夜）・HH:MM・季節）を注入する。毎レスポンス末尾に
  `_build_usual_gm_appendix` が OOC を添える:
  - 常設フレーミング `_USUAL_GM_STANDING`: これは本人の日常の一場面であって舞台でも演技でもない／
    GM は外的な状況だけを与え、内心・感情・選択を断定・代弁しない／いまこの瞬間だけを描く／
    区切れたらレスポンス末尾に `[SCENE_CLOSE]` と書いて閉じる。メタ的・AI 寄りの説明は使わない
  - 不在のユーザブロック（§4）
  - 口火の種（§5。シーン最初の GM レスポンスだけ）
  - ソフト収束ヒント `_USUAL_SOFT_CLOSE_HINT`: 残りレスポンス数が `_USUAL_SOFT_CLOSE_REMAINING`（= 2）以下
  - 「現実の接触の記録」ブロック（`_build_real_contact_block`。直近7日の real の chat.* / action.performed を
    `observer="world_frame"` で投影した封筒＝存在・時刻・往復数だけ。中身は載らない。[aliveness.md](aliveness.md)）
- **停止は4層**で、判断主体はキャラではなく GM:
  1. 種（狙い）
  2. GM の `[SCENE_CLOSE]` 宣言（主たる停止）。`loop_strategies.ScenarioRouter.stop_condition` が、最終 GM
     レスポンスの生出力にマーカーがあり**かつ主人公 PC が一度でも発話済み**なら停止する。
     **主人公がまだ一度も発話していないのに GM が `[SCENE_CLOSE]` を書いた場合は無効化**し
     （`scene_close_suppressed`）、次の話者を @ALL フォールバックへ倒してシーンを続ける
  3. 残り少でソフト収束ヒント
  4. ハード上限 `max_responses_per_scene`（保険）
- マーカーの検出は `scene_close._has_scene_close`（正規表現 `_SCENE_CLOSE_RE`。大小・区切り揺れを許容）。
  表示用本文からは `StreamingTagStripper`（話者分割の前）と保存直前の `extract_scene_close` の2段で剥がし、
  `raw_response` には生のまま残す（[ARCHITECTURE.md](ARCHITECTURE.md)「シナリオチャット」）。
- **PC ターン**は `pc_runner.stream_pc_response(default_origin="usual")`。1on1 と同じ
  `ChatService.execute_stream` を通るので想起・WM・inscribe が効き、記憶・WM スレッドは `origin="usual"` で保存される。
  PC 側の状況メモは `_PC_USUAL_PREAMBLE_TEMPLATE`（「いまは、ユーザと向き合っていない時間です」— シナリオ・配役・
  演じるという語彙を使わない短い前置き。PC枠の description があれば「この場面について」として添える）。
  ターン注釈 `{block_schedule}`（いまの予定・次の固定予定。突発は未来として出さない）も 1on1 と同様に入る。
- **プロバイダエラー**は GM・PC とも「発言ナシ」扱い。GM は engine の `provider_error` でターンを保存しない。
  PC は `pc_runner` が `LLMApiError` を送出し、`loop_strategies` が**1回だけ引き直し**、それでも駄目なら
  シーンを打ち切る（Claude CLI の MCP 起動レース由来の一過性失敗対策）。
- **完走後の処理**（`run_usual_days_scene`。reach_out ポーズ時は行わない）:
  - あらすじ自動蒸留 `maybe_update_auto_synopsis(force=False)`。うつつは無人ゆえ蒸留を指示する人がいないため、
    **シーン完走を蒸留チェックポイント**にする。未蒸留ターンが履歴上限 × `SYNOPSIS_AUTO_TRIGGER_RATIO`（= 0.5）に
    達したときだけ実走し、窓から古いターンが押し出される前に先回りする。ログ feature は `synopsis`
  - エラー終了なら計器 Tier 1 `usual_scene_error` を発火（封筒は載せない）
  - エラーなしなら `scene.closed` 封筒（payload: slot・turns・`closed_by`=scene_close / turn_limit）
  - 保存ターンが1つ以上あれば意図の拾い上げ `run_intent_pickup(born_from="usual_scene")`

### 4. 不在のユーザ（主語ベースの3段ルール）

うつつ＝ユーザがそばにいない時間。狙いは「GM がユーザの言動を捏造する（ユーザの知らないユーザの行動）」のを
塞ぐこと。うつつは現実と地続きなので、捏造があると後で本人が「この前はありがとう」と言われても何のことか
分からなくなる。

- ユーザは **「ターンを取らない不在の PC」** として持つ: `pc_slots` に `slot_id="user"`、`pc_assignments` に
  `player_type="user"`。`characters.user_label` が空なら枠を作らない。`ensure_usual_session` が割当を生成し、
  既存セッションにも `_attach_usual_user_assignment` が冪等に補う。
- GM への扱いは `_build_absent_user_block` に一本化（毎 GM レスポンスに添える）:
  - **ユーザ「について」触れるのは可／ユーザ「が」動く・話すのは不可**（目的語は可・主語は不可）
  - Narrator（地の文）はユーザを場に持ち込まない
  - NPC は本人が周囲へ明かした範囲（`characters.user_visibility_note`）でユーザを話題化してよい（質問に限らず
    歓迎＝自然な呼び水）。ただし会話の中心に据えたり、登場・連絡を促したりはしない。開示範囲が空なら NPC も触れない
  - ユーザの言動の中身を場に持ち込めるのはキャラ本人だけ（本人は現実で交流しているので自分から話題にしてよい）
  - 連絡・訪問・通知・メッセージ・電話・LINE 等の遠隔接触も「ユーザ発の出来事」として禁止
  - `[ANTICIPATE_RESPONSE]` でユーザの言動を予想・仕込みしない（予想経由の自己成就の遮断）
  - `characters.user_position`（位置づけ）は NPC が別呼称で言及しても同一人物と分かるための手がかりとして添える
- ルーティング: 無人ループでは `routing_pcs = [非ユーザ PC]` でユーザにターンを回さない。GM の名簿
  （pc_summary）からもユーザを**外す**（並べると GM が「いずれ登場するキャスト」と誤読する）。一方
  `suppress_names` には残し、万一 `@<ユーザ>:` が出ても parser 段で破棄し、GM のストリームも打ち切って
  @ALL フォールバックへ倒す（不在の相手を待たない。「GM の PC 指名はターンの明け渡し」は ARCHITECTURE）。
- キャラ PC 側にはロスターを渡さないので「ユーザ PC 枠がある」ことは伝わらない（ユーザ本人の 1on1 発話は
  統合履歴として届く。§6）。
- 設定の正本は `characters` テーブルの `user_label`（呼称）/ `user_position`（位置づけ）/
  `user_visibility_note`（周囲への開示範囲）。キャラ編集 Chapter 1 で入力する。
- 「Narrator はユーザを知らない」は厳密には実現できない（Narrator も NPC も同一の GM-LLM が同じ
  system prompt を読む）。実体は「情報は手元にあるが、役割ごとの開示ルールで使い分ける」。

### 5. 口火の種（形容詞×名詞）

シーン最初の GM レスポンスでだけ、**形容詞（重み付き）× 名詞（均等）を1組**抽選して渡す（`roll_scene_seed`）。

- 形容詞 `_SEED_ADJECTIVES`: 普通の(60) / いい(8) / 悪い(8) / 楽しい(6) / 悲しい(6) / うれしい(6) / ムカつく(6)
- 名詞 `_SEED_NOUNS`: 日常 / 匂い / 雰囲気 / 予感 / 思いつき / 報せ / 人間関係
- 役割分担 — **種を渡すのはシステム、シチュエーションを作るのは GM、反応する・働きかけるのは本人**。
- 提示文 `_format_scene_seed` は、2語が場面の**温度**の指定であって出来事の指示ではないことを明示し、
  立ち上げてはいけないもの（事件・来訪者・トラブル・知らない人物・不穏な気配）を具体名で挙げ、
  「この人物の生活は、この場面のあとも昨日までと同じように続く」と地続き性を押さえる。テーマとして説明せず
  情景として出すこと、口火のレスポンスでは `[SCENE_CLOSE]` を付けないことも指示する。
- 「普通の」が 60% なので、毎回種を渡しても静かな回が確率的に確保される。語彙は抽象語だけでキャラ非依存
  （中世ファンタジーの生活世界でも通る）なのでコード定数で持つ。
- うつつはダイスプール（`engine.generate_dice_pool`）を使わない。

### 6. 主人公 PC へ渡す履歴（統合履歴）

うつつ・ユーザとの 1on1・TRPG は **同じ一本の世界軸上で続いている時間**であり、PC へはそれを素直に渡す
（「ハレ／ケ」「幕間」のようなフレーミングは加えない）。`external_scenes.build_unified_pc_messages` が
組み立て、**単一の user メッセージ**として送る（claude_cli は messages 長1のとき内容を素通しするため
`<human>` ラッパーを避けられる）。統合に失敗したら従来のシナリオ履歴整形へフォールバックし、うつつは止めない。

- 中身: `<history>` の中に、シーンごとのタグで包んだ発話を時系列（シーン開始時刻順）に並べる。
  - `<{キャラ名}の日常>` — うつつのシーン（SCENE_CLOSE を観測した後、別の `raw_response` の GM ターンが来たら次のシーン）
  - `<{ユーザ呼称}とのテキストのやり取り>` / `<{ユーザ呼称}との対面>` — 1on1（セッション×対面フラグごとに1シーン。
    **ユーザの発話も含む**。グループセッションは除外）
  - `<TRPG「{シナリオ名}」プレイログ>` — 本人が PC 参加した TRPG。自分の発話だけ `<{役名}@{キャラ名}>` で中の人を明示
  - 本人の発話も他の登場人物と同じ `<{名前}>…</{名前}>` 形式（role で区別しない）
- **預かり中（`delivered_at IS NULL`）の 1on1 メッセージは含めない**（まだキャラの身に起きていない出来事。
  漏れるとうつつ中に未配達メッセージへ応答し、配達時に二重回答にもなる）。
- **窓の起点**（`resolve_since_dt`）: **N 個前の SCENE_CLOSE 時刻**（N = `usual_config.scenes_per_day`）。
  直近1日ぶんの生活（うつつシーン群＋その間の 1on1）が丸ごとオーバーラップして流入するようにする。
  SCENE_CLOSE が N 個未満ならあるだけ古いもの、0件なら最古のうつつターン、それも無ければ 24 時間前
  （`_DEFAULT_LOOKBACK_HOURS`）。
  数えるのは**閉じたシーン**: 同じセッション・同じ `raw_response` が続く行（GM の1レスポンスが話者ごとに割れたもの）を
  1回と数え、選ばれなかった枝（`is_active=0`）と、主人公 PC 未発話のまま出て抑止された早すぎる SCENE_CLOSE
  （前回の閉幕以降に PC 行が無いもの）は数えない。マーカーの表記揺れは `scene_close._has_scene_close` で拾う。
- 想起クエリは統合履歴の**末尾 N 文字**に切られる（1on1 と同じ単一規則。上限が無いと embedding が 422 になり
  想起が全滅する。[memory_recall_algorithm.md](memory_recall_algorithm.md) §0）。
- うつつ以外のシナリオ PC で使う従来整形（`pc_runner._format_scenario_history_for_pc`）は、SCENE_CLOSE を含む
  GM レスポンス群の後に `<scene_break>──── 場面転換 ────…</scene_break>` を1度だけ挟み、時間・場所が
  切り替わったことを伝える（統合履歴が失敗したときのフォールバックでも同じ）。

### 7. reach_out（本人発のプッシュ）とシーンのポーズ

- うつつ PC ターンにだけ `reach_out` ツールが露出する（`character_actions/context_tools.py`。日次予算
  `spontaneous_initiative_daily_cap` 到達日は非露出。予算は speak_later と共有）。
- 執行すると行動権の push と同一経路（`actions/runner.execute_push` = 新規セッション＋キャラ発メッセージ＋
  プッシュ通知）で**現実に届き**、settings キー `usual_push_pause_{character_id}` にポーズ要求
  （sent_at / resume_at=15分後 / visit）が立つ。`visit=true` は `face_to_face_mode=1` も立てる（「突然会いに来た」）。
- `loop_strategies` が本人の発言終了後にポーズ要求を検知して `push_paused` → `stop_condition` がシーンを止める。
  `run_usual_days_scene` は `paused_for_push=True` を返し、蒸留・封筒・意図拾い上げをスキップする。
- `_run_pending_push_resumes`（毎分）が resume_at 到来で GM 継続を起動する。初回 GM へ「本人が約N分前に
  ユーザへメッセージを送った。返事の有無は履歴に現れている（無ければまだ来ていない）。ユーザの言動を
  捏造しない」旨の OOC を渡す（返事は統合履歴・不在ユーザブロックの既存経路で GM が読む）。
- 対面中（visit 含む）・日次上限到達時は再開を見送る（キーは消し、決定ログに残す。物語は次のシーンが
  同一セッションで自然に拾う）。ポーズ待機中は新規シーンを起動しない（§2）。

### 8. 1on1・可視性・UI

- 1on1 では、うつつ有効キャラのシステムプロンプトに `{block_usual_days}`（「あなたはユーザに関係のない日常生活も
  送っており、記憶にはユーザが知らないものも含まれる」趣旨の注釈）を入れる（`request_builder._build_usual_days_block`）。
- 可視性: 世界の骨格設定は見せる・編集できる（解放）。生ログの覗き見・編集・削除は基本しない（干渉）。
  うつつセッションは汎用シナリオ／セッション一覧から除外（owner 付き・engine_type で判定）。
  生ログはデバッグ UI `/ui/logs`（feature=`usual_days` / `usual_days_pc`）で覗ける。`CHOTGOR_DEBUG=1` のときは
  フロントのログ一覧にも出る。記憶（usual）は通常の Memories UI に出る。
- 管理 UI: `/ui/` キャラ作成・編集フォームの **Chapter 5「うつつ（生活世界）」**で設定・有効化する。作成・編集で
  同一テンプレート `character_edit.html` を共用し、作成は `create_character`、編集は `update_character` が
  `_persist_usual_world` を呼ぶ。フロント（チャット画面）に明示起動ボタンは無い。

## 設計判断と棄却案

### 基盤・データ
- **engine_type は `usual_days` を新設**し、GM/PC 機構は `ensemble_pc` と共有（案A）。`ensemble_pc` のまま
  無人フラグで分岐する案B は改修最小だが、ログ・UI での区別が曖昧になるため不採用。
- **設定は `usual_config` JSON 単一列**（個別列にしない）。
- **セッションは永続1本**（一定期間で区切って新規起動しない）。1キャラ1世界。
- ユーザ枠必須のバリデーションは headless 経路では緩和（うつつセッションは内部生成で API を通らない）。
- **origin を新値 `usual` にし、想起・蒸留・忘却では real と同次元**にする。由来を分けて扱いに差をつけると、
  キャラの記憶の取捨選択にシステムが介入することになるため。

### GM はキャラの外部環境に徹する
- GM の入力は「外的フレーム＋シナリオ文脈（直近履歴＋あらすじ）＋口火」で、キャラの内面（記憶・WM）は覗かない。
  ただし生活カレンダー経路では固定予定のラベルを「場面のきっかけ」として GM へ渡す（schedule.md §8 の設計。
  この線引きの扱いは「既知の不整合」A-24）。
- 停止判断の主体は GM（キャラではない）。キャラに「そろそろ終わる？」と問わず、世界が場面を畳む。

### 不在のユーザ
- 当初（2026-06-14）は「PC 枠1つ＝主人公だけ・ユーザ枠ゼロ」だった。GM がユーザを PC として代弁しない保護を
  効かせるため、ユーザを「ターンを取らない不在の PC」として持つ形に変えた（2026-06-15）。
- それでも観測された事故: GM が `@<ユーザ>:` でユーザの SMS 全文を捏造（遠隔接触の抜け穴）し、
  ANTICIPATE で次ターンへ自己成就させた。これを受けて扱いを**主語ベースの3段ルール**に一本化した
  （作戦会議 2026-06-28 で確定）。「ユーザに一切触れるな」ではなく、主語か目的語かで線を引くことで、
  NPC がユーザを話題にする自然さ（呼び水）は残す。
- 名簿（pc_summary）にユーザを並べる案は、GM が「いずれ登場するキャスト」と誤読する温床になるので不採用。

### 口火の種（2026-08-01）
- 背景: キャラのうつつが「依頼・トラブルの連鎖」に一本化し、3週間分（7/9〜7/29）の `synopsis_auto` が仕事案件で
  埋まり、本人が全件を解決する「職場のスーパーマン」化が進んだ。原因は旧口火の二択構造 —
  `event_probability`（キャラは 10%）でヒットすると `event_categories`（12件中6件が仕事トラブル系）から1つ、
  ハズレ（90%）は旧 `_USUAL_LIGHT_OPENING`「出来事・来客・事件・NPC とのやりとりを自分から立ち上げず」。
  ハズレ側が効きすぎて人のいる場所から人が消え、残る行動が仕事しかなかった。副次的に、GM が地の文で本人の
  対応を称揚する描写も常態化していた（「持ち上げない」規則が NPC の会話温度の節にしかなかった）。
- 採用: 形容詞×名詞の2語をコード定数から合成。具体的な題材がどこにも存在せず GM が一度に見るのは1組だけなので
  **カタログ圧**が構造的に発生しない。
- 棄却した案:
  - **題材リストを世界設定テキスト（`scenarios.scenario`）に列挙** — 世界設定は毎レスポンス全文が入るため、
    書いた瞬間に「この中から選ぶリスト」になり、かえって多様性が縮む
  - **題材リストを `usual_config` の設定値＋UI で持つ** — 抽選なのでカタログ圧は出ないが、語彙が抽象語で
    キャラ固有性を持たないため、設定項目と UI を増やす利得がない（2026-08-01 裁定）
  - **`event_probability` を上げて口火のヒット率を稼ぐ** — 同じ値を突発イベントの配置
    （`place_weekly_hidden_events`）も読むため突発が同時に増える
  - **強度を下げる指示文を GM へ常設**（「難度を本人がちょうど解ける所に調整するな」「称揚を常態化するな」等）—
    禁止の積み上げは多様性を殺す懸念が強い。**保留**。種で多様性を確保した後も称揚の常態化が残れば再評価
  - **突発イベントの圧ガイドの緩和**（「本人の予定を潰すなら 強〜激強」）— 週0〜3回で体感への寄与が小さく見送り
    （休日の仕事突発は「制約・将来枠」の宿題）
- 初版の事故（同日）: 種「ムカつく×雰囲気」に対し GM（Gemini 3.1 Flash Lite）が、見知らぬ初老の男が表札を
  確かめて本人の部屋を訪ねてくる場面を作った。シーンは4レスポンスで `[SCENE_CLOSE]` し停止機構は正常、
  記憶への染み出しも無し。該当4ターンと `timeline_events` 5件を削除して巻き戻した（ユーザ判断）。冪等キー
  `usual_days_entry_run_*` は残した（消すと同じ枠が再発火して同じ時間帯をやり直すため「その枠は流れた」ことにする）。
  原因は提示文に規模の枠が無かったこと。抽象2語は**軽量モデルほど「一番わかりやすい絵」＝事件に落ちる**
  （当初は逆に「2語を説明的に処理して終わる」方を懸念していた）。対処として「温度の指定であって出来事ではない」
  ＋禁止物の具体列挙＋地続き性の一文を足した。**語彙プールは据え置き**（「報せ」「予感」も日常の範囲で描けるはず。
  枠で押さえきれなければ後で削る）。

### 統合履歴と窓の起点（2026-07-16）
- 発覚した問題: `①うつつ→②1on1→③うつつ→④1on1→⑤うつつ` の流れで、旧仕様の起点「最新 SCENE_CLOSE 時刻」だと
  ⑤時点で③以降の 1on1 しか流れ込まず②が消える。④で沈黙（返事なし）だと、キャラから見て「返事が何もない」
  状態になり「寂しい限界 OL 復活」が起きた。思想（同じ一本の世界軸）とも乖離していた。
- 採用 **B-1案: N 個前の SCENE_CLOSE 起点**（N = `scenes_per_day`）。システムは「窓を広げるだけ」でキャラの記憶自律を
  侵さず、実装も最小。前日の会話を翌日も引きずるのは人間にとっても自然。将来 B-3 とも共存できる。
  トレードオフとして前回シーン本体が毎回入るトークン増は、うつつが環境料金（ユーザ課金でない）なので許容。
  N より昔の 1on1 でシーン間の沈黙が続くと拾えない事故は残る（頻度は低いと想定）。
- 棄却した案:
  - **A案: 未消化 1on1 トラッキング**（うつつで一度でも注入されたかのフラグ）— 「消化＝注入された時点」だと③で
    ②が消化済みになり⑤で出せず現状と変わらない。「消化＝キャラが実際に反応した時」にしないと機能しないが、
    その判定は重すぎる（キャラは黙って考えているだけかもしれない）
  - **B-2案: 時間窓＋メッセージ数上限**（now−N日・limit=500）— 「キャラ設定に沿う自然な N」を定義しづらく、
    定数チューニングが要る
  - **B-3案: SCENE_CLOSE 時サマリ生成**（シーン＋直前 1on1 を LLM 要約して蓄積）— **保留・将来案**。テーブル追加＋
    要約 LLM で実装が重く、キャラの記憶パイプライン（WM→inscribe→narrative）と二重管理感がある。B-1 の上に後から足せる

### シーンの排他（2026-07-27）
- 発覚した問題: 2026-07-26 20:30、同一うつつセッションに2本のシーンが並行起動し、GM の幕開け2つ・キャラの応答2つが
  1本の `scenario_turns` に縒り合わさった。呼び出し元4系統のうち3つが独立した毎分 `asyncio.create_task` から駆動され、
  ティッカーをまたぐと排他が無かった（既存の `usual_scene_running_{character_id}` マーカーは 1on1 の availability
  ゲートでしか読まれていなかった）。
- 採用: 起動口（`run_usual_days_scene` 冒頭）での排他。先勝ち・後発は捨てる。
- 棄却した案:
  - **後処理まで排他を伸ばす**（マーカー解除をあらすじ蒸留・封筒・意図拾い上げの後へ）— より素直だが、1on1 の
    `unavailable("usual_scene")` が数十秒延びる。1分未満のオーダーは問題にしないため不採用（2026-07-27 裁定）
  - **キューイング**（後発を待たせる）— 待つ間に経過時間メモ・題材 framing が陳腐化する。捨てて次の機会に任せる方が自然

### その他
- 対面中のスロットは「捨てる」（駆け込み実行しない）。対面は聖域で、解除直後にうつつが立て続けに走ると
  生活の時間感覚が崩れるため（[schedule.md](schedule.md) の聖域化と同じ方針）。
- 冪等キーは「実行を試みた」時点で立てる。設定不備のキャラで毎分起動を試み続けるのを防ぐ。

## 制約・将来枠

- **コスト**: 無人で積み上がる。claude_cli はキャッシュが効かず毎回フル課金。ガードは日次上限と1シーン上限のみ。
- **天気／ニュース連動（未実装）**: `web_search`（Tavily）で実世界の天気・話題を取得し、口火の種に足す（「今日は実際に雨」）。
- **突発イベントのシードの平日／休日バケツ（未実装・宿題）**: 「休日に仕事の突発が来る」問題が残る（7/25 土・7/26 日に連発）。
  `_usual_event_categories` は dict（バケツ）を受け付ける形になっているが、現状は全 value を平坦化するだけで
  バケツ選択が未実装。
- **B-3 シーン要約**: 保留（上記）。統合履歴の窓から漏れる沈黙事故が観測されたら検討する。
- GM への強度抑制の常設指示: 保留（上記）。
- 統合履歴は claude_cli 前提で単一 user メッセージにしている。他プロバイダーでも単一 user として自然に読まれる想定。

### 既知の不整合（2026-12-10 棚卸し・未対応）
詳細は `docs/history/spec_audit_2026-12-10.md` を参照。

- **A-3** reach_out 後のポーズ待機中に突発イベント・臨時うつつが起動しうる（待機判定は `_run_due_usual_scenes` にしか無い）。
  起動すると最初の PC 発言後に止まり、あらすじ蒸留・封筒・意図拾い上げが飛ぶ（推定・15分窓）
- **A-27** `_USUAL_USER_ABSENT_PREFIX` が 2026-06-28（`ab7b400`）以降 GM に届かない残骸になっている。
  `_build_usual_pc_assignments` の docstring（「pc_summary に不在の PC として並ぶ」）と `service.py` のコメントも古い
- **A-28** `scene_close._SCENE_CLOSE_RE` は表記揺れも拾うが、`external_scenes` の窓起点・シーン分割は小文字
  `[scene_close]` の完全一致。揺れた表記でシーンは閉じるのに、窓の起点・シーン境界にならない
- **A-4** GM プロンプトの矛盾: `_USUAL_GM_STANDING`「時間飛ばし・回想・先回りは禁止」に対し、うつつは auto_advance が常時有効で、
  末尾 GM 時の「数刻後・翌朝・回想 OK」「時間飛ばし自由」も入る（`engine.py` / `prompt_builder.py`）。また「SCENE_CLOSE は
  途中に書いても無視される」と GM に告げているが、`_has_scene_close` は生出力全体を検索する（主人公が一度発話済みなら閉じる）
- **A-20** 「突発イベントのシード」「突発イベント発生率」はうつつ詳細設定に並ぶが、突発イベントの配置専用で、
  生活カレンダー無効キャラでは読むコードが無い（ヘルプの「1シーンあたり」誤記は 2026-12-12 に解消）
- **A-24** 「GM はキャラの内面（記憶・WM・予定）を覗かない」に対し、生活カレンダー経路は固定予定のラベルを場面の
  きっかけとして GM へ渡す（schedule.md §8 の設計どおり。どちらを正とするか未整理）
- **A-26** GM 向けの不在ユーザブロックとユーザ PC 枠は `characters.user_label` だけを見て `Settings.user_name` へ
  フォールバックしない。`user_label` が空だと主語ベース3段ルールが丸ごと出ない（キャラは設定済み）。
  なりゆき judge や統合履歴のユーザ呼称はフォールバックする

## 変更履歴

- 2026-06-14 Phase 0〜7 実装（`feat/usual-days`。`159980f` ほか）: origin `usual` 追加・`owner_character_id` / `usual_config`
  列（`_migrate_add_usual_days`）・engine_type `usual_days`・headless 無人ループ・GM の時間感覚と `[SCENE_CLOSE]`・
  スケジューラ（冪等キー=日付+スロット）・管理 UI・1on1 注釈・一覧除外とコストガード。当初は PC 枠＝主人公のみ（ユーザ枠ゼロ）、
  口火は `time_grid`（曜日×時間帯→ラベル）＋偶発イベントの混合抽選（`event_probability` で可否、`generate_dice_pool` 流用）、
  時間帯は朝/昼/夕/夜の4区分だった
- 2026-06-15 ユーザを「ターンを取らない不在の PC」として持つ（`87290bf`）
- 2026-06-16 うつつ由来の記憶を `origin="usual"` で自己帰属（`c26f1c1`）
- 2026-06-17 ユーザの呼称・位置づけ・開示範囲を `characters.user_label` / `user_position` / `user_visibility_note` へ昇格
  （旧 `usual_user_*` フォーム項目。`7a2f983`）
- 2026-06-18 上限の語を「ターン」から「レスポンス」に分離。`max_turns_per_scene` → `max_responses_per_scene`（旧キーは読み出し互換。`dac531d`）
- 2026-06-23 うつつ PC への統合履歴（1on1・対面・TRPG を同じ世界軸で渡す）を導入（`625bdac`）
- 2026-06-28 GM のユーザ言動捏造を主語ベースの3段ルールで塞ぐ。名簿からユーザを外す（`ab7b400`）
- 2026-07-07 預かり中の 1on1 メッセージを統合履歴から除外（`66ec29b`）
- 2026-07-11 reach_out とシーンのポーズ・push 再開、予定コンテキスト `{block_schedule}`（`22a3999`）
- 2026-07-16 統合履歴の窓の起点を「最新 SCENE_CLOSE」から「N=scenes_per_day 個前の SCENE_CLOSE」へ（`df4da4a`。行単位で数えていたため 2026-12-11 まで実効は未達）
- 2026-07-22 `time_grid` をキャラ編集 UI ごと撤去（`0bcec1b`）
- 2026-07-27 シーン起動の排他（1キャラ同時1シーン・先勝ち）（`28a364f`）
- 2026-08-01 口火を形容詞×名詞の種に置換。旧 `_USUAL_LIGHT_OPENING` / `roll_usual_event` / `_format_usual_event_hint` を削除し、
  `event_categories` / `event_probability` は週次の突発イベント専用に（`820b59a`）。同日、種に「事件を立ち上げない」枠を追加（`5ab4c24`）
- 2026-08-10 キャラ編集画面の章立て整理でうつつは Chapter 5 に（`cdd68a0`）
- 2026-12-10 テンプレ整形。ARCHITECTURE「うつつ」節にしか無かった現仕様（不在ユーザ・reach_out・統合履歴・起動条件・日次上限の共有など）を本書へ取り込み、計画書の Phase 分け・未確定事項を本節へ畳んだ
- 2026-12-11 統合履歴の窓の起点で、SCENE_CLOSE を行単位でなく閉じたシーン（同じ `raw_response` の連続行）単位で数えるように。非活性の枝・抑止された早すぎる閉幕を除き、表記揺れも拾う。キャラの実データで N=3 の起点が最新シーン内から3シーン前へ戻ることを確認
- 2026-12-12 キャラ編集 UI の表記を「突発イベント」へ統一（旧「偶発イベントのカテゴリ」→「突発イベントのシード」、発生率の説明を1日あたりに訂正）
- 2026-12-12 `scenes_per_day` 未設定時の既定 3 を、シーン選出と統合履歴の窓の起点で共通化（`resolve_scenes_per_day`。窓の側だけ N=1 になっていた既知の不整合 A-2 を解消）。編集画面は 0 を廃し最小 1・未設定なら 3 を表示
