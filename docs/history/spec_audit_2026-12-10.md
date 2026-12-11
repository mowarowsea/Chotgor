# 仕様と実装の棚卸し（2026-12-10）

> 種別: 一回きりの作業記録（凍結）。ここに挙げた未対応項目の対応状況は、各仕様書の
> 「既知の不整合（2026-12-10 棚卸し・未対応）」節と git 履歴で追う。本書は更新しない。

## 何をしたか

`docs/current-spec/`（3本）・`docs/planned/`（17本）・`docs/explain/DEAR_GHOST.md` を9系統に分け、
各記述を実装（backend / frontend / tests / git 履歴）と突き合わせた。あわせて「実装されているのに
どの仕様書にも書かれていない機能」を実装側から洗い出した。読み取りのみで、コードは変更していない。

同日、結果を受けて docs を再編した（`docs/README.md` §1〜§5 のルール、commit `d2d7777`）。
「文書が古い」と判定した項目は各仕様書の整形の中で直した。本書には**コード側の対応か判断が要る項目**を残す。

### 全体の傾向

- 数値・定数・テーブル名・API の prefix は、大半が実装と一致していた。
- ずれの主因は2つあった。
  - **同じ事実を複数の文書に詳しく書き、片方だけ更新した**。例: スケジューラ一覧は5か所、ツールの出し分け条件は3か所、θ_base の既定値は文書ごとに 0.75 / p80 / p75 とばらばら。
  - **計画書に改訂を追記で重ね、本文が古いまま残った**。例: schedule の本文 §2〜§9、usual_days の Phase 記述、scenario_turn_variants の初版の表。
- 仕様の空白は、古くからある土台の部分に偏っていた（シナリオチャットの基本、global_settings のキー、キャラ削除の範囲、時刻認識、翻訳）。直近3か月の feat 34件のうち29件は docs も同時に更新していた。

→ 再発防止として、正本の一意化（README §3.1）、本文は現仕様だけ・旧仕様は変更履歴へ（§3.3）、
リンク切れテスト（`tests/test_docs_links.py`）を入れた。

---

## 1. コード側の不具合の疑い（優先度順）

確度の凡例: **確実**＝コードで経路を確認済み、**実データ**＝DB でも再現を確認、**推定**＝コード読解のみ。

### 1.1 キャラクターの記憶・体験に直接効くもの（優先）

| # | 内容 | 主な箇所 | 確度 |
|---|---|---|---|
| 1 | **【2026-12-11 修正済み】**うつつ PC の履歴窓（N個前の SCENE_CLOSE から渡す修正）が実質効いていない**。SCENE_CLOSE を「行」単位で数えるため、閉じたシーン1つが複数件に数えられる。GM の1レスポンスは複数行に割れ、全行が同じ raw_response を持つため。はるの実データでは、N=3 の起点が最新シーン自身の中に落ちていた。あわせて is_active で絞っていない、抑止された早すぎる SCENE_CLOSE も数える、表記揺れの SCENE_CLOSE は境界にならない、という問題もある | `services/scenario_chat/external_scenes.py` `_nth_latest_scene_close_time` | 実データ |
| 2 | **【2026-12-11 修正済み】**Forget の昇華中に `inscribe_memory` を呼べる**。候補と同じカテゴリで類似した内容（距離 < 0.15）を刻むと候補の ID に上書きされ、直後の全件削除で一緒に消える。2026-06-02 の `force_insert_memory` 対策は d5a94ae で外れている | `batch/forget_job.py`、`services/character_query.ask_character_with_tools`、`services/memory/manager.py` | 推定 |
| 3 | **【2026-12-11 修正済み】**TRPG（ensemble_pc）の棚卸し経路が非活性の枝を読む**。ガチャで選ばれなかった枝（本人の PC 発話を含む）が、Chronicle と 1on1 への外部シーン注入に流れ込む。d3651ca ではうつつの未処理経路にしかフィルタを足していなかった | `stores/scenario_store.py` `get_unchronicled_trpg_turns_for_character` / `get_trpg_turns_for_character_on_date` / `get_usual_turns_for_character_on_date` | 推定（高） |
| 4 | **【2026-12-11 修正済み】**`wake_up` が `.claude/settings.json` の許可リストに無い**。claude_cli 経由では、眠ったまま対面している本人が起きられない可能性が高い（peek / override / speak_later は許可リストにある） | `.claude/settings.json` | 推定（高） |
| 5 | **【2026-12-11 エラー時は旧応答を残して通知するよう修正。過去ターンからの引き直しで下流が消えるのは仕様】** **1on1 の引き直し中にモデルがエラーを返すと、旧応答がエラー文に置き換わる**。provider_error が text 扱いになり、正常応答とみなされる。最新ターンの旧応答は variants へ退避されるが、過去ターンからの引き直しでは物理削除される | `services/chat_flow/flow.py`、`strategies/one_on_one.py`、`api/chat.py` `_drop_replaced_turn` | 推定 |
| 6 | **【2026-12-11 theta_base の説明を修正。「今日の会話」見出しは意図どおり】** **Chronicle プロンプトが本人に古い説明を出している**。「theta_base（既定 0.75）」は実際には本人の体調圧分布の p75。見出し「## 今日の会話」は、同じプロンプトの「『今日』と書くとズレる」と矛盾する | `batch/chronicle_job.py` | 確実 |
| 7 | **【2026-12-11 意図どおりと判断】** 行動権の research（調べもの）でも、意図の対象がユーザなら `counterpart="user"` になる。社会圧が下がり、うつつ GM には「ユーザへ働きかけがあった」と伝わる。push では接触が二重に数えられる | `services/actions/runner.py` → `pressure/engine.py`、`timeline/projector.py` | 確実 |
| 8 | **【2026-12-11 自然な目覚めでマーカーを消すよう修正】** 対面中に就寝予定が明けて自然に目覚めても眠りマーカーが消えない。長い対面が翌晩まで続くと、再び offline 扱いになる | `services/gate/face_to_face_sleep.py` | 推定 |
| 9 | **【2026-12-11 意図どおりと判断】** キャラ編集画面のチェックボックスから対面を ON にすると、起動ガードを通らない（busy や離席中でも始められる。就寝中でも眠りマーカーが立たない） | `api/ui/characters.py`、`character_edit.html` | 確実 |
| 10 | 週の途中で週次スケジュールを手動再生成すると、すでに過ぎたうつつシーンや突発イベントが再発火しうる（当日エントリの ID が変わり、冪等キーが効かない） | `services/schedule/weekly_batch.py`、`main.py`、`schedule/events.py` | 推定 |
| 11 | reach_out 後のポーズ待機（15分）中に、突発イベントや臨時うつつが起動しうる。起動すると、あらすじ蒸留・封筒・意図の拾い上げが飛ばされる | `schedule/events.py`、`actions/runner.py`（判定は `main.py` のうつつ経路だけ） | 推定 |
| 12 | 実現しなかった突発イベント（猶予超過・上限・轢けず）が status=done のまま残り、peek_at_schedule などで「過去の予定」として種の名前が本人に見える | `schedule/events.py`、`schedule_peeker.py`、`awareness.py` | 推定・低 |
| 13 | 眠ったまま対面している間は、離席（take_leave・疲労離席）が効かない | `api/chat.py` | 推定・低 |
| 14 | シナリオで PC 発話が末尾にあるときに引き直すと、新しい応答が兄弟枝にならず、元の応答が孤児の非活性行になる（ensemble_pc の user→GM→PC の流れ） | `frontend/src/hooks/useScenarioChat.ts`、`api/scenario_chat/stream.py` | 推定 |
| 15 | 1on1 で過去ターンから引き直すと、以前に退避した古い候補が ◀ ▶ に再登場する | `api/chat.py`、`stores/chat_store.py` | 推定 |

### 1.2 監視・表示・運用

| # | 内容 | 主な箇所 | 確度 |
|---|---|---|---|
| 16 | 予報パネルが意図の settled とクールダウン（3日）を無視するため、実際には発火しない★が出る | `services/timeline/forecast.py` | 確実 |
| 17 | heartbeat の監視対象に speech_reservation と debug_archive が無い。止まっても Tier1 にも予報にも出ない | `services/instruments/tier1.py`、`timeline/forecast.py` | 確実 |
| 18 | Tier3 の採点対象が「今日0時以降」で、巡回は05:00 に走る。結果として 0〜5時の応答しか採点されない | `stores/instrument_store.py` | 確実 |
| 19 | `instruments_judge_preset_id` を設定する UI が無い。Tier3 の巡回が事実上止まっている可能性がある | `services/instruments/tier3.py` | 要確認 |
| 20 | /ui/timeline で、退席（chat_sessions）と意図（intents）の封筒の中身が空になる。中身を引く対象が4テーブルだけ | `stores/timeline_store.py` `fetch_timeline_source_contents` | 確実 |
| 21 | Tier1 の usual_slot_completion は `usual_config.slots` が空だと判定しない。生活カレンダーを有効にしたキャラは無監視になりうる | `services/instruments/tier1.py` | 推定 |
| 22 | **【2026-12-11 全部消すよう修正。ログ・計測系だけ残す。範囲は ARCHITECTURE.md §2】** キャラ削除で残るものがある: chat_message_variants の行、`data/uploads/{id}` の添付ファイル。めぐり系テーブル（intents / timeline_events / schedule_entries / speech_reservations / scheduler_decisions / meter_snapshots）とうつつシナリオは、消すか残すかが未定義 | `stores/character_store.delete_character_cascade`、`services/memory/manager.py` | 確実（範囲の未定義は判断が要る） |
| 23 | anthropic・ollama のプロバイダーが画像を受け取れると宣言しているのに、実際には渡らない（anthropic は形式変換が無くエラーになると推定、ollama は黙って捨てる） | `providers/base.py`、`anthropic_provider.py`、`ollama_provider.py` | ollama は確実、anthropic は推定 |
| 24 | キャラ編集画面のヘルプに「Block 1」表記が戻っている（命名整理 19ff6ec の後の b37145a で回帰） | `templates/character_edit.html` | 確実 |
| 25 | `api/chat.py` がキャラ名を `split("@")[0]` で分けている。resolver は `rsplit("@",1)` なので、名前に `@` を含むキャラで結果が食い違う | `api/chat.py` | 確実 |
| 26 | SVG 添付が画像と判定され、黙って捨てられる。2MB を超える対面背景画像も黙って無視される。プリセットを切り替えて添付を落とすとき、理由を表示しない | `lib/attachments.py`、`api/ui/common.py`、`MessageInput.tsx` | 推定 |
| 27 | GM 向けの「不在のユーザ」ブロックが `characters.user_label` だけを見ていて、user_name へのフォールバックが無い。user_label が空だと、ユーザ捏造対策のルールが丸ごと出ない（はるは設定済み） | `scenario_chat/usual_days.py`、`service.py` | 確実 |

---

## 2. 判断が要る項目（仕様をどちらに寄せるか）

| 項目 | 選択肢 |
|---|---|
| 対面中も行動権（push・調べもの・臨時うつつ）が動く | 文書は「対面中は突発イベント・自主リスケを保留」。止めるか、文書を直すか |
| 玉突き裁定で不満の記憶を刻むとき、重要度がシステムの固定値（contextual 0.7 / user 0.5）になっている | キャラクター問い合わせ原則に照らし、本人に評価させるか |
| バッチ問い合わせと 1on1 の差分（WM heat 想起のクエリ、記憶縮退の告知が出ない、ask_character_with_tools は長期記憶を想起しない） | 意図した省略なら文書化。そうでなければ揃える |
| 類似記憶を上書きしても減衰の起点（作成日時・最終アクセス）が新しくならない | Chronicle で昇格し直した直後でも Forget 候補に入りうる。意図した挙動かどうか |
| 「全プロンプトを投影へ格下げ」という理念と、`project()` の利用が2か所だけという実態 | 理念として残すか、範囲を書き直すか |
| fatigue_sensitivity は「疲れやすさ」（超過側だけに掛かる）なのに、体質インタビューでは回復について聞いている | 質問と係数のどちらに寄せるか |
| 関係の重みのコールドスタート（キャラ定義から初期値を取る）、take_leave メーター、1on1 タグの発生数メーター | 未実装。実装するか文書から外すか |
| 行動権の発火と availability の関係（文書の2か所で記述が食い違う） | 現実装（available=False ならスロットを流す）を正とするか |
| うつつ GM プロンプトの矛盾（「時間飛ばし禁止」と auto_advance の「時間飛ばし自由」、SCENE_CLOSE を途中に書いた場合の扱い） | どちらの指示を残すか |
| scenes_per_day が未設定のとき、経路によって既定が 3 と 1 に分かれる | 揃えるか |
| 場所判定（背景ラベル）が `farewell_config.thresholds` の設定に依存している | 場所判定を切り離すか、文書・UI に明記するか |
| `current_bg_label` が対面を抜けても残り、次の対面の最初のターンで前回の場所が本人に伝わる | 文書は「リセット」。どちらにするか |
| event_probability のヘルプ文言（「1シーンあたり」）が v1.3 以降の挙動と合わない | UI 文言の修正 |
| 「GM はキャラの内面を覗かない」と、生活カレンダー経路で予定のラベルを GM に渡すことの関係 | 原則の範囲を書き直すか |
| シナリオで、GM の履歴窓とフロントで「1レスポンス」の単位が違う（PC ターンは raw_response が NULL） | PC にも raw_response を持たせるか、文書を合わせるか |
| `scenario_chat_default_history_*` 等、設定 UI が無いキー | UI を足すか、文言を直すか |
| プロンプトキャッシュの未決項目（anthropic への横展開、wm_all のソート安定化、組み立て順変更前の本人相談） | 採否を記録する |
| 未使用の列 `allowed_tools` / `cleanup_config`、設定 `claude_model`、本番で未使用の関数 `dropped_history` / `unretract_timeline_events` | 削除候補として扱うか |
| ルートの `Dockerfile`（文書では「backend は Docker 不可」） | 削除するか、残骸と明記するか |
| 「名前/UUID の解決を resolver に一元化」という記述（実際は直接解決している箇所が4つある） | コードを resolver に寄せるか、記述を弱めるか |
| CLAUDE.md の embedding 推奨（ruri-v3-310m）と、実運用の docker-compose（BAAI/bge-m3） | CLAUDE.md を直すか |
| CLAUDE.md / AGENTS.md が git 管理外なのに、docs から参照している | 管理下に戻すか、参照の書き方を変えるか |

---

## 3. DEAR_GHOST.md（作業ツリーで編集中の版）について

編集途中の可能性が高いので、手を入れずに報告だけする。

- **存在しない節を参照している**: 「1.4」「1.5」（3か所）。本人が `read_dear_ghost(section="1.4")` を呼ぶと「見つかりません」になる。
- **添付ファイルを `<turn_context>` 側に分類している**。実装では添付はユーザ発言の本体側で、`<turn_context>` に入るのは Web ページの取得結果だけ。旧版にあった次の3つの説明も消えている（実装は残っている）。
  - 添付は最新ターンだけで、以後は痕跡になること
  - 話し手名のタグ `<もわ>` のこと
  - 「この文脈は相手の発言ではない」こと
- **会話の見える範囲**を「同一セッション同一日付」と書いているが、実際は「前回の Chronicle 以降＋処理済みの直近10件」（シナリオは生ログ上限＋あらすじ）。
- **時制アンカリング（日付で書く規範）の説明が消えている**。
- **冒頭に「AIキャラクターである『あなた』」という表現がある**。CLAUDE.md の「キャラクターを AI と見なすことを避ける」に反する。
- 時刻認識を OFF にすると時刻が届かなくなることが、どこにも書かれていない。

---

## 4. 古くなったコードコメント（低優先・機械的に直せる）

- 旧スケジューラ関数名 `_escrow_delivery_scheduler` などの参照が残っている: `gate/delivery.py`、`schedule/weekly_batch.py`
- `main.py` `_beat_scheduler` の docstring: debug_archive と speech_reservation が無い
- `models.py`:
  - Intent の docstring（v1 の式のまま）
  - scheduler 列のコメント（speech_reservation が無い）
  - ScheduleEntry.status（pending が無い）
  - speaker_type（pc が無い）
  - log_request_id の説明
  - キャッシュ列のコメント「claude_cli のみ」（anthropic も記録している）
  - 添付のコメント「画像・音声」（テキストが抜けている）
- `pressure/engine.py`: 「平坦なら沈黙」→ 実際は「平坦なら絶対値へ戻す」
- 予想タグの注入先が「システムプロンプト」のまま（実際はターン注釈）: `flow.py`、`models.py`、`character_query.py`
- `character_executor.py`: 「Claude CLI はタグ方式」（実際は MCP tool-use）
- `character_query.py`: `ChatService._build_context` の参照、戻り値の型が3要素（実際は4要素）
- `request_builder.py`: `build_system_prompt` / `build_turn_annotation` の docstring のブロック列挙が足りない
- `api/scenario_chat/stream.py`: 「ユーザ発話は枝に含めない」（実際は含める）
- `scenario_chat/sessions.py`: regenerate の docstring が逆の内容。変数名 `new_dropped` が旧名のまま
- `ScenarioChatView/index.tsx`: 「最大幅 760px」「削除する」
- `useScenarioChat.ts`: 遡りボタンの表現
- `lib/tool_event_recorder.py`・`models.py`: 存在しない `switcher`
- `api/utils.py`: attachments の形式（filename が抜けている）
- `scenario_chat/context.py`: 「settings UI で上書き可能」、整形例の形式
- `pc_runner.py`: `session_frame_instruction` の説明
- `services/chat/content.py` 周辺: OpenAI 互換経路（`adapters/openai/router.py`）が共通ファクトリを使わないため、user_label・usual_days・face_to_face が渡らない

---

## 5. 仕様の空白（新しく書いたもの／まだ無いもの）

同日の整形で次を書いた（各仕様書と ARCHITECTURE を参照）:

- シナリオチャットの基本仕様（`spec/scenario_chat.md` を新設）
- global_settings のキー一覧（ARCHITECTURE）
- 翻訳、通知が飛ぶタイミング、1on1 のセッション管理、ログUI、手動バッチ API
- claude.ai コネクタの遮断（`ENABLE_CLAUDEAI_MCP_SERVERS=false`）
- 生活カレンダーの override_schedule・予定通知
- うつつの現仕様の大半（ARCHITECTURE にしか無かった部分を `spec/usual_days.md` へ移した）

まだ無いもの:

- ~~**キャラ削除の範囲**~~（§1.2 #22。2026-12-11 ARCHITECTURE.md §2 に記載済み）
- 時刻認識の ON/OFF と、`last_interaction_{id}` を更新する経路
