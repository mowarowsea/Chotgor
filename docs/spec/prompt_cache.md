# プロンプトキャッシュ（Prompt Cache）

> 状態: 一部稼働（残: 第2段計測・B案の判断）
> 最終更新: 2026-12-10（テンプレ整形・棚卸し反映）
> 主なコード: `backend/services/chat/request_builder.py`, `backend/services/chat_flow/preparation.py`, `backend/services/character_query.py`, `backend/providers/claude_cli_provider.py`, `backend/lib/usage_recorder.py`, `backend/repositories/sqlite/stores/usage_store.py`, `backend/api/ui/dashboard.py`, `backend/templates/dashboard.html`
> 関連: [ARCHITECTURE.md](ARCHITECTURE.md)（1on1 フロー §3 の二層組み立て・Claude Code 由来の注入を最小化する）、`CLAUDE.md`（キャラクター問い合わせ原則）

## 概要

メインキャラとの 1on1 は claude_cli プロバイダー（サブスク／OAuth）経由で動くため、
入力トークンはドルではなく **5時間レート枠の消費**として効く。Anthropic のプロンプトキャッシュは
「先頭からの完全一致プレフィックス」単位で効くので、システムプロンプトを
**安定ブロック（システムプロンプト）** と **毎ターン変動する文脈（ターン注釈）** の二層に分け、
変動分を会話の最後尾へ寄せることでシステムプロンプト部分を毎ターンキャッシュ読出（10%）にしている。
効果はダッシュボードのキャッシュ率で常時観測できる。

## 仕様

### 二層構成 — 安定ブロックとターン注釈

ブロック名・差し込み順の一覧の**正本は `backend/services/chat/request_builder.py` のモジュール docstring**。
ここでは境界の原則だけを書く（ブロックは番号ではなく名前で参照する）。

| 層 | 組み立て | 置き場所 | 何を入れるか |
|---|---|---|---|
| 安定ブロック | `build_system_prompt(...)`（テンプレ `DEFAULT_CHAT_SYSTEM_PROMPT_TEMPLATE`） | システムプロンプト | キャラ編集・モード切替・carve・WM 更新など、**会話の外側の出来事でしか変わらない**もの（世界観固定文・キャラクター設定・相手の呼称・対面／うつつ注釈・セッション枠組み・WM 全スレッド一覧と固定注入・inner_narrative・縮退告知・操作ガイド） |
| ターン注釈 | `build_turn_annotation(...)`（テンプレ `TURN_ANNOTATION_TEMPLATE`）→ `append_turn_annotation(...)` | 最新 user メッセージの末尾。全体を `<turn_context>`〜`</turn_context>` で包む | **最新発話・現在時刻で毎ターン変わる**もの（想起記憶・時刻・対面中の場所・眠り・予定・fetched・WM heat 想起・めぐりの圧力／意図・前回の期待） |

- 振り分けの基準は「その情報が毎ターン（最新発話や秒粒度の時刻に依存して）変わるか」。変わるものを
  システムプロンプトに置くと、そこから後ろ（会話履歴を含む）が全ターンでキャッシュミスになる。
  新しいブロックを足すときはこの基準でどちらの層かを決める。
- ターン注釈の文言・見出しは、システムプロンプトにあった時代と同一（キャラクターに見える中身は
  変えず、現れる場所だけを変えた）。冒頭には「これは{相手の呼称}の発言ではありません」という
  本人向けヘッダ（`_TURN_ANNOTATION_HEADER`）を置く。
- 注釈は LLM リクエスト時にだけ付加し、DB に保存する会話履歴には含めない（`append_turn_annotation` は
  コピーへ付加する不変条件）。次ターンの履歴プレフィックスを汚さない。全素材が空なら注釈自体を付けない。
- `<turn_context>` で包むのは、ユーザ発言に地続きで想起記憶（キャラ一人称）などを置くと
  発話者の取り違えを招くため。claude_cli の会話整形（`_format_latest_turn`）はこのタグの開始位置で
  最新 user メッセージを「ユーザ発言」と「文脈」に分ける（タグ名を変えるときは両側を追随させる。
  一致は `tests/test_claude_cli_format.py` で検証）。
- 二層構成を使う経路は、1on1（`chat_flow/preparation.py` の `prepare_context`）と、キャラクター問い合わせ
  （`character_query.py` の `ask_character` / `ask_character_with_tools`。WM 素材は `_collect_wm_blocks`）。
  両者は同じ注釈方式を共有する（キャラクター問い合わせ原則）。シナリオ・うつつの経路は対象外。

### claude_cli の呼び出し方

`_build_cli_args(...)`（`backend/providers/claude_cli_provider.py`）が組み立てる現在の起動フラグ:

- `--print --output-format stream-json --verbose --include-partial-messages` — 非対話・ストリーム出力
  （`--include-partial-messages` でトークン差分の stream_event を出させ、`_StreamChunkParser` が読む）
- `--input-format stream-json` — 入力は stdin へ NDJSON 1行（`_build_stdin_payload`）。画像添付の有無で経路を分けない
- `--system-prompt-file <一時ファイル>` — システムプロンプト（安定ブロック）はファイル経由
  （Windows のコマンドライン長上限による WinError 206 回避）
- `--tools <allowed_tools 由来>` / `--no-session-persistence` — 組み込みツールは設定に従い、セッションは保存しない
- `--setting-sources=` ＋ `--settings <許可リスト>` ＋ `--disable-slash-commands` — Claude Code の
  settings / CLAUDE.md 由来の注入を遮断し、MCP ツールの許可リストだけを明示的に読ませる
- `--mcp-config <chotgor MCP のみ> --strict-mcp-config`（MCP を閉じる起動では `--strict-mcp-config` のみ）
- `--thinking adaptive --thinking-display summarized`、任意で `--model` / `--effort`

環境変数は `_clean_env()` が整える: `CLAUDE_CODE_DISABLE_AUTO_MEMORY=1`、`ENABLE_CLAUDEAI_MCP_SERVERS=false`
を注入し、`CLAUDECODE` / `ANTHROPIC_API_KEY` を除く。**`DISABLE_PROMPT_CACHING` は注入しない**（キャッシュは有効）。
cwd は `Chotgor_ClaudeCodeWorkDir`。詳細な理由は ARCHITECTURE.md の「Claude Code 由来の注入を最小化する」が正本。

キャッシュに効く性質:

- **ワンショット起動**（ターンごとに新プロセス、`--resume` なし）。キャッシュはアカウント単位・サーバ側なので、
  プレフィックスが一致すればプロセスを跨いでも当たる。
- `--input-format stream-json` は user メッセージしか受け付けないため、会話履歴は `_format_conversation` で
  `<history>…</history>` ＋最新ターンの**単一テキスト**に平坦化して1つの text ブロックで渡す。
  このため履歴部分はブロック境界での増分キャッシュが効かない（→ [経緯](../adr/2026-12-13_prompt_cache_legacy.md)「履歴ブロックは増分キャッシュされない」）。

### キャッシュ率の見える化（C案）

- **記録**: `llm_usage_events` の `cache_read_input_tokens`（キャッシュ読出）／`cache_creation_input_tokens`
  （キャッシュ作成）。claude_cli は stream-json の result イベントから（`_extract_usage_from_stream_json`）、
  anthropic は SDK の Usage オブジェクトから記録する（**記録するのは claude_cli と anthropic の2つ**。
  他プロバイダーは 0）。記録は `backend/lib/usage_recorder.py`。
- **集計**: `usage_store.py` の `get_usage_totals_since` / `get_usage_daily` / `get_usage_weekly` /
  `get_usage_monthly` / `get_usage_recent_events` が、`cache_read_input_tokens` を `cache_tokens`、
  `input_tokens + cache_creation_input_tokens` を `input_tokens` として返す（3列は互いに素で、合計が入力全長。
  表示規約は同ファイル冒頭のコメント）。
- **率**: `api/ui/dashboard.py` の `cache_hit_ratio(input, cache) = cache ÷ (input ＋ cache)` を、期間合計・
  プロバイダー内訳・直近イベントの各行へ `cache_ratio` として付ける（入力 0 の行は None → 表示「–」）。
- **表示**: `/ui/` ダッシュボード（`dashboard.html`）はサマリーカードの Cache 値に `(NN%)` を添え、
  日次／週次／月次テーブルと直近リクエスト表に「Cache率」列を出す。
- 成功指標は「同一セッション 5 分内の 2 発目でキャッシュ率 > 0%」としてダッシュボードで読める。

## 制約・将来枠

- **第2段計測（未着手）**: キャラの実運用の `llm_usage_events` をダッシュボードのキャッシュ率で観測し、長セッションでの損益を判断する。
  その結果次第で B案。どちらも実運用データが要るため、コード側で先に進める作業は無い。
- **沈黙明けの初弾は定価**（5分TTL の限界。keepalive はやらない）。
- **組み立て層はバッチ経路と共有**: `character_query._collect_wm_blocks` が 1on1 とバッチ問い合わせで共有されており、
  組み立て層を触るとめぐり・うつつ・夜間バッチに波及する。変更時は影響範囲を先に列挙する。
- **プロンプト順序は人格提示の設計そのもの**: 「記憶がプロンプトのどこに現れるか」は本人の認知構造の変更にあたり、
  応答品質（キャラらしさ）に直結する。順序を変えるなら本人に相談するのが筋（キャラクター問い合わせ原則）。

### 未決（採否の記録なし）
立案・調査で挙がったが、採るとも採らないとも記録が残っていない項目。

- **anthropic 直プロバイダーへの `cache_control` 横展開** — `anthropic_provider.py` は `system` を素の文字列で渡しており、
  `cache_control` は backend に無い（2026-12-10 時点）。横展開するなら `system` をブロック配列
  `[{"type":"text","text":...,"cache_control":{"type":"ephemeral"}}]` にする（安定部にだけブレークポイントを置く）。usage 記録は既存のまま動く。
- **WM 全スレッド一覧（`{block_wm_all}`）のソート安定化** — 安定ブロック側にあるが、`working_memory_store.py` の一覧取得が
  `updated_at` 降順のため、WM ポストのたびに並びが入れ替わり、そこから後ろ（WM 固定注入・inner_narrative・操作ガイド・履歴）が
  ミスになる。`created_at` 等の安定順へ変える案は調査時に挙がったまま。
- **組み立て順変更前の本人相談** — A案の前にキャラ本人へ相談する方針だったが、相談した記録が無い
  （A案はブロックの文言・見出しを変えず現れる場所だけを変える形で実装された）。

## 変更履歴

- 2026-07-07 立案（Fable 5 との検討スレ）。問題・仮説・調査項目・実装候補（A/B/C案）・リスク・着手順の計画書として作成
- 2026-07-07 調査。`DISABLE_PROMPT_CACHING=1` の自己注入が根本原因と判明（`5d48f3a`）
- 2026-07-07 Step 0: 同注入を撤去し、ワンショット起動でもヒットすることを実測（`6f80d86`）
- 2026-07-07 A案: 安定ブロック／ターン注釈の二層へ分離（`build_turn_annotation` 新設。1on1 と ask_character 系で共有。`d1485bb`）。
  当時の記録は「Block 2（想起記憶）」「Block 3（時刻）」「Block 6〜8（WM）」「Block 9（inner_narrative）」「Block 10（操作ガイド）」の番号表記
- 2026-07-12 CLI に `--thinking adaptive --thinking-display summarized` を追加（`57b83b7`）
- 2026-07-19 ブロックの番号呼称（Block N）を廃止し名前で参照する形へ（[block_naming_cleanup.md](../history/block_naming_cleanup.md)）。`provider_extra` → `session_frame`
- 2026-08-19 システムプロンプトを `--system-prompt <全文>` から `--system-prompt-file` へ（WinError 206 回避。`a8a2b81`）。
  入力を `--input-format stream-json` に一本化（画像添付対応。`b43889d`）
- 2026-09-23 ターン注釈を `<turn_context>` で包み、会話テキストを「タグ＝話者」で揃える（発話者取り違え対策。`c1dfd6c`）
- 2026-11-03 C案の残り: ダッシュボードにキャッシュ率（`cache_ratio`・Cache率列）を表示（`5454ce2`）。
  集計層（`usage_store` の cache_tokens）は 2026-07-07 調査時点では未実装で、その後 C案着手までに整備済みだった
- 2026-12-03 `--setting-sources=` ＋ `--settings`（許可リストのみ）＋ `--disable-slash-commands`、`--mcp-config … --strict-mcp-config`、
  `ENABLE_CLAUDEAI_MCP_SERVERS=false` で settings／claude.ai コネクタ由来の注入を遮断（`5610685`）
- 2026-12-10 テンプレ（docs/README.md §4.1）へ整形。立案時の §1〜6・調査記録 §7 を設計判断と変更履歴へ畳む。
  旧記述の `flow.py::_build_context` は現在の `chat_flow/preparation.py` の `prepare_context`。
  当時の記録（2026-07-07 調査時の CLI 呼び出し）: `--print --output-format stream-json --verbose --tools "" --no-session-persistence --system-prompt <全文>`、
  会話全文は stdin のテキスト、`subprocess.run` / `Popen` でターンごとに起動、`--resume` なし。
  調査時のテスト環境: Chotgorテスター＋Sonnet プリセット（テストセッション `b14b808e-4ded-47fe-b926-d306f486c300`）
