# Chotgor Documents

文書の置き場・書き方のルールと、全文書の索引。**索引はこのファイルにだけ置く**
（ARCHITECTURE.md や各文書は、使う箇所でリンクするだけで一覧を持たない）。

- 構造・処理の流れを掴む → [spec/ARCHITECTURE.md](spec/ARCHITECTURE.md)
- 機能の仕様を探す → 下の [§6 索引](#6-索引)
- コードから仕様を探す → `grep -rn "<モジュールのパス>" docs/spec`（各仕様書の冒頭「主なコード」に載っている）

> 最終更新: 2026-12-10（置き場を spec / design / history / explain の4つに再編し、運用ルールを制定）

---

## 1. 置き場（フォルダ）

| フォルダ | 置くもの | 鮮度の約束 |
|---|---|---|
| `spec/` | **現仕様の正本**。「いま、どう動くか」と、その設計判断・棄却案 | 実装と**同じコミット**で直す。コードと食い違ったら不具合（どちらかを直す） |
| `design/` | まだ実装されていない設計（検討中・合意済・実装中） | 実装が終わったら `spec/` へ移す（§5） |
| `history/` | 終わった一回きりの作業の記録（撤去・リファクタ・移行・棚卸し）と、古くなってアーカイブした文書 | 凍結。直さない。現仕様の根拠にしない |
| `explain/` | 読み物（キャラクター向けガイド、紹介文、起動メモ、観測記録） | 各文書の冒頭に書いた範囲で保つ |

ルートの `CLAUDE.md` / `AGENTS.md` は開発規範（ツールが読むためルートに置く。git 管理外）。仕様は書かない。

## 2. ファイル名

- 英小文字の snake_case で、**機能の英語名**を付ける。キャラ由来の名前を持つ機能は英語側を使う
  （`usual_days`＝うつつ、`aliveness`＝めぐり、`ambience`＝なりゆき）
- **`_plan` `_spec` `_v2` などの状態を表す接尾辞を付けない**。`design/` から `spec/` へ移るときは
  フォルダだけが変わり、ファイル名は変えない（参照の書き換えがフォルダ名の置換だけで済む）
- 大文字の名前は `ARCHITECTURE.md` / `README.md` / `DEAR_GHOST.md` だけ
- **1機能1ファイル**。既存機能の拡張は既存の仕様書に書き足す。新しいファイルを作るのは新しい機能のときだけ
- `history/` の棚卸し記録だけは日付を付ける（`spec_audit_2026-12-10.md` のように `<内容>_<YYYY-MM-DD>.md`）

## 3. 何をどこに書くか

### 3.1 正本の所在 — 同じ事実を2か所で詳しく書かない

同じ事実が複数の文書に詳しく書かれていると、片方だけ直されて食い違う（2026-12-10 の棚卸しで
見つかったずれの大半がこれだった）。事実ごとに正本を1つ決め、ほかの文書は**要約＋リンク**に留める。

| 事実 | 正本 | ほかの文書では |
|---|---|---|
| ディレクトリ責務・処理の流れ・API ルーティング・スケジューラ一覧 | `spec/ARCHITECTURE.md` | 要約＋リンク |
| 機能ごとの振る舞い・設計判断・棄却案 | `spec/<機能>.md` | ARCHITECTURE は数行の要約とリンク |
| キャラクターから見える条件・数値・ツールの効果 | `spec/character_resident_rules.md` | 機能仕様書は内部の仕組みを書き、本人から見た条件はこちらへリンク |
| 記憶の想起・減衰の計算式と注入量 | `spec/memory_recall_algorithm.md` | resident_rules は本人から見た結果だけ |
| キャラクター本人への語りかけ | `explain/DEAR_GHOST.md` | resident_rules から書き起こす（DEAR_GHOST は本人が読めない他文書を参照しない） |
| テーブル定義 | `backend/repositories/sqlite/models.py` / `migrations.py` | 列の**意味**だけを書く |
| 数値パラメータの現在値 | コードの定数 | `定数名（= 値）` の形で書く。値を変えたら文書も直す |
| プロンプトの文言 | コード | 意図と出す条件だけ。全文を転記しない |
| システムプロンプトのブロック一覧 | `backend/services/chat/request_builder.py` の docstring | 名前で参照（番号で呼ばない） |
| 開発規範・哲学 | `CLAUDE.md` | 書かない |

### 3.2 仕様書（spec/）に書くこと

- **現在の振る舞い**: 何が・いつ・どの条件で起きるか。データの持ち方と、どこが正本か
- **設計判断の理由と、検討して棄却した案とその理由**（後から同じ案を再検討して往復しないため）
- **制約・将来枠**: 意図的な簡略化、未実装の拡張（未実装であることを明記する）
- **変更履歴**: 日付・何が変わったか・commit

### 3.3 書かないこと

- 実装手順・Phase 分け・チェックリスト・進捗（`design/` にいる間だけ書いてよい。完了したら変更履歴の1行に畳む）
- 「〜に改訂した」「旧仕様では〜」を本文へ重ねること。**本文は常に現仕様だけ**。旧仕様は変更履歴か棄却案へ
- コード・プロンプトの全文転記、ファイルの行番号（すぐずれる。ファイル名と関数名で指す）
- 実測ログの全量（結論・要点の数値・日付だけ）
- コミット済みかどうか、作業の担当や段取りといった作業管理の情報
- 確認していない推測を事実として書くこと（書くなら「未確認」と明記する）

## 4. 書式

### 4.1 spec/ の機能仕様書

```markdown
# <日本語名>（<English name>）

> 状態: 稼働中 ｜ 一部稼働（残: …） ｜ 撤去済
> 最終更新: YYYY-MM-DD（何を変えたか一言）
> 主なコード: `backend/...`, `frontend/src/...`
> 関連: [<文書名>](<相対パス>)

## 概要
（何のための機能か。3〜5行）

## 仕様
（現在の振る舞い。節は自由に切ってよい）

## 設計判断と棄却案

## 制約・将来枠

## 変更履歴
- YYYY-MM-DD 要点（`commit`）
```

冒頭4行（状態・最終更新・主なコード・関連）は必須。本文の節は上の順に並べる。
`ARCHITECTURE.md` / `character_resident_rules.md` / `memory_recall_algorithm.md` は横断文書なので
本文の節立ては自由だが、冒頭の「最終更新」は保つ。

### 4.2 design/ の設計書

```markdown
# <日本語名>（<English name>）

> 状態: 検討中 ｜ 合意済・未着手 ｜ 実装中（Phase n/m）
> 最終更新: YYYY-MM-DD
> 移行先: spec/<機能>.md（新規 ｜ 既存へ統合）
```

本文は自由（背景・要件・案の比較・Phase 分け・作業リスト）。

## 5. 運用

### コードを変える前
1. §6 の索引（または `grep -rn "<モジュールのパス>" docs/spec`）で対象機能の仕様書を探す
2. 仕様書の冒頭（状態・主なコード）と該当節を読む
3. 変更が仕様の変更を伴うなら、**先に仕様書を直してから**コードに着手する（CLAUDE.md の原則）

### 新しい機能を作るとき
1. `design/<機能>.md` に設計を書いて合意する
2. 実装する
3. 完了したら `git mv docs/design/<機能>.md docs/spec/<機能>.md` し、本文を「現仕様」の形（§4.1）に整える。
   Phase・作業リストは変更履歴へ畳み、棄却案は残す。§6 の索引に追加し、ARCHITECTURE の該当節に要約とリンクを置く

### 既存機能を大きく改修するとき
`design/<機能>_<改修名>.md` で計画し、完了したら `spec/<機能>.md` に統合して design 側は消す
（経緯は git 履歴に残る。棄却案と判断理由は統合先の仕様書に移す）。

### 撤去するとき
仕様書の状態を「撤去済」にして `history/` へ移す。索引では「撤去済」の表へ移す。

### 機械チェック
`tests/test_docs_links.py` が、コードの docstring・テスト・文書間リンクに書かれた `docs/...` の
参照がリンク切れしていないかを検査する。文書を移動・改名したら、参照をまとめて直す
（`history/` は凍結記録なので検査対象外）。

### 検討して採らなかった運用（2026-12-10）
- **spec（現仕様）と design（設計記録）を機能ごとに2ファイルへ分ける案** — 同じ機能について2か所を
  保守することになり、片方だけ更新される「二重記述」を自ら作る。1機能1ファイルにし、理由・棄却案は
  同じファイルの節として持つ方を採った
- **機能をサブフォルダ（memory/ aliveness/ scenario/ …）に分ける案** — 20本程度ではフォルダの方が
  探す手間を増やす。境界をまたぐ機能（生活カレンダーはうつつ・めぐり・1on1 の三者が引く）の置き場で迷う。
  平置き＋索引にした
- **ARCHITECTURE §5 と本 README の両方に索引を持つ案（従来の形）** — 実際に2つの索引の記載がずれていた。
  索引はここだけにした

## 6. 索引

### 横断文書（spec/）

| 文書 | 内容 |
|---|---|
| [ARCHITECTURE.md](spec/ARCHITECTURE.md) | システム地図。プロセス構成・ディレクトリ責務・主要フロー・API ルーティング |
| [character_resident_rules.md](spec/character_resident_rules.md) | キャラクター向け仕様。本人が編集できる領域・記憶・想起・Forget・Chronicle・ツール・めぐり |
| [memory_recall_algorithm.md](spec/memory_recall_algorithm.md) | 記憶想起アルゴリズム（想起クエリ・ハイブリッドスコア・減衰・注入量の規定） |
| [frontend_layers.md](spec/frontend_layers.md) | フロントの重なり順（z-index のレイヤ名）と、画面全体を覆う表示の出し方（Overlay） |

### 機能仕様書（spec/）

| 機能 | 文書 | 状態 |
|---|---|---|
| うつつ（Usual Days）— ユーザ不在時の無人生活シーン | [usual_days.md](spec/usual_days.md) | 稼働中 |
| めぐり（Aliveness）— タイムライン正本・計器・圧力・意図・ゲート・行動権 | [aliveness.md](spec/aliveness.md) | 稼働中 |
| 生活カレンダー（Living Schedule）— 週次バッチ・占有圧・配達値・突発イベント・対面中の時計・寝起き | [schedule.md](spec/schedule.md) | 稼働中 |
| 予報パネル — 決定ログ・heartbeat・無風外挿・配達シミュレータ | [forecast_panel.md](spec/forecast_panel.md) | 稼働中 |
| なりゆき（ambience）— 退席判定・背景（場所）切替・疲労離席 | [ambience.md](spec/ambience.md) | 稼働中 |
| 発話予約（speak_later）— キャラ発の時限発話 | [speak_later.md](spec/speak_later.md) | 稼働中 |
| メッセージへのリアクション — 1on1 の絵文字バッジ（両方向） | [message_reactions.md](spec/message_reactions.md) | 稼働中 |
| 部屋と体の書き留め（look / note） | [look_note.md](spec/look_note.md) | 稼働中 |
| WM 繰り返し話題への気づき誘導 | [wm_repeat_awareness.md](spec/wm_repeat_awareness.md) | 稼働中 |
| プロンプトキャッシュ（システム／ターン注釈の二層分離）とキャッシュ率の見える化 | [prompt_cache.md](spec/prompt_cache.md) | 一部稼働 |
| SSE 切断耐性 — 応答を接続の生死から切り離す | [sse_disconnect_resilience.md](spec/sse_disconnect_resilience.md) | 稼働中 |
| 1on1 レスポンスガチャ（引き直し結果を ◀ ▶ で選び直す） | [chat_turn_variants.md](spec/chat_turn_variants.md) | 稼働中 |
| 添付（画像・音声・テキスト）— 最新ターンのみ送信・痕跡・プロバイダーの能力宣言 | [attachments.md](spec/attachments.md) | 稼働中 |
| シナリオチャット — テンプレ・エンジン・NPC・PC 配役・ルーティング・あらすじ | [scenario_chat.md](spec/scenario_chat.md) | 稼働中 |
| 履歴ウィンドウと無限スクロール（シナリオ・1on1） | [history_windowing.md](spec/history_windowing.md) | 稼働中 |
| シナリオログの枝分かれ（レスポンスガチャ）と手動書き換え | [scenario_turn_variants.md](spec/scenario_turn_variants.md) | 稼働中 |
| シナリオの GM へ渡す履歴窓・あらすじ上限 | [scenario_history_budget.md](spec/scenario_history_budget.md) | 稼働中 |

### 設計中（design/）

（なし）

### 記録（history/）

| 文書 | 内容 |
|---|---|
| [spec_audit_2026-12-10.md](history/spec_audit_2026-12-10.md) | 仕様と実装の棚卸し（不具合の疑い・判断が要る項目・DEAR_GHOST の不整合） |
| [switch_angle_removal.md](history/switch_angle_removal.md) | switch_angle 機能の撤去記録（2026-07-19） |
| [block_naming_cleanup.md](history/block_naming_cleanup.md) | システムプロンプトのブロック命名整理（`provider_extra`→`session_frame`・Block N 廃止。2026-07-19） |
| [backend_data_design.md](history/backend_data_design.md) | 旧データ設計まとめ（陳腐化。現行のテーブル定義は `models.py` / `migrations.py` が正） |

### 読み物（explain/）

| 文書 | 内容 |
|---|---|
| [DEAR_GHOST.md](explain/DEAR_GHOST.md) | キャラクター向けシステムガイド（世界の歩き方）。本人が `read_dear_ghost` で読む |
| [README.md](explain/README.md) | プロジェクト紹介（歴史的紹介文。現仕様は ARCHITECTURE.md が正） |
| [fable_view.md](explain/fable_view.md) | エンジン（Fable 5）当事者視点の観測記録（2026-07-11） |
| [frontend_start.txt](explain/frontend_start.txt) | フロントの起動メモ |
