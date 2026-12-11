# 発話予約（speak_later）

> 状態: 稼働中
> 最終更新: 2026-12-10（テンプレ整形・棚卸し反映）
> 主なコード: `backend/character_actions/later_speaker.py`（ツール・仕掛け側）, `backend/services/gate/speech_reservation.py`（発火ランナー）,
> `backend/services/gate/delivery.py`（`_deliver_session` 共用）, `backend/character_actions/context_tools.py`（露出）,
> `backend/services/schedule/awareness.py`（予約中の注入）, `backend/main.py`（`_speech_reservation_tick`）
> 関連: [aliveness.md](aliveness.md)（能動配達・行動権 push・日次コストガード）、
> [schedule.md](schedule.md)（availability・生活カレンダー・対面中の二つの時計）、
> [character_resident_rules.md](character_resident_rules.md)（本人から見た条件）、[forecast_panel.md](forecast_panel.md)

## 概要

キャラクターが 1on1 の会話中に「この時刻に、自分からこの会話に声をかける」という**発話予約**を
仕掛け、時刻が来たら Chotgor がキャラクター本人へ問い合わせて、その会話にキャラ発のメッセージが
増える機能。会話の中で本人が言った「またあとで」（「21時になったら結果教えるね」「夜にもう一回
声かける」）を、現実の時刻で本当に実行するための機構。

- ① キャラがツール `speak_later` で「何時何分に声をかける」を仕掛ける
- ② 毎分スケジューラが時刻到来を検知し、1on1 同等のヘッドレス生成で発話を落とす
- ユーザには ntfy 通知が飛ぶ（既存 `notify_character_spoke`）。画面はリロードで反映

「予約」は黒子（システム）側の語彙。キャラクター本人に見せる文言では「自分がやろうとしていること
（能動的な段取り）」として表現し、「予約」とは言わない。

## 仕様

### 要件（2026-07-20 合意）

1. キャラが任意のタイミングで**現在のチャットセッション**への時限発話を仕掛けられる
2. 仕掛けは ANTICIPATE のようなタグではなく **MCP/tool-use ツール**
3. 発話内容は仕掛け時に固定せず、**発火時に本人が生成**する（仕掛けに残すのは時刻＋用件メモ）
4. 指定時刻が offline（availability 不可）なら仕掛け時に**エラーを返す**
   （availability の上書きはしない。可能なら「予定を変えれば置けるよ」のヒントを添える）
5. キャラに見せる文言は「予約していた件」ではなく**「これをやろうとしていました」**の系統
6. **キャラ設定画面でオン・オフできる**（ユーザが意図しないリクエスト＝課金を発生させる機能のため、既定 OFF）
7. データは**新規テーブル**（intents に相乗りしない）
8. フロント反映は push 不要。通知（ntfy）→ ユーザがリロード、で足りる
9. 予約が入っている間は、キャラへの問い合わせプロンプトに
   「{時刻}になったら『{note}』をしようと思っている」という一文を注入する

### 命名

- **ツール名**: `speak_later` — 本人視点で意味が最も直截（あとで自分から話す）
- **和名は付けない** — 和名は機能群（うつつ・めぐり・なりゆき）に付ける流儀で、個々のツールには付けない
  （ユーザ裁定 2026-07-20）
- **内部命名は「予約（reservation）」** — 「予約」を避ける制約はキャラクターに見せる文言だけ（同裁定）。
  テーブル `speech_reservations`・時刻カラム `speak_at`

### 全体フロー

```
1on1 ターン中に本人が speak_later(at, note) を呼ぶ
  → バリデーション（機能有効 / 時刻解釈 / 未来 / horizon / 指定時刻の availability）
  → speech_reservations に pending 行（同一セッションの既存 pending は superseded に倒して置き直し）
毎分スケジューラ（main.py _speech_reservation_tick → run_pending_speech_reservations）
  → speak_at 到来済みの pending を走査:
      1. 発話先が失われた／トグル OFF → cancelled
      2. speak_at + 24h 超過 → expired
      3. availability 不可 → pending 維持（復帰後に遅延発火）
      4. 日次 cap 到達 → pending 維持（翌日に遅延発火）
      5. 発火確定: status=fired ＋ 日次カウンタ消費 を先に確定
  → 生成 = 能動配達（services/gate/delivery.py の _deliver_session）と同じヘッドレス経路:
      build_1on1_chat_request → OneOnOneRouter/Executor → キャラ発メッセージ保存
      → index → ntfy 通知 → scheduler_decisions 記録
```

### ① ツール `speak_later`（`character_actions/later_speaker.py`）

- **露出**: 1on1 専用（`origin=="real"` かつ `session_id` あり）かつキャラの機能トグル ON、
  かつ**対面中でない**（`context_tools.resolve_context_tool_names`。CONTEXT_TOOL_SPECS の
  reach_out / visit_user / override_schedule と同列。hint も同所から注入）。日次 cap に達していても
  露出は絞らない（コストは発火時）。
- **引数**:
  - `at`（必須）: `"HH:MM"`（次にその時刻が来る時点 — 今日 or 明日）または `"YYYY-MM-DD HH:MM"`。
    override_schedule と同じ流儀で 24時超え表記（`"25:30"`＝翌1:30）も受ける（`parse_speak_at`）。
    上限 `HORIZON_HOURS`（= 72）時間先まで。
  - `note`（必須）: 何を話そうとしているかの短いメモ（本人の言葉。発火時に本人へそのまま返る）。
- **バリデーション**（実行側）:
  1. トグル OFF / origin 不一致 / session なし → エラー文字列（露出とのタイムラグ対策。messenger.py と
     同じ二重ガード）
  2. 時刻が過去・パース不能・72時間超 → エラー文字列
  3. `check_availability(char, speak_at, usual_scene_running=False, sqlite=...)` が `available == False`
     → エラー文字列「{時刻} は『{reason}』の時間なので、声をかけられません」。生活カレンダー有効キャラ
     には「先に予定を動かせば置ける（override_schedule）」のヒントを添える。
     評価は予報パネルと同じ**無風仮定**で、うつつシーン進行中などの実行時状態は見ない。ただしキャラの
     現在の状態として持っている離席（`away_until` が指定時刻より後）と対面フラグは評価に効く。
  4. 同一セッションに既存 pending → **置き直し**（旧行を superseded、新行を作成。「やっぱり22時に
     する」を自然に許す。履歴は行として残る）
- **ツール結果**（「予約」を使わない）: 「{時刻}に自分から声をかける心づもりを置いた。時間が来たら
  この会話に戻ってくる」

### ② スケジューラと発火（`services/gate/speech_reservation.py`）

- `main.py` の `_run_every_minute(name="speech_reservation")` → `_speech_reservation_tick` →
  `run_pending_speech_reservations`。共通ループなので heartbeat `scheduler_heartbeat_speech_reservation`
  が自動で立つ。LLM 呼び出しは発火時のみ。
- `speak_at <= now` の pending を1件ずつ判定する（順序どおり）:
  1. **取り消し**: セッション削除済み・キャラ未解決・トグル OFF（仕掛け後にユーザが OFF にした。
     トグルは課金ガードなので発火側でも見る）・estranged・このセッションから退席済み →
     status=cancelled、決定ログ skipped。
  2. **期限切れ**: `speak_at + _EXPIRE_HOURS`（= 24）時間を過ぎても発火できていない →
     status=expired、決定ログ declined（黙って消さず記録に残す）。
  3. **availability 再評価**（実行時状態込み — うつつシーン進行中も見る）。不可なら発火せず pending 維持
     （置いたあとに予定が変わった／うつつシーン進行中。復帰後に遅れて発火）。毎分続く状態なので
     決定ログは残さない。
  4. **日次コストガード**: `spontaneous_initiative_daily_cap` の予算・カウンタを reach_out と共有
     （`initiative_cap_reached` / `consume_initiative`。キャラ自発のリクエストは経路を問わず1つの予算 —
     2026-07-11 裁定の延長）。到達日は決定ログ skipped を予約×日付ごとに1回だけ残し
     （`speech_reservation_cap_decision_{id}_{date}`）、翌日のカウンタリセット後に遅延発火する。
  5. **発火確定**: status=fired（`fired_at`）＋日次カウンタ消費を**生成より先に**確定し、それから生成する
     （生成失敗で毎分 LLM を叩き直さない。escrow の delivered-before-LLM と同思想。失敗は決定ログ error）。
- 決定ログ: `scheduler_decisions` kind=`speech_reservation`（fired / declined / skipped / error）。

### 発火時の生成（キャラクター問い合わせ原則）

能動配達 `_deliver_session` と同じ 1on1 SSE 等価経路（履歴・WM ブロック込み）で生成する
（`extra_annotation` と `require_pending=False` で「配達すべきユーザメッセージが無くても生成する」を共用）。
**合成注釈**を最終ユーザターン相当として LLM に渡し、**DB には保存しない**（時間差注釈と同じ
「LLM 渡しのコピーのみ」。画面にはキャラの発話だけが増える）。`build_reservation_annotation`:

- 定刻発火: 「（いま {HH:MM}。あなたはこの時間に『{note}』をやろうとしていた。ここからはあなたから
  声をかける番）」
- 遅延発火（speak_at から `_DELAYED_THRESHOLD_MINUTES`（= 10）分以上遅れたとき。毎分スケジューラの
  粒度では数分の遅れは定刻扱い）: 「（いま {HH:MM}。本当は {speak_at} に『{note}』をやろうとして
  いたが、都合がつかず今になった。ここからはあなたから声をかける番）」

**未配達メッセージとの合流**: 発火時にセッションへ未配達のユーザメッセージが残っていたら、escrow 配達と
同じ手順（時間差注釈＋`mark_messages_delivered`）で併せて配達し、合成注釈を末尾に添える（別々に2ターン
発生させない）。発火後は `escrow_ready_{session}` を掃除する（stale な復帰観測時刻が次回配達の
ジッターを飛ばさないように）。

### 予約中のプロンプト注入（自分の段取りの想起）

pending の予約がある間、本人の段取りとして一文を注入する:

> {speak_at} になったら「{note}」をしようと思っている。

- 注入先はターン注釈 `{block_schedule}`（見出し「## あなたの予定」）に相乗りする
  （`awareness.build_schedule_lines` → `_build_reservation_lines`。1on1・うつつ PC の両方に載る）。
  生活カレンダー無効キャラにも載る（予約行だけのブロックになる）。時刻は当日なら HH:MM、別日なら M/D HH:MM。
- 目的: 本人が自分の段取りを覚えている状態を作る。発火前に会話が動いたときの置き直し判断、
  「もうすぐ◯時だ」といった自然な言及、発火時の唐突さの緩和。
- 予約はセッションに紐づくが、注入はセッションを問わない（自分の段取りはどの場でも本人の頭の中にある）。
- fired / expired / cancelled / superseded になったら注入は消える。

### 対面中の扱い

対面中の時計の扱いは [schedule.md](schedule.md) §12（二つの時計）に従う。

- 対面中は `speak_later` を**露出しない**（同じ空間にいるなら「あとで」にする理由がない。ツールの時刻
  指定が外の時計か場の時計か、の曖昧さも生じない）。
- 対面中は予定ブロック `{block_schedule}` がブロックごと出ないため、**予約中の一文も注入されない**。
- 発火の挙動は変えない。対面前に仕掛けた予約が対面中に時刻を迎えた場合、対面中の availability は
  OnTime なので通常どおり発火する（眠ったままの対面中は offline なので pending のまま待つ）。

### コストガードとトグル

| ガード | 内容 |
|---|---|
| キャラ単位トグル | `characters.speak_later_enabled`（INTEGER, 既定 0=OFF）。キャラ編集 UI にチェックボックス。OFF ならツール非露出＋実行ガード＋発火時 cancelled |
| 日次 cap | `spontaneous_initiative_daily_cap` 共有（発火時に消費。仕掛け自体はコストゼロなので消費しない） |
| pending 上限 | 1件/セッション（置き直しで上書き）。キャラ全体の上限は設けない（セッション数と日次 cap が実質上限） |
| horizon | 72時間先まで |

### データ

新規テーブル `speech_reservations`（migrations.py にマーカー冪等のマイグレーション。定義の正は `models.py`）:

| 列 | 意味 |
|---|---|
| `id` | 予約 ID |
| `character_id` / `session_id` | 仕掛けたキャラと発話先の 1on1 セッション |
| `speak_at` | 発火予定時刻 |
| `note` | 何を話そうとしているか（本人の言葉） |
| `status` | pending / fired / expired / cancelled / superseded |
| `created_at` / `fired_at` | 作成時刻・発火時刻 |

`characters.speak_later_enabled INTEGER DEFAULT 0`。

MCP 経路（claude_cli）でツールを使えるよう、リポジトリの `.claude/settings.json` の permissions.allow に
`mcp__chotgor__speak_later` を載せている（CLI 起動時に作業ディレクトリへ毎回複製される）。

タイムライン封筒: 発火で保存されるキャラ発話は通常の `chat.message`（dual-write で封筒が載る）。仕掛け
行為自体は `tool_call_events`（ToolExecutor 集約）と scheduler_decisions に残るため、専用の封筒
event_type は作らない。

## 設計判断と棄却案

### 命名

| 案 | 棄却理由 |
|---|---|
| 和名「ころあい」等 | 個々のツールに和名は付けない方針（機能群に育ったら再検討） |
| キャラ向け文言での「予約」 | 外部サービス感が強い（ユーザ裁定）。内部命名・黒子側の表現は対象外 |
| 「約束」 | 相手との約束とは限らない（自分の段取りの場合もある） |
| `plan_return` | 「戻る」に限定される。同席中の数時間後にも使うので不正確 |
| `set_intention` | めぐりの意図（intents）と語彙衝突する |

### 設計

| 案 | 棄却理由 |
|---|---|
| タグ方式（`[ANTICIPATE_RESPONSE]` 型） | ANTICIPATE は副作用なしの独白。本件は状態を作る行為なので、inscribe 等と同じ「本人の行為＝ツール」に揃える。構造化引数・将来のキャンセル/一覧拡張もツールが素直 |
| 発話本文を仕掛け時に固定 | 発火までに起きたこと（ユーザの追加発言等）を無視した発話になる。発火時生成なら本人が状況を見て言葉を選べる（キャラクター問い合わせ原則とも整合） |
| `intents` テーブル相乗り | 意図は圧力導出で「いつか」拾われる経済。本件は「何時何分」の決定論で性質が異なる（ユーザ裁定・2026-07-20） |
| offline 時刻でも仕掛け可（availability 上書き） | 就寝中に発話→返信したら「寝てます」になる矛盾。仕掛け時エラーで返す（ユーザ裁定） |
| 新規セッションへ発火（push 型） | 要件は「現在のチャット」への発話。時限 push（reach_out の時刻指定版）は将来枠 |
| フロントへのリアルタイム push（SSE/WS） | 既存 UI に push 基盤がなく新設コストが大きい。ntfy 通知→リロードで足りる（ユーザ裁定）。将来枠 |
| cap 到達日はツール非露出（reach_out 方式） | 仕掛け自体はコストゼロで、コストは発火時。露出は絞らず発火側で cap を見る |
| 発火時のユーザ会話中ガード | escrow 能動配達も同種のレースを許容している。最悪でもターンが交錯するだけで、決定ログに残る。作らない |
| fired を生成の後に確定する | 生成失敗のたびに毎分 LLM を叩き直す。escrow の delivered-before-LLM と同じく先に確定する（2026-07-20 実装時） |

### 実装時の細部判断（2026-07-20）

- `at` の 24時超え表記を受ける: 本人が override_schedule の習慣で書いても弾かない。
- 取り消し（cancelled）の決定ログは outcome=**skipped**（物理で流れた扱い）。expired のみ declined。
- `{block_schedule}` の見出しを「## あなたの予定（生活カレンダーより）」→「## あなたの予定」へ中立化した
  （カレンダー無効キャラにも予約行が載るため）。

## 制約・将来枠

- 予報パネル週間カレンダーへの予約表示（未実装。未発火の突発イベントのネタバレ制御と同じ扱いの検討が必要 — note を
  ユーザに見せるかは本人の秘密性の論点）
- キャンセル・一覧ツール（未実装。`speak_later` の置き直しで代替）
- 時限 push（セッション外・reach_out の時刻指定版。未実装）
- フロントへのリアルタイム push 基盤（未実装）
- 専用の封筒 event_type（未実装・方針どおり）

### 既知の不整合（2026-12-10 棚卸し・未対応）

詳細は `docs/history/spec_audit_2026-12-10.md` を参照。

- **heartbeat が監視されていない**: `scheduler_heartbeat_speech_reservation` は立つが、Tier 1 計器
  （`instruments/tier1.py`）と予報パネル（`services/timeline/forecast.py` の診断ヘッダ）の監視対象に `speech_reservation` が入っていない。

## 変更履歴

- 2026-07-20 仕様書 draft（和名「ころあい」）（`ccf72c6`）→ 和名取り下げ・内部命名を reservation 系へ・
  予約中プロンプト注入を追加（`0816ee2`）
- 2026-07-20 実装（`4851de7`）。新規 `later_speaker.py`・`speech_reservation.py`、`_deliver_session` の共用化、
  `context_tools` / `tool_specs` / `executor` への追加、テーブル＋トグル UI、`.claude/settings.json` の許可。
  テスト `tests/test_later_speaker.py`・`tests/test_speech_reservation.py`・`tests/test_context_tools.py`・
  `tests/test_schedule_awareness.py`
- 2026-07-21 日次 cap を Spontaneous Initiative へ一本化（`cf43ede`）
- 2026-10-26 対面中は speak_later を露出せず、予約中の一文も予定ブロックごと隠す（`53ebbbb`）
- 2026-12-10 `docs/spec/speak_later.md` へ移動（`d2d7777`）。テンプレ整形: 全体フローを実装メモに合わせ
  （fired を生成の前に確定）、実装メモ・改修見積もり・テスト観点を本文と本履歴へ統合、対面中の扱いを追記
