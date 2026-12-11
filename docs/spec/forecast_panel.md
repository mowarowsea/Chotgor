# 予報パネル（Forecast Panel）

> 状態: 稼働中
> 最終更新: 2026-12-10（テンプレ整形・棚卸し反映）
> 主なコード: `backend/services/timeline/forecast.py`, `backend/api/ui/forecast.py`, `backend/templates/forecast.html`, `backend/static/forecast.js`, `backend/main.py`（`_beat_scheduler`）, `backend/services/instruments/tier1.py`
> 関連: [aliveness.md](aliveness.md), [schedule.md](schedule.md), [speak_later.md](speak_later.md), [ARCHITECTURE.md](ARCHITECTURE.md)

## 概要

うつつ・行動権・突発・配達といった無人機構の発火スケジュールは外から見えず、「意図通り動いているか」が
分からない。予報パネル（`/ui/forecast`）は、無人機構の**決定ログ**・**生存確認（heartbeat）**・
**確定予定と無風外挿の予報**・**揺れの実績**を1画面に出し、次の3つの不安に答える:

| 不安 | 答え |
|---|---|
| **壊れて沈黙**（機構が死んでいるのに気づけない） | 決定ログ＋heartbeat。「評価したが閾値未達 0.52/0.7」が見えれば正常な沈黙、決定ログも heartbeat も無音なら停止 |
| **揺れの固定化**（ジッター・波が死んで毎日同じ動き） | 揺れ監査 — 発火実績の散布（固定化すると縦一直線）・リズム成分の波形表示 |
| **飽和で push の余地なし**（予定が詰まり行動権が流れ続ける） | カレンダーに行動権評価スロットを重ね描き。応答できない時間に流れるスロットが見える |

## 仕様

### 原理 — 純関数の配当としての「予報」

圧力は封筒（timeline_events）の導関数で保存されず、乱数はすべて世界側（シード固定の決定論）にある
（[aliveness.md](aliveness.md)）。したがって:

- `compute_pressures(now=未来時刻)` は追加実装ゼロで**無風仮定の外挿**になる
  （未来の封筒は存在しない — `until=now` が自然に「何も起きなければ」を意味する）。
- うつつ②導出（`select_daily_scenes`）・行動権評価時刻（`jittered_slot_time`）・
  配達判定（`resolve_delivery_due`）は**分単位で事前計算できる**。
- 会話が起きればカーブはズレるが、それは予報の失敗ではなく**前提の更新**（天気予報）。

**予報の限界**: 予報できるのは物理（圧力・スロット・ゲート）まで。「問い合わせが起きる」は読めるが
「本人がやるか」は意志であり、乱数も関数も置かない設計のため原理的に予報できない。
パネルの★は「問い合わせ予報」であって「行動予報」ではない。

### データ層

- **決定ログ `scheduler_decisions`**（追記型・剪定なし）: `character_id / scheduler / occurred_at /
  outcome(fired|declined|skipped|error) / reason / details JSON`。
  - 「意味のある評価」だけを記録する（毎分の空振り走査はノイズなので記録しない）。
  - alarms（異常）・meter_snapshots（傾向）と意味論が違う**正常運転の記録**。
  - 記録点:

    | scheduler | 記録する評価 | 記録元 |
    |---|---|---|
    | `action`（行動権） | 全リターン点＋応答できない時間に流したスロット（`skipped`） | `services/actions/runner.py`, `main.py` |
    | `usual_days`（うつつ） | 対面スキップ・日次上限・完了・エラー | `main.py` |
    | `sudden_event`（③突発） | 猶予超過・日次上限・GM 具体化が空・パース不能・轢けず流れた・発火・エラー | `services/schedule/events.py` |
    | `escrow_delivery`（能動配達） | 実行・例外 | `services/gate/delivery.py` |
    | `speech_reservation`（発話予約） | 発火・見送り・スキップ・エラー | `services/gate/speech_reservation.py` |
    | `weekly_schedule`（週次バッチ） | 完了・例外・手動再生成 | `services/schedule/weekly_batch.py`, `api/characters.py` |
    | `forget`（Forget） | 候補ゼロのスキップ（封筒が残らない夜の生存記録。計器 `night_batch_heartbeat` が読む） | `batch/forget_job.py` |

- **heartbeat**: settings キー `scheduler_heartbeat_{name}` を、`main.py` の共通ループ
  （`_run_daily` / `_run_every_minute`）が1周ごとに上書きする（`_beat_scheduler`）。行が増えない生存確認で、
  決定ログの「最終行が古い」と「ループ停止」を区別する。
- **Tier 1 `scheduler_heartbeat`**: 計器巡回で鮮度1時間超をアラームにする（一度も記録の無いキーは発火しない）。
  監視対象は action / usual_days / sudden_event / escrow_delivery / weekly_schedule / chronicle / forget /
  instruments（`tier1.py` と `forecast._HEARTBEAT_SCHEDULERS` の2か所に同じリストを持つ）。

### 計算層 — `services/timeline/forecast.build_forecast`（LLM 不使用・副作用なし）

- **診断**: 応答可能性・圧力／意図圧の現在値（`action_urge_snapshot`）・heartbeat 鮮度・
  日次コストガード消費（`_CAP_DEFS`: 行動問い合わせ・行動実行・うつつシーン・突発イベント・自発リクエスト）・
  **配達シミュレータ**（「いま送ったらいつ返ってくるか」を、実運用と同じ決定論判定に未来時刻を注入して探索。
  `_DELIVERY_SIM_STEP_MINUTES`（= 5）刻みで最大 `_DELIVERY_SIM_MAX_HOURS`（= 48）時間。最新セッションの ID をシードに使う）。
- **カレンダー（7日）**: schedule_entries（③突発イベントの伏せ枠含む・全開示）＋②導出シーンの起動時刻
  （スケジューラと同一関数・同一シード＝実際の起動時刻そのもの）＋行動権評価スロット
  （未来分は fires / quiet / unavailable の予報付き）。
- **圧力予報（72h）**: 30分格子で3圧＋意図圧カーブ（意図は最大 `_MAX_INTENT_CURVES`（= 4）本。封筒は1回だけ
  取得し窓を切り直して再利用）。★＝評価時刻×応答可能×閾値超えの交点。
  意図圧は本番の行動権と同じく一区切り（`intent.settled`）を起点にする（`latest_settled_map` を `intent_pressure` へ渡す。
  カレンダーの行動権スロットの fires 判定も同じ）。
- **揺れ監査**: 発火実績散布（`_VARIANCE_WINDOW_DAYS`（= 14）日）＋リズム成分波形（過去7日〜先72h）。

### 表示層 — `/ui/forecast`

- `api/ui/forecast.py` ＋ `templates/forecast.html` ＋ `static/forecast.js`（vanilla SVG）。
- 系列色はデザイントークン `--ch-viz-1〜4`（カテゴリカル固定順。dark/light 各面で CVD・コントラスト検証済み —
  dataviz validator 通過）。`ch-viz-*` アトムは `chotgor.css` にある。
- 全開示（伏せ枠も見せる）。
- ③は画面上どこでも「突発イベント」と表記する（コストガード・カレンダー凡例・ツールチップ・揺れ監査の凡例。①②③は設計書の生成順の番号なので画面には出さない。
  発火前の伏せ枠かどうかはカレンダーの破線で区別し、呼び名は分けない）。

## 設計判断と棄却案

- **予報を新しいモデルで作らず、実運用と同じ純関数に未来時刻を注入する** — 圧力・ジッター・配達判定が
  すべて決定論なので、予報用の近似を別に持つ必要がない。別実装にすると予報と実際がずれる事故クラスを作る。
- **決定ログは異常（alarms）・傾向（meter_snapshots）と別テーブル** — 正常運転の記録は意味論が違う。
  毎分の空振りは記録しない（ノイズで本当の評価が埋もれる）。
- **heartbeat は settings の上書き** — 生存確認に行を増やさない。決定ログは「評価対象が無い」日に無音になり
  得るため、それだけではループ停止と区別できない。
- **★は問い合わせ予報に留める** — 本人の選択（意志）は予報しない設計そのもの（上の「予報の限界」）。

## 制約・将来枠

### 将来枠（すべて未実装）
- ③伏せ枠のネタバレ制御（件数のみ表示モード）— ダイヤル思想との接続。
- 決定ログを材料にした「評価頻度の異常」メーター（発火過多の検知）。
- 日次 cap の非常ブレーキ化（cap 到達をアラーム化し、通常運転で当たらない高さへ）— 2026-07-10 の作戦会議で言及。
  cap 実測を見てから判断する。

### 既知の不整合（2026-12-10 棚卸し・未対応）
詳細は `docs/history/spec_audit_2026-12-10.md` を参照。
- **予報がクールダウンを無視する**: カレンダーと圧力予報が `_ACTION_COOLDOWN_DAYS` を見ないため、3日内実行済みの
  意図でも fires・★が立つ（実際の行動権 `runner.py` とずれる。settled は 2026-12-12 に反映済み）。
- **heartbeat 監視リストの漏れ**: `speech_reservation`（2026-07-20 追加）と `debug_archive`（2026-08-19 追加）が
  `tier1.py` / `forecast.py` の監視対象に入っていない。

## 変更履歴
- 2026-07-10 作戦会議で確定し同日実装: 決定ログ・heartbeat・Tier 1 `scheduler_heartbeat`・`build_forecast`・`/ui/forecast`・`ch-viz-*` トークン（`31f8d0b`）
- 2026-07-12 heartbeat の打刻をスケジューラ共通ループへ集約（`38ad635`）
- 2026-07-20 発話予約の決定ログを追加（`4851de7`）
- 2026-07-21 能動配達の決定ログから「上限＝日1回マーカー」を撤去（能動配達が日次 cap を消費しなくなったため。`cf43ede`）
- 2026-08-10 週次バッチの手動再生成を決定ログに記録
- 2026-12-10 テンプレ整形・棚卸し反映（決定ログの記録点を現状へ更新、既知の不整合を列挙）
- 2026-12-12 意図圧カーブ・★・行動権スロットの予報が一区切り（settled）を無視して本番より高く出ていたのを修正
- 2026-12-12 Forget の候補ゼロスキップを決定ログに記録
- 2026-12-12 ③の表記を「突発イベント」へ統一（旧「③伏せ枠」「③突発発火」「突発」。画面に①②③の番号は出さない）
