# 予報パネル（Forecast Panel） — 移行前の設計判断と棄却案

> 状態: 移行前の判断のまとめ（2026-12-13 に仕様書の「設計判断と棄却案」節を丸ごと移した。以後の判断は1件1ファイル）
> 日付: 〜2026-12-13
> 仕様: [spec/forecast_panel.md](../spec/forecast_panel.md)
> 主なコード: `backend/services/timeline/forecast.py`, `backend/api/ui/forecast.py`, `backend/templates/forecast.html`, `backend/static/forecast.js`, `backend/main.py`（`_beat_scheduler`）, `backend/services/instruments/tier1.py`

- **予報を新しいモデルで作らず、実運用と同じ純関数に未来時刻を注入する** — 圧力・ジッター・配達判定が
  すべて決定論なので、予報用の近似を別に持つ必要がない。別実装にすると予報と実際がずれる事故クラスを作る。
- **決定ログは異常（alarms）・傾向（meter_snapshots）と別テーブル** — 正常運転の記録は意味論が違う。
  毎分の空振りは記録しない（ノイズで本当の評価が埋もれる）。
- **heartbeat は settings の上書き** — 生存確認に行を増やさない。決定ログは「評価対象が無い」日に無音になり
  得るため、それだけではループ停止と区別できない。
- **★は問い合わせ予報に留める** — 本人の選択（意志）は予報しない設計そのもの（上の「予報の限界」）。
