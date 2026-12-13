# 履歴ウィンドウと無限スクロール（History windowing） — 移行前の設計判断と棄却案

> 状態: 移行前の判断のまとめ（2026-12-13 に仕様書の「設計判断と棄却案」節を丸ごと移した。以後の判断は1件1ファイル）
> 日付: 〜2026-12-13
> 仕様: [spec/history_windowing.md](../spec/history_windowing.md)
> 主なコード: `backend/services/scenario_chat/serializers.py`（`response_key` / `scenario_turn_to_dict`）, `backend/repositories/sqlite/stores/scenario_store.py`（`list_scenario_turns`）, `backend/api/scenario_chat/sessions.py`, `backend/repositories/sqlite/stores/chat_store.py`（`list_chat_messages` / `_message_order`）, `backend/api/chat.py`（`_list_message_window`）, `frontend/src/hooks/useAnchorScroll.ts`, `frontend/src/lib/scrollAnchor.ts`, `frontend/src/hooks/useInfiniteScrollTop.ts`, `frontend/src/hooks/useScenarioChat.ts`, `frontend/src/hooks/useMessageWindow.ts`, `frontend/src/components/ScenarioChatView/index.tsx`, `frontend/src/components/MessageList.tsx`, `frontend/src/App.tsx`, `frontend/src/lib/sessionSnapshot.ts`

- **着手時の実測（シナリオ、2026-07-31）** — 854 ターンのセッションで `GET /turns` が 2.65MB。内訳は `raw_response` 86.0%・
  `content` 8.7%・`anticipation` 1.3%・その他 4%。サーバ処理は 0.11 秒で、遅さは転送・`JSON.parse`・854 バブルの React 再構築。
  フロントはレスポンス完了直後・枝切替・セッション選択の 3 経路すべてで全件を取り直して丸ごと差し替えていた。
  体感症状は「所要時間が出たあとも『GM が考えています…』が 10 秒ほど残る」「枝切替が重い」「開くのがもたつく」。
  指紋化だけで 2.65MB → 約 370KB（1/7）
- **着手時の実測（1on1、2026-11-03）** — 最大セッションで 210 メッセージ / 約 750KB（シナリオは同時点で 1098 ターン / 約 2.9MB）。
  内訳の構造は同じで `reasoning` がペイロードの 80〜92%
- **棄却: `raw_response` を API から単純に削除** — グルーピングとレスポンス境界探索が壊れる。同一性の情報だけは残す必要がある
- **棄却: `generation_id` でレスポンスグループを判定** — 1 リクエスト内で GM が複数回呼ばれる（上限までループする）ため粒度が粗く、
  複数レスポンスが 1 つに畳まれる
- **指紋の衝突** — 別々の LLM 呼び出しがまったく同一のテキストを返すと同じ指紋になり、連続していれば 1 グループに畳まれる。
  全文比較でも同じ挙動なので退行ではない
- **棄却: `turn_complete` の到達をもってサーバ側で `done` を送る（後処理をなくす）** — 完了後の再取得は「ストリーム中に
  取りこぼした確定値をサーバの真値へ寄せる」役割があり、消すと整合性が落ちる。裏で走らせるだけにとどめる
- **棄却: レスポンス形状を `{turns, has_more}` に変える（シナリオ）** — 既存の呼び出し・テストを広く壊す。件数比較で代替できる
- **棄却: 仮想スクロール（react-window 等）** — 依存を増やす。ウィンドウ＋遡り読み込みで DOM 数は十分抑えられ、
  通信コストには効かない
- **棄却: 「以前のやり取りを読み込む」ボタン** — 初版はこれで実装したが、遡るたびにクリックが要るのが煩わしく無限スクロールへ
  差し替えた。自動読み込みが効いている間は押す機会がなく二重の導線になるので、ボタンは残していない
- **棄却: `onScroll` で `scrollTop` の閾値を見る** — 既存のヘッダー表示判定ハンドラに相乗りできるが、スクロールイベントが
  来ない状況（コンテンツ縮小・プログラムによる位置変更）で取りこぼす。`IntersectionObserver` なら状態変化そのものを見られる
- **共有したもの／しなかったもの** — 1on1 への横展開（2026-07-31 合意「共通化する。個別実装はなるべく薄く」）では、
  スクロール機構（センチネル・前方追加の補正・再購読）を `useInfiniteScrollTop` として `ScenarioChatView` から抽出して両画面で共有し、
  取得層（1on1 は `useMessageWindow`、シナリオは `useScenarioChat` の `applyTurnWindow` / `mergeTurnWindow` /
  `loadOlderScenarioTurns`）は共有しなかった。カーソルも API も違うので、共通化すると器だけ増える。
  自動スクロールも 2026-12-10 に `useAnchorScroll` へ一本化した（生成中の追従・出揃ったときの起点寄せ・開いた直後の留め直しを
  両画面で別々に書いていたため）。起点の選び方だけを各画面から渡す
- **1on1 のカーソルを `(created_at, rowid)` にした理由** — `chat_messages` に `turn_index` 相当の単調増加列が無く、
  `created_at` 単独では同時刻の衝突で境界が曖昧になる（`datetime.now()` 既定で、ユーザ発話と預かり通知のように続けて
  insert する行は Windows ＋ Python 3.12 以前の約 15ms 分解能で同時刻になる）。棄却: `(created_at, id)`（id は乱数 UUID なので
  同時刻の行が挿入順と無関係に並び、通知が発話の前に来る。レビューで差し戻し）、rowid 単独（枝の復元で再 INSERT すると末尾へ飛び、
  順序が created_at と食い違う）、offset（送信で末尾が伸びるたびにずれる）
- **1on1 の「まだ上があるか」を厳密にした** — シナリオの件数一致の近似ではなく N+1 件取りにした（新設 API なので形状を自由に決められた）
- **同じセッションの再選択でウィンドウをリセットしない** — リセットすると、手前を残したマージ後に `has_older` が false のまま固定され、
  センチネルもエクスポートの全件取得も効かなくなる（レビューで検出）
- **棄却: スクロール位置の退避・復元** — 横展開の当初は先頭メッセージの id を添えて「先頭が同じときだけ `scrollTop` を戻す」案で
  実装したが、並行して「開いたら常に直近の起点へ寄せ、後から伸びる高さでずれないよう留め直す（`pinAnchorToTop`）」方針に変わり、
  px 値の退避・復元そのものを撤去した。px 値の復元は描画途中の高さに左右されて数ターン前を映してしまう
- **保留（棄却ではない）: `reasoning` の遅延取得** — 折りたたみ（`ThinkingBlock` は完了メッセージでは既定で閉）を開いたときに
  初めて取りに行く。ログビューアが既に同じ形。1on1 のペイロードは 1/5〜1/10 になり件数ページングより効く可能性が高いが、
  共通化には寄与しないので後回しにした。上記を入れてもまだ重ければこちらを検討する
