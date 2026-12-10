# 履歴ウィンドウと無限スクロール（History windowing）

> 状態: 稼働中
> 最終更新: 2026-12-10（テンプレ整形・棚卸し反映。自動スクロールを useAnchorScroll 一本化に合わせて書き直し）
> 主なコード: `backend/services/scenario_chat/serializers.py`（`response_key` / `scenario_turn_to_dict`）, `backend/repositories/sqlite/stores/scenario_store.py`（`list_scenario_turns`）, `backend/api/scenario_chat/sessions.py`, `backend/repositories/sqlite/stores/chat_store.py`（`list_chat_messages` / `_message_order`）, `backend/api/chat.py`（`_list_message_window`）, `frontend/src/hooks/useAnchorScroll.ts`, `frontend/src/lib/scrollAnchor.ts`, `frontend/src/hooks/useInfiniteScrollTop.ts`, `frontend/src/hooks/useScenarioChat.ts`, `frontend/src/hooks/useMessageWindow.ts`, `frontend/src/components/ScenarioChatView/index.tsx`, `frontend/src/components/MessageList.tsx`, `frontend/src/App.tsx`, `frontend/src/lib/sessionSnapshot.ts`
> 関連: [scenario_chat.md](scenario_chat.md), [scenario_turn_variants.md](scenario_turn_variants.md), [chat_turn_variants.md](chat_turn_variants.md)

## 概要

長寿命のセッション（シナリオで数百〜千ターン超、1on1 で数百メッセージ）でも、開く・送る・枝を切り替える操作が
重くならないようにする。全件を毎回転送して作り直すのをやめ、

1. 履歴の API から重い本文（シナリオの `raw_response`）を落として指紋にし、
2. 画面には直近のウィンドウだけを取得・描画し、上端に近づいたら過去を自動で読み足す（無限スクロール）。

スクロール機構（無限スクロール・自動スクロール）はシナリオと 1on1 で共有し、取得層は画面ごとに持つ。

## 仕様

### 1. `raw_response` を指紋（`response_key`）に置き換える（シナリオ）

`raw_response` は「モデルが実際に何を出したか」のデバッグ記録で、フロントは表示に使わない。用途は等値比較だけ:

- レスポンスグループの畳み込み（`ScenarioChatView/index.tsx` の `gmGroupTailById`）
- 再生成・破棄・書き換えの対象となるレスポンス範囲の判定（`useScenarioChat`）

そこで API（`serializers.scenario_turn_to_dict`）は本文の代わりに短い指紋を返す。

```
response_key = sha1(raw_response.encode("utf-8")).hexdigest()[:16]   # None は None のまま
```

- DB 列 `scenario_turns.raw_response` は残す（デバッグ記録としての価値は変わらない）。落とすのは API だけ
- `None` と `""` は指紋でも別値になるので、比較の意味は全文比較と同じ
- フロントのレスポンスグループ ＝ 「ユーザ以外で `response_key` が同じ連続行」

### 2. レスポンス完了の時点で `sending` を落とす（シナリオ）

`turn_complete`（レスポンス連鎖が終わりユーザ入力待ちへ戻った合図）を受けた時点で `sending` を false にする。
後処理（`GET /turns` の整合性再取得・セッション再取得）は裏で走らせる。

`sending` を早く落とすとユーザがすぐ次を送れるので、**送信の世代カウンタ**（`sendSeqRef`）で、古い送信の後処理が
新しい送信の結果を上書きしないようにする。自動スクロールの「応答が出揃った」判定もこの `sending` の解除に乗る（§5）。

### 3. 履歴のウィンドウ取得

#### シナリオ

- `GET /api/scenario_chat/sessions/{sid}/turns?limit=N&before_index=M`
  - `before_index` 省略で末尾から N 件、指定時は `turn_index < M` の直近 N 件。どちらも**昇順の配列**
  - `limit` 省略時は全件（既存呼び出し・テストの互換）
- 「まだ上にあるか」は `取得件数 === limit` で近似する（ぴったり尽きたとき空振りの追加取得が 1 回起きるが実害はない）
- `POST /turns/activate` も `?limit=N` を受け、切替後の本線を同じウィンドウで返す（枝切替を 1 往復のまま保つ）
- ページ幅は `useScenarioChat.ts` の `TURN_PAGE_SIZE`（= 60）

#### 1on1

- `GET /api/chat/sessions/{id}?limit=N` が末尾 N 件を `messages` に載せ、`has_older_messages` を返す
  （セッションを開く 1 往復のまま）。`limit` 省略時は全件（エクスポート・`/v1` 互換層・既存テスト）。SPA は常に `limit` 付きで呼ぶ
- 遡りは `GET /api/chat/sessions/{id}/messages?before=<message_id>&limit=N` → `{messages, has_older}`
- 「まだ上があるか」は **N+1 件取って 1 件余るか** で厳密に出す（`api/chat.py _list_message_window`）
- カーソルは `(created_at, rowid)` の複合キー。`list_chat_messages(session_id, limit=, before_id=)` が複合キーで `<` を切り、
  並び順も同じ複合キー（`chat_store._message_order`）に固定する。`_tail_after_anchor`（最新ターン判定）と
  `delete_chat_messages_from`（以降削除）も同じ順を使い、ウィンドウと境界が食い違わないようにする
- 枝（variant）の復元は `created_at` を元の値のまま戻すので、同時刻の行が他に無い限り位置は変わらない
- ウィンドウがキャラ発話だけで埋まったとき（能動配達の連打等）は、枝ナビの起点ユーザ発話を
  `get_last_chat_message(role="user")` でウィンドウ外から引く。フロントの切替は、起点が表示中に無ければ表示を
  切替後の応答群で丸ごと置き換える（表示中はすべて起点より後ろなので）
- ページ幅は `api/chat.ts` の `MESSAGE_PAGE_SIZE`（= 60。シナリオと同値）

### 4. 無限スクロール（共有フック `useInfiniteScrollTop`）

- 履歴リストの先頭にセンチネル要素を置き、`IntersectionObserver`（root＝スクロールコンテナ、上方向に 600px 先読み）で
  可視化を検知して 1 ページぶん過去を取る
- `IntersectionObserver` は交差状態が**変化したとき**しか呼ばれない。1 ページ足してもセンチネルがまだ可視域にあると
  再発火しないので、`loading` を依存に入れて読み込み完了のたびに購読し直し、その場合も続けて伸ばす
- **前方追加の位置補正** — 発火時に「下端からの距離」（`scrollHeight - scrollTop`）と先頭要素の id を控え、
  先頭が変わった描画の直後（`useLayoutEffect`）に同じ距離へ戻す。先頭が変わらない更新（送信で末尾に増えた・
  読み込みが早期 return した）では控えたまま待ち、控えた先頭がリストから消えたら（別セッションへ差し替わった）捨てる
- 遡りのボタンは無い（自動読み込みだけ）

### 5. 自動スクロール（共有フック `useAnchorScroll`）

シナリオ（`ScenarioChatView`）と 1on1（`MessageList`）の自動スクロールは `hooks/useAnchorScroll.ts` に一本化している。
優先順に:

1. **開いた直後**（リロード・サイドバーからの切替。セッションごとに 1 回）— 一覧がそのセッションのものに
   描き替わるのを待って、直近の送信の**起点**を画面上端へ寄せ、`PIN_DURATION_MS`（= 3000ms）のあいだ毎フレーム
   位置を確かめて留め直す（`lib/scrollAnchor.pinAnchorToTop`）。後から画像・Markdown・推論ブロックの高さが伸びても
   古いターンが見えないように。ユーザが自分でスクロールを始めた時点（wheel / touch / キー / ポインタ）・起点が DOM から
   外れた時点・次のスクロール制御が始まった時点で解除する。生成中、または起点が無ければ最下端
2. **応答が出揃った瞬間**（`sending` が true → false）— その送信の起点を smooth で上端へ寄せる
   （`scrollAnchorToTop`）。長い応答を頭から読めるようにするため。起点が見つからなければ最下端
3. **それ以外** — 追従キー・末尾 id・`sending` が変わったら最下端へ追従する

起点の選び方だけが画面ごとに違う:

| | 開いた直後の起点 | 出揃ったときの起点 | 追従キー・方式 |
|---|---|---|---|
| シナリオ | 末尾 generation の先頭ターン（直前がユーザ発話ならそちら）。枝を持たない古い行では最後のユーザ発話（`helpers.findLatestSendStart`） | 送信開始時点の末尾より後に増えた最初のターン。ふつうはユーザ発話で、ターンを譲る・引き直しでユーザ発話が増えなかったときは最初の GM バブル（その直前がユーザ発話ならそちら） | 生成中の未確定バブル・`auto` |
| 1on1 | 最後のユーザ発話 | 最後のユーザ発話 | ストリーミング本文・待機中のキャラ・`smooth` |

- 依存は配列そのものではなく**末尾 id**。遡り読み込み（先頭への追加）や中身が同じ配列の差し替えでは最下端へ飛ばない。
  シナリオは空の未確定バブル配列を null に寄せて依存の同一性を保つ（送信後処理が空配列を毎回作り直すため、
  そのままだと「空 → 空」でも最下端へ飛び、出揃ったときの起点寄せが打ち消される）
- **スクロール位置（px）の退避・復元はしない**。px 値の復元は描画途中の高さに左右されて数ターン前を映してしまうため、
  常に直近の起点へ寄せる

### 6. 再取得時のマージ

- **シナリオ** — レスポンス完了後の整合性再取得は `mergeTurnWindow`。取得ウィンドウの先頭 `turn_index` を境に、
  それより古い表示中のターンは残す（更新が要るのは末尾側だけ。丸ごと差し替えると遡って読んだ履歴が送信のたびに畳まれる）。
  枝の切替は分岐点より後が巻き戻り前方の並びも変わりうるので、`applyTurnWindow` でウィンドウごとリセットする。
  手動書き換えは再取得せず、返ってきた行と繰り下げ量でローカルを差し替える（→ [scenario_turn_variants.md](scenario_turn_variants.md)）
- **1on1** — `mergeMessageWindow(prev, fresh)` 1 本（取得ウィンドウの先頭 ID が表示中にあればそれより手前を残す）。
  リロード復帰ではスナップショット（遡って読んだぶんを含む）を先に描き、API の直近ウィンドウをこのマージで重ねる。
  手前を残したときは `has_older` を上書きしない（サーバの答えはウィンドウ先頭に対するもので、表示の先頭とは別）。
  そのため `handleSelectSession` はウィンドウ状態のリセットを**別セッションへの切替時だけ**行う
- 1on1 の reasoning / ログ ID のマップは、遡って読んだぶんも `useMessageWindow` が足す
- スナップショット（`lib/sessionSnapshot.ts`）は `hasOlderMessages` を持つ。無い古い退避は「1 ページ以上あれば上がある」と
  みなし、API 応答で正す

### 7. エクスポート

表示中の一覧はウィンドウ内しか持たないので、エクスポートダイアログを開くときに `limit` 無しで**全件を取り直す**
（シナリオ・1on1 とも `App.handleOpenExport`。1on1 は手前が残っている＝`hasOlderMessages` のときだけ）。1on1 は reasoning も全件から組み直す。

## 設計判断と棄却案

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

## 制約・将来枠

- ウィンドウ外にあらすじ境界がある場合、区切り線（`SynopsisDivider`）は表示されない。遡って読み込めば出る（仕様として許容）
- 1on1 の `GET /sessions/{id}` は `limit` 省略時に全件を返す経路を残している（`/v1` 互換層や既存テストのため）
- `anticipation`（シナリオのペイロードの 1.3%）はフロント未使用だが、将来 UI で使う可能性があるので API に残している
- `reasoning` の遅延取得は未実装（上記「保留」）

### 既知の不整合（2026-12-10 棚卸し・未対応）

詳細は `docs/history/spec_audit_2026-12-10.md` を参照。

- **シナリオのターン一覧にも `reasoning` が載る** — `scenario_turn_to_dict` が `reasoning` を返す（2026-08-05 `becc89e` で
  スケッチ表示のため追加）。シナリオの指紋化は 1on1 の `reasoning` 問題より前に設計したため、本仕様には扱いが無い。
  1on1 で 80〜92% を占めた本文がシナリオでも載っている可能性があり、遅延取得の対象に含めるか判断が要る

## 変更履歴

- 2026-07-31 シナリオ: `raw_response` → `response_key`、`sending` の早落とし＋送信の世代カウンタ、直近ウィンドウ＋「以前のやり取りを読み込む」ボタン（`c242abb`）
- 2026-07-31 シナリオ: 遡りをボタンから無限スクロール（センチネル＋`IntersectionObserver`）へ差し替え（`b0a11cd`）。当時の自動スクロールは「末尾ターン ID が変わったときだけ最下端へ」で、1on1 の `MessageList` は `scrollIntoView` を使っていた
- 2026-11-03 1on1 への横展開: `GET /api/chat/sessions/{id}?limit=`・`GET .../messages?before=&limit=`・`(created_at, rowid)` カーソル・`useMessageWindow`・`useInfiniteScrollTop`（`ScenarioChatView` から抽出）・スナップショットの `hasOlderMessages`。テストは `tests/test_sqlite_chat.py` と `tests/test_chat_api.py`
- 2026-12-10 1on1 とシナリオの自動スクロールを `useAnchorScroll` へ一本化。`scrollIntoView` を撤去し、開いた直後の起点の留め直し・出揃ったときの起点寄せ・生成中の最下端追従を共通化（`d507f28`）。本書をテンプレ整形し、旧題「シナリオ履歴の転送・描画コスト削減」（旧ファイル名 scenario_history_perf_plan）から改めた
