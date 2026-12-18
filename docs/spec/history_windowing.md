# 履歴ウィンドウと無限スクロール（History windowing）

> 状態: 稼働中
> 最終更新: 2026-12-18（自動の取り直しにキャラ一覧を追加）
> 主なコード: `backend/services/scenario_chat/serializers.py`（`response_key` / `scenario_turn_to_dict`）, `backend/repositories/sqlite/stores/scenario_store.py`（`list_scenario_turns`）, `backend/api/scenario_chat/sessions.py`, `backend/repositories/sqlite/stores/chat_store.py`（`list_chat_messages` / `_message_order`）, `backend/api/chat.py`（`_list_message_window`）, `backend/api/utils.py`（`message_to_dict` / `reasoning_parts`）, `frontend/src/components/ChatBubbles/ThinkingBlock.tsx`, `frontend/src/hooks/useAnchorScroll.ts`, `frontend/src/lib/scrollAnchor.ts`, `frontend/src/hooks/useInfiniteScrollTop.ts`, `frontend/src/hooks/useScenarioChat.ts`, `frontend/src/hooks/useMessageWindow.ts`, `frontend/src/components/ScenarioChatView/index.tsx`, `frontend/src/components/MessageList.tsx`, `frontend/src/App.tsx`, `frontend/src/lib/sessionSnapshot.ts`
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

0. **メッセージを指して開いたとき**（通知から。URL ハッシュの `/{メッセージID}`）— そのメッセージを 1 と同じ留め直しで上端へ寄せ、
   少しのあいだ枠で強調する。開いているセッションを指されたときも、そのメッセージが一覧に現れた時点で寄せる。
   ウィンドウより古くて一覧に無いメッセージは指せない（1 に落ちる）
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

### 8. 開いている画面の自動の取り直し（1on1）

キャラ発のメッセージは、ユーザの送信と関係なく届くことがある。能動配達の返信、`speak_later`、push（新規セッション）、
キャラのリアクションがそれにあたる。これらをリロードせずに画面へ出すため、1on1 の画面は自分で取り直す（`hooks/useAutoRefresh.ts`）。

- **タブが見えている間は 30 秒ごと**に、セッション一覧・キャラ一覧と、開いている 1on1 の直近ウィンドウ・リアクション一覧を取り直す。
  見えていないタブでは取り直さない。キャラ一覧は対面モードのため（別の端末やキャラ本人の `visit_user` で対面に入ると、
  メッセージだけ対面のものになり背景が付かない）。中身が変わったときだけ反映する
- **タブが見える状態に戻ったら（`visibilitychange` / `focus`）すぐ取り直す**。ntfy の通知から開いたときに、待たずに出るように。
  続けて起きた契機は 2 秒以内なら 1 回にまとめる
- **送信中は取り直さない**（楽観バブル・ストリーミングとの取り合いを避ける。リアクションの再取得と同じ）
- 直近ウィンドウに表示中に無い ID が無ければ反映しない（中身の同じ配列で再描画しない）。反映は §6 のマージ
- push の新規セッションは一覧に出るだけで、開いているセッションは切り替えない
- 新しいメッセージが増えると末尾 ID が変わるので、自動スクロールは §5 の 3 に従って最下端へ追従する
- シナリオのセッションは対象外（キャラ発のメッセージが単独で届く経路が無い）

### 7. エクスポート

表示中の一覧はウィンドウ内しか持たず、1on1 は reasoning も開いたぶんしか持たない（§9）ので、エクスポートダイアログを
開くときに `limit` 無しで**全件を取り直す**（シナリオ・1on1 とも `App.handleOpenExport`）。1on1 は reasoning も全件から組み直す。

### 9. reasoning の遅延取得（1on1）

1on1 の直近ウィンドウは、データ量の 8〜9 割を reasoning（想起した記憶・スケッチ）が占める
（2026-12-15 実測: 60 件で本文 1〜3 万字に対し reasoning 15〜19 万字）。開くときには中身を送らず、
推論ブロックを開いたときに 1 件ずつ取る。

- ウィンドウ取得（`GET /sessions/{id}?limit=`・`GET .../messages?before=&limit=`）は `reasoning` を載せず、
  代わりに `reasoning_parts: {"recall": bool, "sketch": bool}` を載せる（reasoning が無い行は載せない）。
  見出し（「想起した記憶」「スケッチ」）を中身なしで出すため。仕分けはフロントの `ThinkingBlock` と同じ
  （`(score: X)` で終わる行とスレッド行 `⟦thread⟧ ` が想起、それ以外の空でない行がスケッチ）
- 中身は `GET /api/chat/sessions/{id}/messages/{message_id}/reasoning` → `{reasoning}`。ブロックを最初に開いたときに取り、
  `reasoningMap` に足す（以後はスナップショットにも残る）
- `limit` 無しの全件取得（エクスポート・`/v1` 互換）、送信の完了・引き直し・枝の切替で返る行は、従来どおり `reasoning` を載せる

## 制約・将来枠

- ウィンドウ外にあらすじ境界がある場合、区切り線（`SynopsisDivider`）は表示されない。遡って読み込めば出る（仕様として許容）
- 1on1 の `GET /sessions/{id}` は `limit` 省略時に全件を返す経路を残している（`/v1` 互換層や既存テストのため）
- `anticipation`（シナリオのペイロードの 1.3%）はフロント未使用だが、将来 UI で使う可能性があるので API に残している
- シナリオの `reasoning` は遅延取得していない（下記「既知の不整合」）

### 既知の不整合（2026-12-10 棚卸し・未対応）

詳細は `docs/history/spec_audit_2026-12-10.md` を参照。

- **シナリオのターン一覧にも `reasoning` が載る** — `scenario_turn_to_dict` が `reasoning` を返す（2026-08-05 `becc89e` で
  スケッチ表示のため追加）。シナリオの指紋化は 1on1 の `reasoning` 問題より前に設計したため、本仕様には扱いが無い。
  2026-12-15 の実測では直近 60 ターンで reasoning 0.5〜4 万字（1on1 の 1/4 以下）なので、1on1 だけを遅延取得にして
  シナリオは保留した（[ADR](../adr/2026-12-15_lazy_reasoning_1on1.md)）

## 変更履歴

- 2026-07-31 シナリオ: `raw_response` → `response_key`、`sending` の早落とし＋送信の世代カウンタ、直近ウィンドウ＋「以前のやり取りを読み込む」ボタン（`c242abb`）
- 2026-07-31 シナリオ: 遡りをボタンから無限スクロール（センチネル＋`IntersectionObserver`）へ差し替え（`b0a11cd`）。当時の自動スクロールは「末尾ターン ID が変わったときだけ最下端へ」で、1on1 の `MessageList` は `scrollIntoView` を使っていた
- 2026-11-03 1on1 への横展開: `GET /api/chat/sessions/{id}?limit=`・`GET .../messages?before=&limit=`・`(created_at, rowid)` カーソル・`useMessageWindow`・`useInfiniteScrollTop`（`ScenarioChatView` から抽出）・スナップショットの `hasOlderMessages`。テストは `tests/test_sqlite_chat.py` と `tests/test_chat_api.py`
- 2026-12-10 1on1 とシナリオの自動スクロールを `useAnchorScroll` へ一本化。`scrollIntoView` を撤去し、開いた直後の起点の留め直し・出揃ったときの起点寄せ・生成中の最下端追従を共通化（`d507f28`）。本書をテンプレ整形し、旧題「シナリオ履歴の転送・描画コスト削減」（旧ファイル名 scenario_history_perf_plan）から改めた
- 2026-12-15 1on1 の画面が自分で取り直すようにした（§8）。キャラ発のメッセージがリロードなしで出る
- 2026-12-15 メッセージを指して開く（通知から）を自動スクロールの最優先に足した
- 2026-12-15 1on1 の reasoning を遅延取得に（§9）。エクスポートは 1on1 も常に全件を取り直す
- 2026-12-18 自動の取り直しでキャラ一覧も取り直す（対面モードの追従。タブ復帰で背景が付かなかった）
