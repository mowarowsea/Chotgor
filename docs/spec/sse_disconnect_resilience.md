# SSE 切断耐性（SSE disconnect resilience）— 応答を接続の生死から切り離す

> 状態: 稼働中（残: フロントの自動復帰など3件。「制約・将来枠」）
> 最終更新: 2026-12-10（テンプレ整形・棚卸し反映）
> 主なコード: `backend/lib/sse_runner.py`（`stream_sse`）, `backend/api/chat.py`（`stream_message`）, `backend/api/scenario_chat/stream.py`
> 関連: [ARCHITECTURE.md](ARCHITECTURE.md)（1on1 / シナリオの処理の流れ）

## 概要

1on1 とシナリオの SSE ストリームで、**クライアントが切断しても応答の生成と保存を最後まで完走させる**仕組み。
以前は生成の永続化が SSE 接続の生存に依存しており、接続が切れると LLM の課金だけが発生して応答が
DB に残らなかった。生成を独立タスクへ分離し、無通信時の heartbeat と切断の記録を加えた。
三つの対策は `lib/sse_runner.py` の `stream_sse` に集約され、1on1 とシナリオの双方が使う。

## 仕様

### 生成を接続から切り離す

- `stream_sse(make_source, label=...)` は、`(event_type, payload)` を吐く生成器を
  `asyncio.create_task` の独立タスク（`_pump`）で回し、結果を `asyncio.Queue` へ流す。SSE 送出側は
  キューを読んで `data: {...}` 行にするだけ
- クライアントが切断して送出側がキャンセルされても、**生成タスクはあえて cancel しない**。保存・ログ記録まで
  完走する。切断後は誰も await しないので、タスクは `_running_tasks` に強参照で握って GC から守る
- 生成中の例外は `logger.exception` で記録したうえで `error` イベントに変換して流す（ASGI 例外にしない。
  `uvicorn.error` は root へ propagate しないため、そうしないと traceback がファイルログに残らない）
- 生成処理はすべて `make_source` の中に閉じる（保存コードをジェネレータの外側に置かない）

### heartbeat

キューが空のまま `HEARTBEAT_SECONDS`（= 15 秒）経ったら `: ping\n\n`（SSE のコメント行）を流す。
沈黙で切られる確率そのものを下げる予防線。フロントの `parseSSEStream` は `data: ` で始まらない行を
読み飛ばすので、パーサ側の対応は要らない。

### 切断の記録

切断を検知し、**かつその時点で生成タスクが未完了のとき**だけ、`debug_logger.log_warning("sse_disconnect", ...)` で
warn を残す（`_log_disconnect`）。現リクエストの MAIN 行に `has_error` と理由が付くので、Logs 画面から
「どのリクエストで切れたか」を追える。生成完了後の切断は応答が保存済みなので記録しない。
記録の失敗で切断処理は壊さない。heartbeat の効果（まだ切れているか）を測る計器も兼ねる。

## 制約・将来枠

- **フロント側の自動復帰（未実装。当初案の D）**: 切断されると `setError` で終わる。サーバ側は完走・保存する
  ので、`done` を受け取らずにストリームが終わったらターン／メッセージを再取得すれば「戻ってきたら続きがある」
  になる。1on1（`useChat`）は再取得していない。シナリオは `handleScenarioSend` が完了後に `fetchScenarioTurns` を
  1回呼ぶが、切断直後はサーバ側タスクがまだ走っているので空振りする（遅延リトライが要る）
- **`uvicorn.error` がファイルログに出ない（未対応）**: 事故の切り分けでコンソールを見に行く必要があった。
  `setup_logging`（`lib/log_context.py`）で `uvicorn.error` を root へ流すかは別途判断
- **SQLite の同時書き込み（未対応）**: `create_engine`（`repositories/sqlite/store.py`）は WAL も `busy_timeout` も
  未設定。この事故の原因ではなかったが、うつつ・1on1・シナリオが同時に書きにいく構成である以上、ロック競合は
  潜在的なリスクとして残る

## 変更履歴

- 2026-08-05 事故（`c799f37d` ほか）を受けて実装。生成のタスク分離・heartbeat・切断の記録を `lib/sse_runner.py` に
  集約（`ff73341`）
- 2026-12-10 テンプレへ整形。切断の記録は生成未完了のときだけであることを明記
