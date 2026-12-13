# WM 繰り返し話題への気づき誘導（WM Repeat Awareness）

> 状態: 稼働中
> 最終更新: 2026-12-10（テンプレ整形・棚卸し反映）
> 主なコード: `backend/services/memory/working_memory_manager.py`（`find_similar_closed_threads`）, `backend/batch/chronicle_job.py`（`run_chronicle` / `_format_similarity_hints` / `_PROMPT_TEMPLATE`）
> 関連: [memory_recall_algorithm.md](memory_recall_algorithm.md)（heat 想起・relevance のスケール・時間減衰の共通数式）, [character_resident_rules.md](character_resident_rules.md) §6（Chronicle の入力）

## 概要

Chronicle（夜間の棚卸し）で、Open のまま抱え続けている task/topic スレッドが、実はもう
Close 済みのスレッドと同じ話題ではないかに**本人が気づくための材料**を出す機能。
「同じ話題を繰り返さない」という強制ルールは入れず、close するかどうかは本人が決める
（CLAUDE.md「記憶の取捨選択・整理はキャラクター自身が行う」）。
embedding で拾える直接の重複は機械検出（施策 A）、拾えない「メタ認識と個別事象のリンク不足」は
プロンプトでの内省誘導（施策 B）で扱う二段構え。

## 仕様

### 施策 A: Open × Close 類似度チェック（機械検出）

- Chronicle の `run_chronicle` は、Open スレッドを取得した直後に、Open な `task` / `topic` スレッド
  1本ずつについて `WorkingMemoryManager.find_similar_closed_threads` を呼ぶ。
- 検索クエリは Open 側スレッドの index テキスト（**summary＋最新ポスト**）。LanceDB の
  `working_memory_threads` から `type ∈ {task, topic}` かつ `is_open = 0` を検索し、SQLite 上でも
  Close 済みであることを確かめる。
- `relevance = distance_to_similarity(distance) = (1 + cos) / 2` が
  `DEFAULT_SIMILAR_CLOSED_MIN_RELEVANCE`（= 0.82）以上のものを、relevance 降順で `top_k`（既定 1）件返す。
- 見つかった組み合わせは、棚卸しプロンプトの「最近 Close したスレッド」の直後に
  「類似の疑いがある組み合わせ（機械判定・参考情報）」として載る。添え書きの意図は
  「機械判定なので当たっているとは限らない。本当に同じ話を Open のまま抱えているなら閉じ、
  誤検出ならそのままでよい」。
- 表示は `_format_similarity_hints` が作る。形は
  `[Open側ID](Open) summary` の下に `⇔ [Close側ID](Close済み・MM-DD(曜)) summary`。
  Close 日は `format.short_date` で整形し、日付が取れなければ `(Close済み)` だけにする。
  該当なしなら「（類似の疑いがある組み合わせはありません）」。
- **relevance の数値はプロンプトに出さない**（スコアを見せると本人の判断が引きずられるため）。
- **close は実行しない**。決定は本人の応答の `thread_updates.is_open` を通す。
- 検索の失敗（infinity 停止時の `EmbeddingError` など）は `run_chronicle` 側で握り、そのスレッドを
  飛ばして warning ログだけ残す。気づき誘導は補助であって棚卸しの前提条件ではない
  （`recall_working_memory_threads` は内部で例外を握るが、`_embed_query` の `EmbeddingError` はその外側で送出されるため）。

### 施策 B: プロンプト内省誘導

`_PROMPT_TEMPLATE` 冒頭の心構え（「棚卸しは足すだけの作業ではない。膨らんだ記述を削り、
決着したものを閉じ、重なったものをまとめる」）の直後に、次の趣旨の文言を置く。

- Open なスレッドの中に、Close 済みスレッドで結論が出ている話題や、「まだ言えていない」という
  同じ感覚だけを繰り返し書き足している話題が紛れていないか目を通す（下の「類似の疑いがある
  組み合わせ」も参考に）
- 過去に自分の行動パターン（先延ばし・繰り返しなど）に気づいたスレッドがあれば、そのパターンが
  いまの Open スレッド群に再び現れていないか振り返る。自分を責める必要はなく、閉じていいものは閉じる

### 確認範囲

close するかどうかは毎回本人の応答に依存するため、「この入力なら必ず close される」という決定論的な
テストは組めない。テストは「材料が正しく提示されること」までを保証範囲とする
（`tests/test_working_memory_manager.py` の `TestFindSimilarClosedThreads`: 閾値境界・Close 済み以外が
混ざらないこと・他キャラのスレッドを拾わないこと／`tests/test_chronicle_repeat_awareness.py`:
`_format_similarity_hints` の有無両方の出力と `run_chronicle` 統合）。実機での確認は夜間の Chronicle
（`chronicle_time` 既定 03:00）か、手動実行 API（`POST /api/inscribed_memories/{character_id}/chronicle`）で行う。

## 制約・将来枠

- 閾値 0.82 は1キャラ・9ペアの実測に基づく初期値。運用で調整する前提。embedding モデルを変えたら見直しが要る。
- メタ認識と個別事象のリンク不足は、施策 B（本人の振り返り）に委ねており機械検出はしない。

### 既知の不整合（2026-12-10 棚卸し・未対応）

詳細は `docs/history/spec_audit_2026-12-10.md` を参照。

- 棚卸しプロンプトの添え書きは「summary の意味的な近さだけを見た機械判定」と本人に説明しているが、
  実際の検索クエリは summary＋最新ポスト（`_PROMPT_TEMPLATE`）。

## 変更履歴

- 2026-08-21 調査・設計合意、同日 施策 A・B を実装（`b0cc74b`）。合わせて `tests/_ghost_model_helpers.py` の
  `working_memory_manager` フィクスチャの `recall_working_memory_threads` 既定戻り値を `[]` にした
  （MagicMock の既定戻り値は反復不能で、呼び出し側が TypeError になるため）。ARCHITECTURE の夜間バッチ節に一言追記
- 2026-08-30 Close 日の整形を chronicle_job ローカルの `_short_date` から共通ヘルパー `format.short_date` へ（`c8530e7`）
- 2026-12-10 テンプレ整形・棚卸し反映（コード全文転記を振る舞いの記述へ、検索クエリを「summary＋最新ポスト」と明記）
