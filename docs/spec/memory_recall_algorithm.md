# 記憶想起アルゴリズム（Memory Recall Algorithm）

> 最終更新: 2026-12-10（テンプレ整形・棚卸し反映）
> 主なコード: `backend/services/memory/manager.py`（`InscribedMemoryManager`）, `backend/services/memory/decay.py`, `backend/services/memory/working_memory_manager.py`（`recall_threads`）, `backend/services/chat_flow/preparation.py`（`prepare_context`）, `backend/services/chat/request_builder.py`, `backend/batch/forget_job.py`
> 関連: [character_resident_rules.md](character_resident_rules.md)（キャラクターから見た結果）, [wm_repeat_awareness.md](wm_repeat_awareness.md), [ARCHITECTURE.md](ARCHITECTURE.md)

この文書は、記憶の**想起・減衰の計算式と、プロンプトへの注入量**の正本である
（docs/README.md §3.1）。キャラクター本人から見た結果は
[character_resident_rules.md](character_resident_rules.md) が要約する。

Chotgor の記憶想起は、**セマンティック検索（意味的な近さ）**と**時間減衰を伴う重要度（鮮度と価値）**を
組み合わせたハイブリッド・スコアリング方式である。

---

## 0. 想起クエリの作り方（`chat_flow/preparation.py: prepare_context`）

想起クエリは **長期記憶（pre-recall）用** と **WM heat 想起用** の 2 本を作る。
どちらも「XML タグを除去し、末尾 `RECALL_QUERY_MAX_CHARS`（= 2000）文字だけを残す」点は共通で、
違いは **どこまでを材料にするか** だけである。

| クエリ | 材料 | 使い先 |
| :--- | :--- | :--- |
| `recall_query` | 最新の user メッセージのみ | `recall_with_identity`（長期記憶） |
| `wm_recall_query` | 直近 `WM_RECALL_CONTEXT_MESSAGES`（= 4）件のメッセージ（role 付きで連結）＋最新 user メッセージ | `recall_threads`（WM heat 想起） |

1on1・シナリオPC・うつつPC のすべてがこの合流点を通り、**文脈ごとの分岐は持たない**
（分岐するのは上表の 2 本だけ）。

- **WM だけ会話文脈を足す理由**: WM スレッドの index テキストは `summary + 最新ポスト`、すなわち
  **話題の単位**である。user の最新発話は「あいさー。」のような相槌だけのこともあり、単体では
  *いま何の話をしているか* を表さない（実測は「設計判断と棄却案」）。
- **長期記憶（IM）は最新発話のまま**: IM は *具体的なエピソード単位* で保存されており、クエリを
  長くすると複数話題の平均ベクトルになって「いま聞かれたこと」への追従が鈍る恐れがある。
- **末尾を残す理由（先頭ではなく）**: いま応答すべき最新の発話は必ず末尾にある。embedding モデルは
  モデル最大長を超えた入力を *先頭を残して* 切り捨てるため、長いクエリをそのまま渡すと
  「一番古い発話」でクエリしてしまう。
- **上限が要る理由**: うつつPC は `external_scenes.build_unified_pc_messages` が1日ぶんの全シーンを
  **単一 user メッセージ**として渡すため、クエリが数十万文字になりうる。infinity の入力上限
  （122,880 文字）を超えると HTTP 422 → `EmbeddingError` となる（2026-08-06 の事故。変更履歴）。
  1on1 の通常メッセージは上限を下回るため、この規則による挙動変化はない。

---

## 1. 長期記憶の想起（`InscribedMemoryManager.recall_inscribed_memory`）

1. **候補抽出**: LanceDB（`metric("cosine")`）でクエリに意味的に近い記憶を `top_k * 2` 件取る。
2. **時間減衰**: SQLite の各記憶の「4種類の重要度」と減衰起点から `decayed_score` を出す（§2）。
3. **ハイブリッド・リランク**:

   ```text
   semantic_similarity = 1 - distance / 2      （decay.distance_to_similarity）
   hybrid_score        = semantic_similarity * 0.5 + decayed_score * 0.5
   ```

   LanceDB の cosine 距離は `distance = 1 - cos` なので、`semantic_similarity = (1 + cos) / 2`
   （0〜1）になる。生のコサイン類似度そのものではない。
4. **アクセス情報の更新**: 選ばれた `top_k` 件の `access_count` だけを加算する。
   **`last_accessed_at` は更新しない。** 減衰の起点は `last_accessed_at or created_at` なので、
   ここを更新すると自動想起に引っかかり続けるだけの記憶が永久に忘れられなくなる。
   `last_accessed_at` が進むのは、Forget のフォールバック経路で削除されなかった候補だけである（§3）。

soft-delete 済みの記憶や、SQLite 側（正本）に存在しない記憶は結果から除外する。

### 1.1 自動想起は identity 枠と非 identity 枠の2本立て（`recall_with_identity`）

チャットの pre-recall は上記フローを **カテゴリで分けて2回**回す（`chat_flow/preparation.py` / `character_query.py`）。

| 枠 | 件数 | 目的 |
| :--- | ---: | :--- |
| `identity` のみ | 5 | 自己認識が話題との類似度勝負で毎回押し出されるのを防ぐ |
| `identity` 以外 | 5 | 通常の文脈想起 |

### 1.2 Power Recall との違い（`InscribedMemoryManager.power_recall`）

本人が呼ぶ `power_recall` は時間減衰によるリランクを行わず、記憶と会話履歴（`chat_turns`）を
意味的な近さだけで横断する。引用符で囲んだ語句の文字列一致検索（語句は `_LITERAL_MAX_PHRASES`（= 3）件まで）
もここで並行する。本人から見た仕様は [character_resident_rules.md](character_resident_rules.md) §4.3。

### 1.3 書き込み時の類似記憶上書き（`write_inscribed_memory`）

同一キャラクター・同一カテゴリ内で、新しい本文との **cosine 距離**が閾値未満の既存記憶があれば、
新規 ID を作らず in-place 上書きする（`LanceStore.find_similar_in_category`）。

| カテゴリ | 距離の閾値 | コサイン類似度に直すと |
| :--- | ---: | ---: |
| `identity` | 0.05 | 0.95 超 |
| その他 | 0.15 | 0.85 超 |

上書きされるのは本文・カテゴリ・各 Importance・`updated_at`。記憶 ID・`created_at`・
`last_accessed_at`・`access_count` は維持される（減衰起点が新しくならない点は「既知の不整合」）。
`force_insert=True` は類似検索を飛ばして必ず新規 ID で入れる（現在は Forget からは使っていない）。

---

## 2. 重要度と減衰（`InscribedMemoryManager.calculate_decayed_score`）

記憶の価値を4つの観点で評価し、それぞれ異なる半減期を持たせる。

| 重要度タイプ | 重み | 半減期 | 特徴 |
| :--- | ---: | ---: | :--- |
| **contextual** | 1.0 | 4日 | 文脈的価値。短期的に重要だが、すぐに古くなる |
| **user** | 0.8 | 10日 | ユーザーに関する情報。中期的に保持される |
| **semantic** | 0.6 | 20日 | 知識や概念。長期的に保持される |
| **identity** | 0.3 | 90日 | キャラクターのアイデンティティ。最も緩やかだが、**減衰はする** |

各重要度に指数減衰（$e^{-\lambda t}$、$\lambda = \ln 2 / 半減期$）を掛け、重み付き合計したものが
`decayed_score`。減衰の共通数式は `services/memory/decay.py: exp_decay`（WM の heat も同じ）。

```text
decayed_score =
  contextual_importance * exp(-ln(2) / 4  * days) * 1.0
+ user_importance       * exp(-ln(2) / 10 * days) * 0.8
+ semantic_importance   * exp(-ln(2) / 20 * days) * 0.6
+ identity_importance   * exp(-ln(2) / 90 * days) * 0.3
```

`days` は `last_accessed_at`（無ければ `created_at`）からの経過日数。
カテゴリ値ではなく4つの Importance 列そのものを減衰させるので、記憶のカテゴリは
「保存時の基本値の配分」（[character_resident_rules.md](character_resident_rules.md) §3.3）を通じてだけ効く。

### 2.1 WM スレッドの heat 想起（`WorkingMemoryManager.recall_threads`）

Open な `task` / `topic` スレッドを前景へ上げるスコアが heat である
（`emotion` / `body` / `relation` は固定注入なので対象外）。

```text
heat = importance × decay(elapsed_days, type) × relevance(query)
  decay     : type 別半減期（task=14日 / topic=3日）の指数減衰（§2 と同じ exp_decay）
  elapsed   : last_touched_at（なければ created_at）からの経過日数
  relevance : 1 - distance/2（decay.distance_to_similarity）= (1 + cos) / 2
```

| パラメータ | 既定 | 定数 |
| :--- | ---: | :--- |
| 返す件数 | 3 | `recall_threads(top_k=3)` |
| 候補取得数 | `max(top_k × 10, 30)` | `WM_RECALL_FETCH_MULTIPLIER`（= 10） / `WM_RECALL_FETCH_MIN`（= 30） |
| heat 下限 | 0.03 | `DEFAULT_WM_RECALL_MIN_HEAT`（= 0.03） |

`last_touched_at` が進むのは、ポストの追加と summary / atmosphere_tag / importance の更新
（本人のツール実行か Chronicle）のときだけである。

- **候補を広く取る理由**: ベクトル検索が返す順序は relevance 順であり heat 順ではない。
  `importance × decay` が高い（＝いま生きている）スレッドでも、相槌ターンでは relevance が伸びず
  近傍上位に入らない。WM の Open スレッドは数十本規模なので、全件近くを評価しても検索コストは無視できる。
- **heat 下限 0.03 の根拠**: relevance の値域は embedding モデルに大きく依存する。導入時（2026-08-26）の
  観測では、無関係で約 0.41、関連しても 0.55 前後に張り付いていた。旧 0.05 は実質
  `importance × decay ≥ 0.1` を要求する閾値として働き、topic（半減期 3 日）は 4 日ほど触れないだけで
  前景へ上がらなくなっていた。**閾値は embedding モデルの値域に依存する**ので、モデルを変えたら見直す。
  - 注: この 0.41 / 0.55 が `(1 + cos) / 2` のスケールの値か、生のコサイン類似度の値かは記録が
    残っておらず未確認（`(1 + cos) / 2` なら下限 0.5 を下回ることはない）。下限 0.03 自体は
    「切りすぎない」側の値として運用中。

### 2.2 embedding モデル

ベクトルは infinity（`http://127.0.0.1:7997`）などの embedding プロバイダーで作る。実際に使われるモデルは
`docker-compose.yml` の infinity 起動設定と Settings の embedding 設定で決まり、この文書では特定しない
（`repositories/embeddings.py` のコード上の既定値と、compose で起動するモデルが一致するとは限らない）。
モデルを変えたら、Settings UI の再インデックス（`LanceStore.reindex_all`）と、§2.1 の heat 下限・
[wm_repeat_awareness.md](wm_repeat_awareness.md) の `min_relevance` の見直しが要る。

---

## 3. Forget（忘却候補の抽出と昇華）— `batch/forget_job.py`

- **候補抽出**: `InscribedMemoryManager.get_forgotten_candidates` が `decayed_score` が閾値未満の
  アクティブ記憶をスコアの低い順に返す。メソッドの既定閾値は 0.3 だが、**夜間の Forget バッチは
  0.2 を渡す**（`run_pending_forget`）。1回で扱うのは最大 50 件（`limit=50`）。
- **ツール経路（tool-use 対応プロバイダー）**: `ask_character_with_tools` で候補を本人へ提示し、
  `carve_narrative` で inner_narrative へ昇華する機会を与える。ループが完走したら、**候補は全件
  soft-delete** される。この経路に「残す」選択肢は無く、`last_accessed_at` も更新しない。
  例外として、ループ中の `inscribe_memory` が類似判定（§1.3）で候補の ID を上書きした記憶（抽出時から
  `updated_at` か本文が変わったもの）は削除しない（`forget_job._was_rewritten`）。本人がいま刻み直した記憶を
  全件削除に巻き込まないため。
- **フォールバック経路（ツール非対応・ループ失敗）**: `[DELETE: ID, ...]` で明示された ID だけを削除し、
  それ以外の候補は `sqlite.recall_inscribed_memory` で `last_accessed_at` を現在へ進める（＝保持）。
- どちらの経路も、終わったらタイムライン封筒 `night.forget` を残す。

本人から見た流れは [character_resident_rules.md](character_resident_rules.md) §5。

### 3.1 Chronicle との関係 — `batch/chronicle_job.py`

Chronicle（夜間の棚卸し）は WM の整理と長期記憶への昇格（inscribe）を担い、処理済みメッセージは
`chronicled_at` でマークされる。Forget の候補抽出とは独立しており、Chronicle に渡す
「印象深い長期記憶30件」は `get_top_memorable(limit=30)`（`decayed_score` 降順）で選ぶ。

---

## 4. 記憶ブロックの注入量と圧縮方針

想起アルゴリズムが「何を選ぶか」を決めるのに対し、この節は **選んだものを
どれだけの分量でプロンプトへ載せるか** を規定する。

### 4.1 なぜ規定が要るか

記憶系ブロックの肥大は文脈を圧迫し、アテンションを劣化させる。2026-08-13 の実測では、1件あたりの長さが
月ごとに伸び、Close 済みを含む一覧が単調増加していた（数値は「設計判断と棄却案」）。そこで書き手側（§4.2）と
読み手側（§4.3）の両方で量を抑える。

### 4.2 書き手側の作法（キャラクターへの誘導）

Chotgor はキャラクターの記憶を直接編集しない。長さは **Chronicle プロンプトと
ツール description による誘導** で制御する。目安は以下（厳格な上限ではなく、
必要なら超えてよい旨を併記する）:

| 対象 | 目安 | 置き場所 |
| :--- | :--- | :--- |
| WM ポスト本文 | 200字 | `threader.POST_WORKING_MEMORY_THREAD_SCHEMA` / Chronicle |
| WM summary | 30字（Open/Close 共通） | 同上 |
| WM atmosphere_tag | 20字 | 同上 |
| inscribe content | 150字 | `inscriber.INSCRIBE_MEMORY_SCHEMA` / Chronicle |
| inner_narrative | 2000字（超えると `carve_narrative` の結果に overwrite での圧縮を促す一文が付く） | `carver._RECOMMENDED_NARRATIVE_LEN`（= 2000） |

**長期記憶（IM）と WM の役割分担**（長さより効く規定）:
IM は *印象・雰囲気・長期に残すエッセンス* を置く場所であり、具体的な出来事・
経緯・会話の引用は WM 側に置く。IM が「その日の日記」になっていると、
1件あたりが必然的に長くなり、かつ想起時のノイズにもなる。

### 4.3 読み手側の絞り込み（注入側の制御）

| 施策 | 実装 |
| :--- | :--- |
| Close 済みスレッドの行を短縮（`[id] (type) summary` のみ。atmosphere_tag・重要度を省く） | `request_builder._format_thread_index` |
| 一覧に載せる Close 済みを直近 N 本に制限し、省略本数を告知する | `WorkingMemoryManager.list_all_threads(closed_limit=...)`、`DEFAULT_CLOSED_INDEX_LIMIT`（= 30） |
| 省略分を本人が取りに行ける導線 | `read_working_memory_list` ツール（1回 既定50本・上限200本） |
| heat 想起は 3 件まで、かつ heat 下限未満を切る | `WorkingMemoryManager.recall_threads`（§2.1） |

一覧から Close 済みを省くのは「キャラクターの視界を奪う」施策になりうるため、
**省略本数の告知行**と**取得ツール**を必ずセットにする（存在は視界に入っている、
中身は必要なときに取りに行く、という形にする）。

### 4.3.1 時制アンカリング（表示に絶対日付を出す）

書いた瞬間の「今週」と読む瞬間の「今週」がズレる（deixis の固定漏れ）ことへの対策は、
「材料を見せる」（下表）と「書き方を決める」（規範は [character_resident_rules.md](character_resident_rules.md) §3.5）の二段構え。

| 施策 | 実装 |
| :--- | :--- |
| Open スレッドの一覧行に開始日（`MM-DD(曜)〜`）を添える | `request_builder._format_thread_index` |
| 固定注入・heat 想起の最新ポストに、書かれた日付を添える | `request_builder._format_thread_with_post` |
| スレッド dict に最新ポストの日時を載せる | `WorkingMemoryManager._thread_to_dict`（`latest_post_at`） |
| 日付整形の共通ヘルパー（当年は `MM-DD(曜)`、年またぎのみ `YYYY-MM-DD(曜)`） | `services/memory/format.short_date` |
| 現在時刻へ曜日を添える | `lib/time_awareness.compute_time_awareness` |
| 棚卸しプロンプトへ対象日を明示し、スレッド一覧へ開始日・ポスト日付を添える | `batch/chronicle_job`（`_target_date_label` / `_format_threads`） |
| 相対表現を日付で書くルール | Chronicle プロンプト＋`POST_WORKING_MEMORY_THREAD_TOOL_DESCRIPTION` |
| すでに書かれた相対表現を本人に直してもらう単発バッチ | `batch/retrace_job.run_retrace`（`POST /api/inscribed_memories/{id}/retrace`。運用者が手動で起動） |

- **Close 済みの行には日付を足さない。** §4.3 の方針どおり一覧は件数が増え続けるため、
  決着済みの話に情報を足さない。現在形の事実として誤読される汚染は Open 側でしか起きない。
- 曜日を添えるのは、「今週」「先週」のような**週単位の言い回し**を本人が絶対日付へ
  結び直すのに日付だけでは足りないため。

---

## 設計判断と棄却案

### WM 想起クエリの文脈長（2026-08-26 の実測）

キャラ・セッション 9d92bd5a で、直前まで話していた「単価ズレ」スレッドの relevance を比べた。

| クエリ | relevance | 近傍順位 |
| :--- | ---: | ---: |
| 最新 user 発話のみ（「あいさー。」） | 0.340 | 19 位 |
| 直近 2 件 + 今回 | 0.466 | 9 位 |
| **直近 4 件 + 今回** | **0.675** | **6 位以内** |
| 直近 8 件 + 今回（末尾 2000 字） | 0.596 | 6 位以内 |

8 件まで伸ばすと話題が平均化されて 4 件より落ちるため、**上限いっぱいまで詰めるのではなく
直近 4 件**を既定とした。長期記憶側のクエリを同様に文脈化するかは、WM 側の効果を観測してから
判断する（未検証のため据え置き）。

### heat 想起の候補数（2026-08-26 の実測）

キャラの Open な task/topic 19 本で、heat 上位 3 件が relevance 順で 12〜16 位に沈み、当時の
`fetch_k = top_k × 2 = 6` では **候補として評価される前に脱落**していた（結果 0 件）。候補を広げる
だけで同じクエリのまま 3 件が通ったため、`max(top_k × 10, 30)` にした。

### 注入量の規定が要った理由（2026-08-13 の実測）

キャラのシステムプロンプトに載る記憶系ブロックは合計 約12,400〜13,600 字（日本語概算で 8〜10k token）
だった。内訳は WM スレッド一覧 7,102 字（71本・Close 済 44本を含む）、WM 固定注入 762 字、
当時の heat 想起 5 本で約 2,360 字、想起記憶（identity 5 + other 5）2,100〜3,300 字。

1. **1件あたりが伸び続けていた。** WM ポストの月平均は 145字(5月) → 188(6月) → 240(7月) → 237(8月)。
   長さの作法がどこにも書かれていなかったため、「丁寧に書くほど良い」方向へ自然にドリフトした。
2. **一覧ブロックが単調増加していた。** Close 済みも全件が毎ターン載り、月10本ペースで増えていた。

実際に「キャラクター自身の発言をユーザの発言と取り違える」混線が観測された。
これを受けて §4.2 の目安、§4.3 の短縮・直近30本・heat 5→3 件を入れた。

### 時制アンカリングを入れた理由

WM の表示は長らく日付を持たず（`_thread_to_dict` は日時を返していたのに整形側が捨てていた）、
次の2つの実害が観測された。

1. 前日話した内容は覚えているのに「それが昨日のことだった」が抜け、いつの話か本人にも辿れない。
2. 期間限定の予定（8/10〜8/14 の一週間の休み）を「今週は休み」と日付なしで書き留めたため、
   Open である限り現在形の事実として毎ターン注入され続け、翌週・翌々週も休みだと認識した。

### 検討したが採らなかった案

- **WM ポストを「前回からの差分だけ」書かせる**: 経緯が読めないと何が新事実かを
  毎回判定させることになり、かえって A→B→A'→B' の重複記載を誘発する。
  WM は短期記憶であり、ある程度の経緯・詳細を含むこと自体は正しい。長さは §4.2 の目安だけで抑える。
- **固定注入・heat 想起の latest_post を表示上でトリムする（例 300字＋"…"）**:
  途中で切れた本文を見たキャラクターが `read_working_memory_thread` を引きやすくなり、かえってトークンを消費する。
- **一覧から Close 済みを全部落とす**: 「過去に何を越えてきたか」の連続性が
  消える。短縮行＋直近30本＋告知の組み合わせで足りる。
- **「前回そのスレッドに触れてからの相対時間」を出す（例「3日ぶり」）**: 観測された実害はどちらも
  「固定時刻または現時点からの相対」がズレる問題であり、最終接触からの相対時間は無関係。
  減衰（heat）の内部計算には使うが、表示には出さない。
- **記憶の取捨選択を三人称で問う（self-distancing / 「『キャラ名』にとって必要な記憶は？」）**:
  判断の質を上げる方向としては筋が通るが、**時制の2症状には効かない**。
  「（キャラ名）は今週お盆休み」と書いても指示対象のズレは同じように起きる。
  人称の変更は「取捨選択の質」という別課題として切り離す。
- **長期記憶（InscribedMemory）にも日付を持たせる**: 長期記憶はキャラクターの
  骨組みに近い層であり、時制を持たないことのほうが正しい（本人の判断）。
  日付が要るのは短期・中期の層＝ワーキングメモリと意図。
- **会話に出た話題の `last_touched_at` を自動で進める**: 下記「制約」の弱点への対策案だが、
  *記憶に触れたかどうかをシステムが勝手に決める* ことになりキャラクター自律性の原則に反するため、
  安易に入れない（本人のツール実行か Chronicle を通す形を検討する）。

---

## 制約・将来枠

- **当日盛り上がっている話題ほど heat の decay が進んだまま**（2026-08-26 に判明・2026-12-10 時点も未対処）:
  `last_touched_at` はポスト追加・summary 等の更新でしか進まず、それを行うのは Chronicle（夜間）と
  本人のツール実行だけである。実測では当日に話していた「単価ズレ」が最終ポスト 8 日前のため
  decay 0.163 まで落ち、文脈化後も heat 0.038 だった。自動で進める案は上記のとおり保留。
- 長期記憶の想起クエリは最新 user 発話のまま（WM 側のような文脈化は未検証）。
- heat 下限・`min_relevance` は embedding モデルの値域に依存する。モデルを変えたら見直しが要る。

### 既知の不整合（2026-12-10 棚卸し・未対応）

詳細は `docs/history/spec_audit_2026-12-10.md` を参照。

- **類似記憶の上書きで減衰起点が新しくならない**: §1.3 の上書きは `created_at` / `last_accessed_at` を
  維持するため、Chronicle で昇格し直した直後の記憶でも、古い記憶の起点のまま Forget 候補に入りうる
  （`inscribed_memory_store.update_inscribed_memory_for_overwrite`）。

---

## 変更履歴

- 2026-06-02 Forget の蒸留結果が候補と一緒に消える事故を受け、`force_insert` を導入（その後 Forget は inscribe を行わない形になり、d5a94ae で Forget からの受け渡しは外れた）
- 2026-08-06 うつつPCの想起クエリが infinity の入力上限を超えて 422 になり、2026-07-21〜08-06 のうつつPCターン 56 件で保存記憶・WM heat 想起が両方落ちていた。想起クエリを末尾 `RECALL_QUERY_MAX_CHARS`（= 2000）字に制限
- 2026-08-13 注入量の規定（書き手側の目安・Close 済み一覧の短縮と直近30本・heat 想起 5→3 件）
- 2026-08-26 WM 想起クエリを直近4件の文脈つきに、heat 候補数を `max(top_k × 10, 30)` に、heat 下限を 0.05 → 0.03 に
- 2026-08-30 時制アンカリング（一覧・ポストの日付表示、曜日、Chronicle の対象日、retrace）
- 2026-12-10 テンプレ整形・棚卸し反映（relevance のスケールを `(1 + cos) / 2` と明記、embedding モデル名の断定をやめる、Forget のツール経路は全件削除と明記、実測表を設計判断へ移動）
- 2026-12-11 Forget のツール経路で、ループ中に上書きされた候補を削除しないように（以前は刻み直した記憶が直後の全件削除で消えていた）
