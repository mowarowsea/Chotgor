# シナリオログの枝分かれ（レスポンスガチャ）と手動書き換え（Scenario turn variants）

> 状態: 稼働中
> 最終更新: 2026-12-10（テンプレ整形・棚卸し反映）
> 主なコード: `backend/repositories/sqlite/stores/scenario_store.py`（`list_scenario_turns` / `deactivate_scenario_turns_from` / `delete_scenario_turns_from` / `activate_scenario_generation` / `list_scenario_generation_variants` / `rewrite_scenario_response`）, `backend/services/scenario_chat/response_rewrite.py`, `backend/services/scenario_chat/turns.py`（`_save_turn`）, `backend/services/scenario_chat/serializers.py`（`scenario_turn_to_dict`）, `backend/api/scenario_chat/stream.py`, `backend/api/scenario_chat/sessions.py`, `frontend/src/hooks/useScenarioChat.ts`, `frontend/src/components/ScenarioChatView/`, `frontend/src/components/ChatBubbles/MessageActionBar.tsx`
> 関連: [scenario_chat.md](scenario_chat.md), [history_windowing.md](history_windowing.md), [chat_turn_variants.md](chat_turn_variants.md)（1on1 側のガチャ）, [aliveness.md](aliveness.md)（タイムライン封筒）

## 概要

シナリオチャットで、

1. **レスポンスガチャ** — 同じ分岐点から複数回生成し、生えた枝を保持したまま ◀ ▶ で切り替えられる
2. **手動書き換え** — GM / PC / NPC / Narrator の 1 レスポンスをユーザが直接上書きできる

を提供する。`scenario_turns` は線形のまま、「どの行が本線か」をフラグで表す（世代＝variant 方式）。

## 仕様

### データ — 世代（variant）方式

`scenario_turns` の 3 列で「本線」と「選ばれなかった枝」を表す。

| 列 | 意味 |
|----|------|
| `is_active` | この行が現在の本線に含まれるか（0 は「生成したが選ばれなかった枝」） |
| `generation_id` | 1 ストリームリクエストで保存されたターン群を束ねるキー（＝枝の単位）。ユーザ発話も含む。intro（ストリーム外）と枝機構より前の行は NULL＝枝を持たない |
| `branch_point_index` | その generation が生えた時点の「本線末尾の `turn_index`」。同じ値を持つ generation 同士が兄弟枝 |

- 履歴を読む経路の大半（GM プロンプト・あらすじ蒸留・うつつ・ループ制御）は `list_scenario_turns`
  （活性行のみ返す）を通る。ここの活性フィルタ 1 つで本線だけが見える。ただし TRPG／うつつの
  Chronicle・外部シーン注入には `list_scenario_turns` を通らない経路があり、そこは枝を読んでしまう
  （下記「既知の不整合」）
- `turn_index` は「非活性行を含む max + 1」で採番する（`get_next_scenario_turn_index`）。親は必ず子より先に
  採番されるので、**活性行を `turn_index` 昇順に並べれば常に正しい会話順になる**。枝の増減で番号は飛ぶが順序は壊れない
- 兄弟枝 ＝ 同一セッションかつ同一 `branch_point_index` の generation 群。`list_scenario_generation_variants` が
  generation ごとの枝番号・枝数・兄弟の並びを返す

### 枝の単位と分岐点

**1 ストリームリクエストで保存された全ターン**を 1 枝とする。ユーザ発話、GM ターン、続く PC ターン
（`pc_runner` の別 LLM 呼び出し）、GM の連続レスポンスがすべて同じ `generation_id` に入る。

```
reqA ─┬─ [gen1] reqB, resB   ← 活性
      └─ [gen2] reqB', resB' ← 非活性（ガチャ済み。reqB' の内容は reqB と同じ）
```

- `stream.py` がリクエスト ID を `generation_id` とし、分岐点＝「ユーザ発話を保存する前の本線末尾の `turn_index`」を
  決めて contextvar（`log_context.current_generation_id` / `current_branch_point_index`）に積む。
  `_save_turn` → `create_scenario_turn` がそれを行に書く
- 再生成はユーザ発話ごと巻き戻して同じ内容で再送するので、分岐点がいつも同じ値になり、引き直した枝同士が兄弟になる

### 再生成・破棄・切替

> **切替は常に「活性パスの末尾 generation」に対して行う。**

- **再生成（↺）** — 末尾レスポンス（同じ `response_key` が続くユーザ以外のバブル列）の起点を探し、
  - 直前がユーザ発話なら、そのユーザ発話から非活性化（`DELETE /turns/from/{id}`、既定 `keep_variants=true`）して
    同じ本文で再ストリーム
  - 直前がユーザ発話でなければ（空送信の応答）、レスポンスの先頭から非活性化して空送信で再ストリーム
  - 末尾がユーザ発話のまま（前回エラー等）なら、そのユーザ発話から巻き戻して再送
- **破棄（ゴミ箱）** — 末尾レスポンスだけを非活性化してユーザ入力待ちへ戻す（再ストリームしない）。
  直前のユーザ発話は残す。誤クリック対策で二段階クリック（武装 → 実行）
- **枝の切替（◀ ▶）** — `POST /turns/activate {generation_id}`。過去の generation を選ぶと、その generation より後
  （`turn_index` が大きい活性行すべて）を非活性化して対象を末尾にし、枝を差し替える。これを 1 操作で行う。
  UI は末尾以外の切替で「このレスポンスより後のやり取りは巻き戻され、元には戻せません」と確認を挟む。
  レスポンスは切替後の本線（`?limit` でウィンドウ）
- **巻き戻した下流は復元しない。** 枝 2 に切り替えたあと枝 1 に戻すと、枝 2 にぶら下がっていた続きは失われる
  （非活性のまま孤児として DB に残る）
- 巻き戻しの際、あらすじ境界 `synopsis_last_turn_index` は分岐点までクランプされる（再蒸留が正しく走る）。
  すでに書かれたあらすじ本文は自動では直さない

### 引き直しに失敗したときの復元

引き直しは「巻き戻してから再ストリーム」なので、再ストリームがエラーで終わると巻き戻したままになり、
分岐点に活性ターンが無いので枝ナビも出ず、元のレスポンスへ辿れなくなる。フロント（`useScenarioChat`）は:

1. 起点以降を非活性化
2. 再ストリーム。`handleScenarioSend` は成否と「この送信で最初に保存されたターン ID」を返す
   （`error` イベントでは例外が飛ばないので戻り値で伝える）
3. 失敗していたら、その最初のターンから**物理削除**（`keep_variants=false`）。失敗分は必ず最新の
   `turn_index` を持つので他の枝は巻き添えにならない
4. 巻き戻した枝を `activateScenarioGeneration` で本線へ戻す（`restoreRolledBackGeneration`）

3 を省くと、失敗した試行が「ユーザ発話だけの枝」として兄弟に残り、枝ナビが実体の無い選択肢で埋まる。
枝機構より前のターン（`generation_id` が NULL）は戻せないので、その場合はエラー表示だけで終わる。

### ユーザ発話の編集と削除

- **編集（鉛筆）** — 確定すると以降のバブルを全部消して新しい発言で再リクエストする。上書き型にはしない
  （発言を変えたのに先の展開が古いまま残ると矛盾する）。ここは枝を残さず**物理削除**する（`keep_variants=false`）。
  発言を書き換える以上その発言に引いた過去のガチャはすべて無効で、内容の違う発話が同じ枝リストに並ぶのも防げる。
  よって**ユーザ発話の編集で枝ナビが出ることはない**
- **削除（ゴミ箱）** — 本線の**末尾**に残ったユーザ発話にだけ出す（生成中・終了済みセッションでは出さない）。
  削除するだけで再ストリームしない（送った発話を取り消して入力からやり直す）。編集と同じく物理削除。
  削除 API は「指定ターン以降」しか持たないので、後続のある発話には出さない

### レスポンス単位の手動書き換え

`PUT /sessions/{sid}/responses/{turn_id}`、本文 `{content}`（`@話者: 本文` 形式）。`turn_id` が属する
**1 レスポンス全体**（ユーザ以外で同じ `raw_response` が続く活性行＝フロントのグループと同じ規則）を上書きする。
枝は生やさない。対象は活性行のみで、末尾に限らず全レスポンスで可能。

- **UI** — 鉛筆はレスポンス末尾のバブルにだけ出す（位置はアバター列の下端）。押すとそのレスポンスの全バブルが
  1 つのテキストエリアに置き換わる。中身はコピー用テキストと同じ `@話者名: 本文` を空行区切りで並べた形
  （Narrator は `@Narrator:`）。確定すると再パースしてバブル列として再表示する。400 のときはエディタを開いたまま残す
- **パース** — intro と同じ `turns.parse_intro_to_turns`（行頭 `@名前:` で区切る・先頭の `@` なし地の文は Narrator・
  空本文ブロックは捨てる）。話者解決の優先順は
  1. 書き換え前のレスポンスに居た話者名 → その行の `speaker_type` / `speaker_id` を引き継ぐ（PC 応答の `pc` 型などを保つ）
  2. Narrator / 既知 NPC / それ以外は ephemeral NPC
- **拒否（400、`response_rewrite.ResponseRewriteError`）** — ブロックが 0 個になる／ユーザ PC 名・PC 枠名・
  **PC キャラ本名**のブロックがある（そのレスポンスに元から居た話者は除く）。ユーザ・PC の発話を GM レスポンスへ
  混ぜると誰の発話かが壊れるため。レスポンスを丸ごと消したいときは破棄（末尾のみ）を使う
- **行の対応** — 先頭から順に既存行へ割り当てる（id・`turn_index` を再利用）
  - 余った既存行は**物理削除**＋封筒 retract（書き換えは枝を生やさないので、非活性化して残す意味がない）
  - 足りない分は新しい行を作り、`raw_response` / `log_request_id` / `generation_id` / `branch_point_index` /
    `created_at` は末尾の既存行から引き継ぐ（同一レスポンス・同一枝に留める）
  - 話者が変わった行は封筒を retract → 新しい actor で積み直す。本文だけの変更は封筒に触らない
  - `reasoning`（スケッチ）は先頭行、`anticipation` は末尾行へ付け替える
- **`turn_index` の繰り下げ** — ブロックが k 個増えると末尾行の直後に k 個の番号が要る。同一トランザクションで
  - 末尾行より後の全行（非活性含む）の `turn_index` を +k
  - `branch_point_index >= 末尾行` の全行を +k（このレスポンスの後に生えた枝の分岐点を新しい末尾へ）
  - `synopsis_last_turn_index >= 末尾行` なら +k（レスポンス全体が蒸留済みなら境界も新しい末尾へ）

  API は `{turns, index_shift, synopsis_last_turn_index}` を返し、フロントは再取得せずにローカルのターン列を
  差し替える（読み込み済みの過去ページを捨てないため）
- `raw_response` は触らない。モデルが実際に何を出したかのデバッグ記録なので手編集で汚さない
  （API には本文を載せず指紋 `response_key` だけ返す。→ [history_windowing.md](history_windowing.md)）
- あらすじ蒸留済み区間の編集も許可し、境界のクランプはしない（あらすじ本文の整合はユーザの手編集に委ねる）

鉛筆の意味は話者で変わる:

| バブル | 鉛筆の挙動 |
|--------|-----------|
| ユーザ | 以降を物理削除して再ストリーム |
| GM / PC / NPC / Narrator | そのバブルが属する 1 レスポンス全体をその場で上書き（先はそのまま） |

### タイムライン封筒（めぐり）

`create_scenario_turn` は `scene.turn` 封筒を dual-write している。枝の出入りでは:

- **生成時**: 封筒を作る（生成した瞬間はその枝が活性）
- **非活性化時**: 封筒に `retracted_at` をマークする（削除時と同じ）
- **再活性化時**: retract 済みの封筒は**戻さず、新しい封筒を append する**

封筒の追記処理は `_append_scene_turn_envelopes(session, turn)` にまとめ、生成時と再活性化時の双方から呼ぶ。

### ログ（debug_log_entries）

再生成しても常に新しいリクエスト ID を発行し、**枝ごとに別ログ**にする（`StreamRequest` に旧
`regenerate_request_id` は無い）。各ターンの `log_request_id` がバブル下ログの紐付けになる。

### API

| メソッド | パス | 内容 |
|---------|------|------|
| GET | `/sessions/{sid}/turns` | 本線ターン。各ターンに `generation_id` / `variant_index` / `variant_count` / `variant_siblings` を載せる。`?limit` / `?before_index` でウィンドウ取得（→ [history_windowing.md](history_windowing.md)） |
| POST | `/sessions/{sid}/turns/activate` | 本文 `{generation_id}`（`GenerationActivate`）。下流を巻き戻して指定枝を活性化し、切替後の本線を返す。`?limit` でウィンドウ |
| PUT | `/sessions/{sid}/responses/{turn_id}` | 本文 `{content}`（`ResponseRewrite`）。1 レスポンス全体の上書き。返り値 `{turns, index_shift, synopsis_last_turn_index}` |
| DELETE | `/sessions/{sid}/turns/from/{turn_id}` | 指定ターン以降を巻き戻す。既定で**非活性化**、`?keep_variants=false` で物理削除 |

枝情報を一覧レスポンスに埋め込むので、枝ナビのための追加リクエストは要らない。`variant_siblings` は枝番号順の
`generation_id` 配列で、◀ ▶ が切替先を引くのに使う。ターンの dict 化は `serializers.scenario_turn_to_dict`。

### UI

- グループ末尾の `MessageActionBar` に `◀ 2/3 ▶` の枝ナビを出す。表示条件は `variant_count >= 2`。
  ホバー非依存で常時表示する（「他の候補がある」こと自体を見せたいため）。
  **生成中と終了済みセッションでは隠す**（`ScenarioChatView/index.tsx` が枝数を 1 として渡す）
- 再生成（↺）・破棄は末尾レスポンスにだけ出す（生成中・終了済みでは出さない）
- 枝ナビ・再生成・破棄は、押した処理が終わるまで `disabled` にする。ハンドラが返す Promise の解決までを
  「処理中」とみなし、`buttons.tsx` の `useBusyRunner` が state と ref の両方で弾く。◀ ▶ は片方の切替中に
  もう片方も止める

## 設計判断と棄却案

- **世代方式を採った理由** — `list_scenario_turns` に活性フィルタを 1 つ足すだけで、履歴を読む経路が
  無改修のまま動く。`branch_point_index` を持たないと、非活性行の並びから親子を推測することになり
  往復で壊れるので、この列は必須
- **棄却: 本格ツリー（`parent_turn_id` で親を辿る）** — 履歴取得が「親を遡って組み立てる」形になり、
  `list_scenario_turns` に集約されている読み取り側の思想が変わる。あらすじ境界・クロニクル・タイムライン封筒が
  すべてパス依存になり改修範囲が跳ね上がる。得られるのは「下流の復元」だけで対価に見合わない
- **棄却（将来枠）: 世代方式＋部分木復元（案 2.5、`parent_generation_id` ＋ `last_activated_at`）** — 枝を往復しても
  下流が復元される（ChatGPT/Claude UI の分岐と同じ挙動）。読み取り側は活性フィルタのままなので追加コストは切替
  ロジックと UI だけ。ただし用途は「気に入らない応答を引き直す」で、**引き直したら古い枝は捨てる**運用で足りると
  判断した。必要になれば既存行を `parent_generation_id = NULL`（＝復元なし）として共存させる形で後から足せる
- **ユーザ発話も枝に含める** — 当初はユーザ発話を枝から外す設計だった（同内容の行が枝ごとに増えるのを避けるため。
  `generation_id` は「ユーザ発話・intro は NULL」としていた）。しかし再生成がユーザ発話ごと巻き戻して同じ内容で
  再送する以上、含めないと枝を戻したときユーザ発話だけが非活性のまま取り残される。分岐点を「ユーザ発話を保存する
  前の本線末尾」に取ることで、引き直した枝同士が正しく兄弟になる
- **ユーザ発話の編集・削除は物理削除** — 枝の単位にユーザ発話を含めた結果、編集を非活性化にすると編集前後の
  応答が同じ分岐点を共有して兄弟になってしまう。物理削除はその回避でもある
- **封筒は再活性化で戻さず append** — 封筒は追記型・`retracted_at` はマーク、という「めぐり」の不可逆性を保つ。
  retract を取り消すと「なかったことが再びあったことになる」。再活性化を「もう一度その出来事が本線に戻った」という
  新しい事実として積む
- **ログを枝ごとに分ける** — 以前は再生成時に `regenerate_request_id` で前ターンの `log_request_id` を引き継ぎ、
  同一ログエントリにまとめていた。枝が独立して残る以上、「どの枝がどのログか」を追えることを優先した
- **generation_id / branch_point_index は contextvar で `_save_turn` へ渡す** — 呼び出し元（service /
  loop_strategies / pc_runner / usual_days / turns）が多く、引数リレーだと改修点が増える。既存の
  `current_message_id` と同じパターン。`_save_turn` は backend プロセス内で呼ばれるので Claude CLI の
  プロセス越境問題とは無関係。枝は 1 リクエスト単位なので、行を切るたびにリセットしてはならない
- **あらすじの枝対応はしない** — `synopsis_auto` は追記式のテキストなので、枝を行き来すると別ルートの記述が混ざる。
  境界はクランプするが本文は自動で直さず、混入は UI の手編集で削る。ガチャが「まだ蒸留していない直近」で回る限り実害はない
- **レスポンス単位の書き換え** — 話者ブロック単位の編集では「話者の付け替え」「ブロックの追加・削除」ができず、
  「無理やり直す」用途に届かなかった
  - 棄却: *ブロック数の増加を禁止する* — 番号の繰り下げが不要になり実装は小さいが、「地の文の間に NPC の一言を足す」
    ような直しができず、全体編集にする意味が薄れる
  - 棄却: *書き換えで新しい枝を生やす* — ガチャ枝と手書きが同じ枝ナビに並び、「同じ発言のまま引き直した候補」という
    枝の意味が崩れる。上書き方針を維持
  - 棄却: *フロントが対象 turn_id 列を送る* — グループ判定をサーバ側でも持つ方が、古い画面から送られた不整合な
    id 列を弾く手間がない。起点 1 つだけ送る
- **引き直し失敗時の復元をフロントで行う** — 棄却: 1on1 と同じ「成功するまで巻き戻さない」方式。1on1
  （`regenerate_from`）はサーバが応答確定の瞬間に旧ターンを消すが、シナリオで同じことをするには
  「活性だが置き換え予定のターン」という第 3 の状態が要る。`list_scenario_turns` の活性フィルタ 1 つで履歴の全読み手を
  無改修に保つ、という本方式の肝が崩れる。シナリオは巻き戻しが非破壊（枝が残る）なので、戻せる側の性質に乗る方が素直
- **処理中の無効化** — 二度押しを許すと、枝切替は「どの generation を本線にする要求だったか」がサーバ側で入れ替わり、
  再生成・破棄は巻き戻し（DELETE）が二重に走って 1 つ前のレスポンスまで巻き添えで消える。破棄の二段階クリックは
  誤クリック対策、こちらは連打対策で、役割が違うので両方残す

## 制約・将来枠

- 非活性の枝は DB に残り続ける（剪定しない）。ログ的データの肥大は許容する方針に従う
- 枝を往復したときの下流復元（案 2.5）は未実装
- あらすじ本文への枝混入の自動修復はしない。ユーザの手編集に委ねる
- 枝機構より前に保存されたターン（`generation_id` が NULL）は枝を持たず、切替 UI も出ない

### 既知の不整合（2026-12-10 棚卸し・未対応）

詳細は `docs/history/spec_audit_2026-12-10.md` を参照。

- **TRPG／うつつの棚卸し経路が非活性の枝を読む** — `scenario_store.get_unchronicled_trpg_turns_for_character` /
  `get_trpg_turns_for_character_on_date` / `get_usual_turns_for_character_on_date` が `is_active` で絞らず、
  選ばれなかった枝（PC キャラ本人の発話を含む）が Chronicle と 1on1 の外部シーン注入へ流れる。
  `d3651ca` で活性フィルタを足したのはうつつ未処理経路（`get_unchronicled_usual_turns_for_character`）だけ。
  `external_scenes.py` の SCENE_CLOSE 時刻探索も非活性行を読む（うつつのみ・影響小）
- **PC が末尾のレスポンスを引き直すと兄弟枝にならない** — 末尾レスポンスの直前がユーザ発話でない（TRPG の
  ユーザ → GM → PC の PC 応答など）と、PC 応答だけを巻き戻して空送信で再送する。分岐点が GM の位置になり元の枝と
  一致しないため枝ナビが出ず、元の PC 応答は孤児の非活性行になる（`handleScenarioRegenerate`）
- `stream.py` のコメント「ユーザ発話は枝に含めない」は古い（実装は含める）

## 変更履歴

- 2026-07-28 枝分かれ（世代方式）と発話の手動書き換えを実装。`scenario_turns` に 3 列追加（ADD COLUMN のみ・バックフィル無し。既存行は `is_active=1` / `generation_id=NULL` / `branch_point_index=-1` で一直線のまま動く）、`delete_scenario_turns_from` → 非活性化へ、`regenerate_request_id` 廃止、うつつ未処理経路に活性フィルタ（`d3651ca`）
- 2026-08-19 枝切替・再生成・破棄を処理中は無効化（`f5b3932`）。末尾ユーザ発話のゴミ箱（物理削除）を追加（`571e6bd`）
- 2026-09-07 引き直しに失敗したときの復元（失敗分を物理削除して巻き戻した枝を本線へ戻す）
- 2026-10-14 手動書き換えを「話者ブロック 1 つ」（`PATCH /turns/{turn_id}`・`TurnUpdate`・`update_scenario_turn_content`・`patchScenarioTurn`）から「1 レスポンス全体」（`PUT /responses/{turn_id}`・`ResponseRewrite`・`rewrite_scenario_response`・`rewriteScenarioResponse`）へ置換。初版で非末尾バブルにも出していた鉛筆を、レスポンス末尾のバブルだけに戻した（`c023b3a`）
- 2026-12-10 テンプレ整形。初版設計の表（採用する設計・影響ファイル・移行）を現仕様へ書き直し、経緯は本節と設計判断へ畳んだ
