# シナリオログの枝分かれ（レスポンスガチャ）と手動書き換え（Scenario turn variants） — 移行前の設計判断と棄却案

> 状態: 移行前の判断のまとめ（2026-12-13 に仕様書の「設計判断と棄却案」節を丸ごと移した。以後の判断は1件1ファイル）
> 日付: 〜2026-12-13
> 仕様: [spec/scenario_turn_variants.md](../spec/scenario_turn_variants.md)
> 主なコード: `backend/repositories/sqlite/stores/scenario_store.py`（`list_scenario_turns` / `deactivate_scenario_turns_from` / `delete_scenario_turns_from` / `activate_scenario_generation` / `list_scenario_generation_variants` / `rewrite_scenario_response`）, `backend/services/scenario_chat/response_rewrite.py`, `backend/services/scenario_chat/turns.py`（`_save_turn`）, `backend/services/scenario_chat/serializers.py`（`scenario_turn_to_dict`）, `backend/api/scenario_chat/stream.py`, `backend/api/scenario_chat/sessions.py`, `frontend/src/hooks/useScenarioChat.ts`, `frontend/src/components/ScenarioChatView/`, `frontend/src/components/ChatBubbles/MessageActionBar.tsx`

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
