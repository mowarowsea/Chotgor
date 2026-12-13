# シナリオチャット（Scenario Chat） — 移行前の設計判断と棄却案

> 状態: 移行前の判断のまとめ（2026-12-13 に仕様書の「設計判断と棄却案」節を丸ごと移した。以後の判断は1件1ファイル）
> 日付: 〜2026-12-13
> 仕様: [spec/scenario_chat.md](../spec/scenario_chat.md)
> 主なコード: `backend/services/scenario_chat/`（`service.py` / `loop_strategies.py` / `engine.py` / `mention.py` / `prompt_builder.py` / `auto_synopsis.py` / `turns.py`）, `backend/api/scenario_chat/`, `backend/api/ui/scenarios.py`, `frontend/src/hooks/useScenarioChat.ts`, `frontend/src/components/ScenarioChatView/`, `frontend/src/components/NewSessionPicker.tsx`

- **テンプレートとセッションの 2 層** — 世界の定義（NPC・PC 枠）を何度でも遊び直せるようにする。
  GM・あらすじのプリセットをテンプレートでなくセッションに持たせるのは、同じシナリオをモデルを変えて
  遊び比べるため
- **ユーザ PC も PC 枠の 1 つ** — 旧設計はテンプレートにユーザの呼び名（`user_alias`）を別に持っていたが、
  PC 枠と二重管理になるため廃止し、ユーザ PC を `pc_slots` の 1 枠 ＋ `player_type="user"` の割り当てに一本化した。
  GM プロンプトはユーザとキャラクターの PC を同じ名簿で扱い、中の人を開示しない
- **ルーティングを発話末尾のメンションで決める** — GM／PC 自身が「次に誰へ振るか」を書く TRPG の自然な
  作法に乗る。GM が NPC だけを呼び続けると PC の出番が来ないので、GM の後の PC 以外は @ALL へ倒す
- **@ALL は直前の話者を除いて抽選** — 同じ PC ばかりが応えるのを避ける
- **ダイスは Chotgor が先に振る** — LLM に乱数を作らせると偏る・都合よく振る。振った目を左から順に
  使わせることで、結果を GM の裁量から外す
- **通常シナリオのあらすじはユーザが作る** — 蒸留は LLM 呼び出しでレートリミットを食うので、ユーザが
  タイミングとプリセットを選ぶ。以前はターン開始前に同期で蒸留していたが、待たされるので裏で走らせる
  非ブロッキングに変えた
- **`synopsis_manual` を蒸留が触らない** — ユーザの補正指示が要約で薄まらないように
