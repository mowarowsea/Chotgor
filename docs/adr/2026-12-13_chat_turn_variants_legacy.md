# 1on1 レスポンスガチャ（Chat turn variants）— 引き直した応答を ◀ ▶ で選び直す — 移行前の設計判断と棄却案

> 状態: 移行前の判断のまとめ（2026-12-13 に仕様書の「設計判断と棄却案」節を丸ごと移した。以後の判断は1件1ファイル）
> 日付: 〜2026-12-13
> 仕様: [spec/chat_turn_variants.md](../spec/chat_turn_variants.md)
> 主なコード: `backend/repositories/sqlite/stores/chat_store.py`（`archive_chat_messages_as_variant` / `activate_chat_variant` / `get_chat_variant_info`）, `backend/api/chat.py`（`stream_message` の `_drop_replaced_turn`・`activate_variant`・`_attach_variant_info`）, `backend/repositories/sqlite/models.py`（`ChatMessageVariant`）, `frontend/src/components/MessageList.tsx`, `frontend/src/components/ChatBubbles/MessageActionBar.tsx`

### 採用: 別テーブル退避方式

選ばれなかった応答を行ごと別テーブルへ移す。既存の読み取り側を一切触らずに済むことを最優先した
（下の「is_active フラグ方式」の棄却理由を参照）。

### 棄却: シナリオと同じ `is_active` フラグ方式

シナリオは履歴の読み取りが `list_scenario_turns` 1か所に集約されていたので、フィルタを1つ足すだけで
済んだ。1on1 の `chat_messages` は `chat_store` / `instrument_store` / `timeline_store` / `chronicle_job` /
`character_store` / `external_scenes`（うつつへの流し込み）/ gate まわりなど数十か所が直接問い合わせており、
1か所漏らすだけで選ばれなかった応答がクロニクルやうつつへ混ざる。

### 棄却: 過去ターンの応答も切り替えられるようにする

下流の巻き戻しと復元（シナリオの案2.5相当）が要る。1on1 では需要が薄いので見送り。

### 棄却: 同じ行の `content` 等を入れ替える（ID を固定する）方式

ID が変わらないので LanceDB の upsert は楽だが、`log_message_id` や `reasoning` など入れ替える列を個別に
列挙することになり、列追加への追従が弱い。行ごと移す方式にした。

### 旧応答を先に消さない

引き直しの開始時に旧応答を消す実装だと、モデルがエラーを返した時点で元の応答が DB ごと失われ、封筒も
無駄に retract される。新しい応答が確定した瞬間にだけ置き換える。
