# 1on1 レスポンスガチャ（Chat turn variants）— 引き直した応答を ◀ ▶ で選び直す

> 状態: 稼働中
> 最終更新: 2026-12-10（テンプレ整形・棚卸し反映）
> 主なコード: `backend/repositories/sqlite/stores/chat_store.py`（`archive_chat_messages_as_variant` / `activate_chat_variant` / `get_chat_variant_info`）, `backend/api/chat.py`（`stream_message` の `_drop_replaced_turn`・`activate_variant`・`_attach_variant_info`）, `backend/repositories/sqlite/models.py`（`ChatMessageVariant`）, `frontend/src/components/MessageList.tsx`, `frontend/src/components/ChatBubbles/MessageActionBar.tsx`
> 関連: [scenario_turn_variants.md](scenario_turn_variants.md)（シナリオ側の枝分かれ）, [attachments.md](attachments.md)（引き直し時の添付の再送）, [ARCHITECTURE.md](ARCHITECTURE.md)

## 概要

1on1 チャットで引き直し（再生成）した応答を捨てずに残し、シナリオと同じ `◀ 2/3 ▶` の枝ナビで
選び直せるようにする機能。切り替えられるのは **最新ターンの応答だけ**。

選ばれなかった応答は別テーブル `chat_message_variants` へ退避するので、`chat_messages` は従来どおり
「本線の一直線」のまま保たれ、`chat_messages` を読む既存の経路（クロニクル・うつつへの流し込み・
gate など）には一切見えない。

## 仕様

### テーブル `chat_message_variants`

`chat_messages` と同じ列を持ち、次の3列を足す（定義の正本は `models.py` の `ChatMessageVariant`）。

| 列 | 意味 |
|----|------|
| `anchor_message_id` | その応答が返事をしていたユーザ発話の ID（兄弟判定のキー） |
| `variant_group_id` | 1回の応答（＝起点ユーザ発話より後の行の束）をまとめるキー |
| `archived_at` | 退避した時刻 |

- 主キー `id` は元の `chat_messages.id` をそのまま使う。戻すときは同じ ID で `chat_messages` へ戻し、
  退避側の行は消すので衝突しない
- 列のコピーは `_copy_chat_message_columns` が両テーブルに共通する列を名前で写す（列追加に自動追従）。
  ただし **`ChatMessage` に列を足したら `ChatMessageVariant` にも同じ列を足すこと**（足し忘れた列は
  退避時に落ちる。この同期を検査するテストは無い）

### 枝の並びと現在位置

同じ `anchor_message_id` を持つ退避グループと、本線にいる応答を、**各グループ先頭行の `created_at` 昇順**で
並べる（`_variant_groups_in_session`）。戻しても `created_at` は元の値のままなので、往復しても番号は変わらない。
グループが2つ以上あるときだけ枝ナビ情報を返す。

### 退避（引き直し確定時）

- 引き直しは `POST .../messages/stream` に `regenerate_from`（起点ユーザ発話の ID）を付けて送る。
  起点はユーザ発話でなければ 400
- 旧応答は **新しい応答を保存する直前にだけ** 本線から外す（`_drop_replaced_turn`）。引き直しが失敗したら
  旧応答はそのまま残る。モデルがエラー文を返した場合（`provider_error`）も失敗として扱い、エラー文を保存せずに
  `error` イベント（「引き直しに失敗しました（…）」）を返す。フロントはエラーを表示し、伏せていた旧応答を戻す
  （通常送信では従来どおりエラー文をキャラ発話として保存する）
- 過去ターンからの引き直しで、起点より後（旧応答の先の会話）がまとめて消えるのは仕様
- 起点が本線の最新ユーザ発話なら、起点より後の行を1グループとして `chat_message_variants` へ移す
  （`archive_chat_messages_as_variant`）。封筒は retract（削除時と同じ）、LanceDB `chat_turns` からも消す
  （選ばれなかった応答が想起に出ないように）

### 復元（◀ ▶）

- `activate_chat_variant` が本線の応答を退避し、選んだグループを同じ ID のまま `chat_messages` へ戻す
- 戻した行のうち **システムメッセージでなく `delivered_at` がある行**（＝届いた発話）にだけ、新しい
  `chat.message` 封筒を append する。retract は取り消さない（「もう一度本線に戻った」という新しい事実として
  扱う。シナリオ枝の再活性化と同じで、めぐりの不可逆性を保つ）
- LanceDB は退避した分を外し、戻した分を登録し直す（バックグラウンド。`_variant_vector_lock` で直列化）
- すでに本線にいる枝を指定したときは何もしない

### 退避しないケース

- **引き直しの起点が最新のユーザ発話でない**（置き換え対象にユーザ発話が含まれる）とき。過去の応答からの
  引き直しは下流ごと巻き戻る操作なので、`delete_chat_messages_from` で物理削除する
- ユーザ発話の **編集**・**削除**（`delete_chat_messages_from`）。発話が変わる／なくなる以上、それに対して
  引いた応答は無効なので、消える発話を起点とする退避グループも消す
- セッション削除時は退避グループも消す

### API

| メソッド | パス | 内容 |
|---------|------|------|
| GET | `/api/chat/sessions/{sid}` | 最新ターンのキャラ応答に `variant_index` / `variant_count` / `variant_anchor_id` を付ける |
| POST | `/api/chat/sessions/{sid}/messages/stream` | `done` の `character_message` に同上 |
| POST | `/api/chat/sessions/{sid}/variants/activate` | body `{anchor_message_id, index}`（`index` は 1 始まり）。切替後の最新ターン応答群を返す（末尾に同上の3フィールド）。最新ターン以外・範囲外は 400 |

`variant_anchor_id` は起点ユーザ発話の ID。フロントはこれを `activate` の `anchor_message_id` に使う。

### UI

`MessageList` が末尾のキャラ応答にだけ `variantIndex` / `variantCount` を渡し、既存の `MessageActionBar` の
`VariantNav` をそのまま使う。

## 設計判断と棄却案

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

## 制約・将来枠

- 選ばれなかった応答の中でキャラクターが行ったツール操作（`inscribe_memory` や WM への投稿など）は残る。
  従来の引き直しでも同じで、扱わない
- 過去ターンの応答の切り替えは対象外（上の棄却案）

### 既知の不整合（2026-12-10 棚卸し・未対応）

詳細は `docs/history/spec_audit_2026-12-10.md` を参照。

- **キャラクター削除で退避行が残る**: `character_store.delete_character_cascade` が `chat_message_variants` を
  消さない（セッション削除は消す）。本機能の追加時に追従が漏れた
- **過去ターンからの引き直しで古い候補が復活しうる**: 物理削除されるのは置換対象の行とそれらを起点とする
  退避だけで、起点ユーザ発話にかつて退避された候補は残る。新しい応答が確定すると ◀ ▶ に再登場し、
  直前まで本線だった応答は消えている（推定）

## 変更履歴

- 2026-09-28 実装（`93132bb`）
- 2026-12-10 テンプレへ整形。レスポンスの `variant_anchor_id`、復元時の封筒が届いた発話の行だけであることを追記
- 2026-12-11 引き直し中のプロバイダーエラーでは旧応答を残し、エラーを通知するように（以前はエラー文が新しい応答として旧応答と置き換わっていた）
