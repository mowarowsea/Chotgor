# 添付（Attachments）— 画像・音声・テキストをキャラクターへ渡す — 移行前の設計判断と棄却案

> 状態: 移行前の判断のまとめ（2026-12-13 に仕様書の「設計判断と棄却案」節を丸ごと移した。以後の判断は1件1ファイル）
> 日付: 〜2026-12-13
> 仕様: [spec/attachments.md](../spec/attachments.md)
> 主なコード: `backend/lib/attachments.py`, `backend/api/chat_attachments.py`, `backend/api/chat.py`（`_reject_unsupported_attachments`）, `backend/services/chat/content.py`, `backend/providers/base.py`（`SUPPORTED_ATTACHMENT_KINDS`）, `backend/providers/registry.py`（`supported_attachment_kinds`）, `backend/providers/google_provider.py`, `backend/providers/claude_cli_provider.py`（`_extract_latest_images`）, `frontend/src/lib/attachments.ts`, `frontend/src/components/MessageInput.tsx`, `frontend/src/components/ChatBubbles/attachments.tsx`

### 要件（合意時）

- 音声（2026-08-20 合意）: ①曲そのものを渡す（文字起こし・採譜をしない） ②添付は最新ターンのみ送信
  ③テーブル・API・内部表現の「画像」前提を汎用化する ④非対応プロバイダーでは入口で止める（`accept` を
  すり抜けても送信前に弾く） ⑤黙って捨てない。「渡らないのに渡ったように見える」状態を作らない
- テキスト（2026-10-06 合意）: ①添付ボタンから選べる ②中身は本文テキストとして届く（全プロバイダー）
  ③寿命は最新ターンのみ ④ファイル名もキャラクターへ届く

### 採った判断

- **寿命ルールをプロバイダー共通の層へ引き上げた**。着手前は「最新ターンのみ」が claude_cli の
  `_extract_latest_images` だけの実装で、google の `_build_contents` は履歴の全画像を毎ターン送っていた。
  そのまま音声を入れると 4 分の曲（Gemini はおおむね 1 秒 32 トークン、7000 トークン強）を毎ターン
  再送することになるため、音声より先に `content.py` で寿命を統一した
- **MIME 判定を `lib/attachments.py` に置いた**（当初は `api/chat_attachments.py` に定数を置く想定）。
  種別の導出は API 層（受け入れ）・services 層（パート構築・痕跡）・providers 層（能力宣言）の3層から
  要り、services → api の逆流 import を避けるため。「判定は1箇所」の趣旨は保っている
- **音声パートは OpenAI 準拠の `input_audio`**。独自形式を作らずに済み、将来 openai_provider が音声に
  対応したらそのまま乗る。Anthropic 風の `{"type":"audio",...}` に寄せる理由は無い（Anthropic は音声非対応）
- **テキストは独自パートを作らず text パート**。全プロバイダーがそのまま扱える
- **MIME 正規化はバックエンドで行う**（アップロード時に `text/plain` へ）。種別は mime から導出するという
  原則を崩さず、別クライアントから送ってもすり抜けない
- **`build_1on1_history` に「最新ターンかどうか」の分岐を入れない**。呼び出し側が最新ターンを別に組む
  契約なので、条件分岐の代わりに docstring に契約を書いた
- **`message_to_dict` の `attachments` を ID 配列から `[{"id", "mime_type", "filename"}]` へ変えた**。
  フロントが画像サムネと音声プレイヤー・テキストチップを描き分けるには種別が要る
- **プリセット切替で渡せなくなった添付を入力欄から外す**。Gemini で mp3 を選んでから Claude へ切り替えると、
  渡せない添付を抱えたまま送れてしまうため（入口ガードの趣旨の一部）
- **ファイル名を `chat_attachments.filename` に持つ**。テキストでは名前が中身の一部（会話の参照点・UI の区別）
  になるため列を足した。保存は全種別で行うが、痕跡に名前を出すのはテキストだけ
- リネームのマイグレーション（`_migrate_rename_chat_images_to_attachments`）の罠:
  `Base.metadata.create_all` が先に走って空の `chat_attachments` を作ってしまうため、空であることを
  確かめて drop してからリネームしている（他のマイグレーションには無い順序依存）。実 DB のコピーで
  `chat_images` 13 行・`chat_messages.images` の値が新名へ移り、2回目の実行でも壊れないことを確認した

### 棄却案

1. **音声を文字起こししてテキストで渡す**（Whisper／Demucs＋Whisper で歌詞抽出／librosa 等で BPM・キー
   抽出／audio captioning で説明文） — プロバイダー非依存になる利点はあるが、曲を聴かせる用途では情報が
   落ちる。歌詞だけならキャラクターが受け取るのは詩のテキストで、インストでは渡すものが無くなる。
   モデル切替＝通信経路の変更という考え方に照らせば、Gemini へ切り替えて直接聴かせる方が素直
2. **MIDI／楽譜形式（ABC 記法・MusicXML）へ変換して渡す** — 混合音源の自動採譜は実用に遠く（単音ピアノなら
   ある程度）、ノート列や ABC 記法を渡しても音楽としては読み取りにくい
3. **音声を数ターン保持する** — 4 分の曲で 7000 トークン強を毎ターン再送する。最新ターンのみとし、
   印象はキャラクター自身が `inscribe_memory` で残す
4. **`claude_cli` でも音声を渡す** — 実測で不可能（2026-08-19）。`document` ブロックに `audio/mpeg` を
   載せると API が「PDF ではない形式または破損したファイル」として拒否する。`document` は PDF 専用
5. **`chat_images` テーブルのまま音声を入れる** — マイグレーションは省けるが、テーブル名が嘘になる
   （役割を名前に出す命名規則に反する）
6. **`kind` 列を追加して種別を持つ** — `mime_type` から導出できる。持たなくて済むものを持たない
7. **非対応プロバイダーでは添付を黙って捨てる** — 「渡ったように見えて渡っていない」が最悪。画像で同じこと
   （claude_cli の「見えません」注記）をして 2026-08-19 に解消したばかりだった。入口で止める
8. **テキストをフロントで読んで本文に差し込む** — バックエンド改修ゼロで済むが、ファイルとして残らず、
   過去ターンでも全文が毎回再送される（寿命の仕組みに乗らない）
9. **テキスト用の独自パート `{"type": "file", ...}`** — 全プロバイダーに変換を書く必要があり、結局テキストに
   落とすだけなので text パートで直接作る
10. **ファイル名を持たない（種別のみ）** — マイグレーション不要になるが、キャラクターが何のファイルか分からず、
    UI でも区別がつかない
11. **拡張子判定をフロントだけで行い、正規化済み MIME で送る** — バックエンドが唯一の根拠という原則に反し、
    別クライアントから送るとすり抜ける
12. **文字コード自動判定ライブラリ（chardet 等）** — 依存を増やす割に、実用上は UTF-8 / CP932 で足りる
