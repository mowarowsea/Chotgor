# 添付（Attachments）— 画像・音声・テキストをキャラクターへ渡す

> 状態: 稼働中（音声を Gemini へ渡す実機確認は未了）
> 最終更新: 2026-12-10（テンプレ整形・棚卸し反映。audio_attachment.md と text_attachment.md を統合）
> 主なコード: `backend/lib/attachments.py`, `backend/api/chat_attachments.py`, `backend/api/chat.py`（`_reject_unsupported_attachments`）, `backend/services/chat/content.py`, `backend/providers/base.py`（`SUPPORTED_ATTACHMENT_KINDS`）, `backend/providers/registry.py`（`supported_attachment_kinds`）, `backend/providers/google_provider.py`, `backend/providers/claude_cli_provider.py`（`_extract_latest_images`）, `frontend/src/lib/attachments.ts`, `frontend/src/components/MessageInput.tsx`, `frontend/src/components/ChatBubbles/attachments.tsx`
> 関連: [ARCHITECTURE.md](ARCHITECTURE.md)（1on1 チャットの流れ）, [chat_turn_variants.md](chat_turn_variants.md)（引き直しで添付を再送する経路）

## 概要

1on1 チャットで、ユーザの発話に **画像・音声・テキストファイル** を添えてキャラクターへ渡す機能。
歌詞抽出や採譜のような前処理は挟まず、画像は画像のまま、曲（音声）は音声のまま、
テキストは中身をそのまま渡す。

三種は一つの仕組み（`chat_attachments` テーブル・最新ターンのみ送信・過去ターンは痕跡テキスト・
プロバイダーの能力宣言）に乗っており、種別ごとの違いは「どのプロバイダーが受け取れるか」と
「どういうパートに変換するか」だけである。

受け取れる種別はプロバイダーによって割れる（音声を聴けるのは Gemini だけ）。これは
「モデル切替＝キャラクターとの通信経路の変更であり、キャラクター本体は Chotgor 側の記憶にある」
という考え方のもとで受け入れている。曲を聴かせたいときは Gemini へ切り替える。
添付はシナリオでは使えない（`ScenarioChatView` は `allowAttachments={false}`）。

## 仕様

### 全体の流れ

```
ユーザがファイルを選ぶ／貼り付ける
  ↓ フロント: 選択中プリセットの attachment_kinds に無い種別は選ばせない・弾く（理由を表示）
POST /api/chat/sessions/{id}/attachments    （種別判定・MIME 正規化・テキスト 1 MB 上限）
  ↓ uploads_dir/{attachment_id} に保存、chat_attachments に mime_type・filename を記録
POST /api/chat/sessions/{id}/messages/stream  { attachment_ids: [...] }
  ↓ _reject_unsupported_attachments: プリセットが受け取れない種別なら 400
  ↓ build_message_content: 最新ターンの添付を content パートへ
  ↓ build_1on1_history:    履歴の添付は痕跡テキストへ置換
各プロバイダーが content パートを自分の API 形式へ変換
  ↓
キャラクターが見る／聴く／読む → 応答。印象を残すかはキャラクター自身が inscribe_memory で決める
```

### データ — `chat_attachments`

| 列 | 意味 |
|---|---|
| `id` | UUID。実ファイル名を兼ねる（`uploads_dir/{id}`、拡張子なし） |
| `session_id` | 紐づく 1on1 セッション |
| `message_id` | メッセージ保存後に設定（nullable） |
| `mime_type` | 正規化済みの MIME。**種別（image / audio / text）はここから導出する** |
| `filename` | 元のファイル名（全種別で保存。古いレコードは NULL） |

- 種別を持つ `kind` 列は無い（`mime_type` から導出できるものを持たない）
- メッセージ側は `chat_messages.attachments`（JSON の ID 配列）で添付を指す
- `uploads_dir` は `backend/main.py` の `UPLOADS_DIR`（既定 `data/uploads`、環境変数 `UPLOADS_DIR` で変更可）
- テーブル定義の正本は `backend/repositories/sqlite/models.py`（`ChatAttachment`）

### 種別判定と MIME 正規化

判定の唯一の根拠は `backend/lib/attachments.py`。フロントの `frontend/src/lib/attachments.ts` は
同じ規則の対の実装で、選択時の事前検査に使う。

- `attachment_kind(mime)` — `image/*` → `image`、`ALLOWED_AUDIO_MIME_TYPES` にあれば `audio`、
  `text/*` かテキスト系 `application/*`（`json` / `xml` / `yaml` / `toml` / `javascript` / `typescript` /
  `x-sh` / `sql` / `x-ndjson` など）なら `text`。それ以外は None（＝扱えない）
- `normalize_mime` — `audio/mpeg; charset=binary` のようなパラメータを落としてから判定する
- `resolve_upload_mime(content_type, filename)` — アップロード時に保存する MIME を決める。
  **MIME から種別が出ず、拡張子が `TEXT_EXTENSIONS` に含まれるときだけ `text/plain` へ正規化**して保存する
  （Windows のブラウザは `.md` を空 MIME、`.csv` を `application/vnd.ms-excel`、`.ts` を `video/mp2t` で
  送ってくるため）。以後の判定は保存済み MIME だけで完結する

### 受け入れと上限

- アップロード API は「Chotgor が扱える種別か」だけを見る。`attachment_kind` が None なら 400
  （「扱えない形式です」）。プロバイダーが受け取れるかは送信時に判定する（下の3段ガード）
- テキストは中身が丸ごとプロンプトに載るため、`MAX_TEXT_ATTACHMENT_BYTES`（= 1 MB）を超えると 400。
  フロントも同じ上限で事前に弾く
- 画像・音声にはサーバ側のサイズ上限は無い（Gemini の inline data の上限は「制約・将来枠」）

### 内部メッセージ表現 — OpenAI 準拠のパート

`build_message_content` が mime から導出した種別でパートを出し分ける。パート順は
「本文 → 添付 → ターン注釈」。

| 種別 | パート |
|---|---|
| image | `{"type": "image_url", "image_url": {"url": "data:<mime>;base64,..."}}` |
| audio | `{"type": "input_audio", "input_audio": {"data": "<base64>", "format": "mp3"}}`（`format` は `audio_format(mime)` で導出） |
| text | `{"type": "text", "text": "\n\n<file name=\"README.md\">\n…中身…\n</file>"}` |

- 1件も読み込めなかった（メタデータが無い・実ファイルが無い・種別が出ない）ときは本文の文字列だけを返す
- 各プロバイダーはこの形式を自分の API 形式へ変換する（google は `types.Part`、claude_cli は
  Anthropic の image ブロック、ollama / sarashina はテキストパートだけを連結）

### 添付の寿命 — 最新ターンのみ、過去は痕跡テキスト

添付の実体を載せるのは **最新ターンだけ**。プロバイダー共通の層（`services/chat/content.py`）で
決めているので、どのプロバイダーにも同じく効く。

- 最新ターンは呼び出し側（`api/chat.py` と `services/gate/delivery.py`）が `build_message_content` で
  `user_content` として別に組む。`build_1on1_history` へ渡す履歴には最新ターンを含めない契約なので、
  `build_1on1_history` は受け取った添付を**無条件に**痕跡へ落とす
- 痕跡は `attachment_trace` が作る。種別ごとに1行（同種は1行にまとめ、枚数は残さない）を本文の後ろへ足す:
  `[画像を見せた]` / `[音声を聴かせた]` / `[テキストファイルを渡した: README.md, memo.txt]`。
  種別が出ない古いレコードは `[ファイルを渡した]`
- `claude_cli` の `_extract_latest_images` も末尾メッセージの画像しか拾わない（二重の安全網として残す）
- 引き直しでは、起点ユーザ発話の添付を `build_message_content` で組み直して再送する

キャラクターにとって、添付は「渡された瞬間」にだけ存在する。また見せたければ再送する。
印象を残すかどうかはキャラクター自身が `inscribe_memory` で決める（忘却は機能である）。

### プロバイダーの能力宣言と3段ガード

各プロバイダーはクラス属性 `SUPPORTED_ATTACHMENT_KINDS` で受け取れる種別を宣言する。
既定（`BaseLLMProvider`）は `{"image", "text"}`。`registry.supported_attachment_kinds(provider_id)` が
これを安定順のリストで返し、UI の入口ガードと送信時検証の**唯一の根拠**になる。

| プロバイダー | 宣言 | 実際の扱い |
|---|---|---|
| `google` | image / audio / text | 画像・音声は `types.Part.from_bytes`（音声は `_AUDIO_FORMAT_TO_MIME` で mime を復元）、テキストは `Part(text)` |
| `claude_cli` | image / text（既定） | 最新ターンの画像を Anthropic の image ブロックにする（`_SUPPORTED_IMAGE_MEDIA_TYPES` = jpeg / png / gif / webp のみ）。テキストパートは連結 |
| `sarashina` | text | `content` が文字列しか受けないため画像不可。`_flatten_content` でテキストパートだけ連結 |
| `openai` / `openrouter` / `xai` / `sakura` | image / text（既定） | OpenAI 形式の content 配列をそのまま送る（受け取れるかはモデル次第） |
| `anthropic` / `ollama` | image / text（既定） | テキストは渡る。画像は宣言どおりには渡っていない（「既知の不整合」） |

ガードは3段:

1. **FileDialog の `accept`** — `acceptAttribute(kinds)` が `/v1/models` の `attachment_kinds` から動的に組む。
   ボタンの title も `attachmentButtonTitle`（「画像・テキストを添付」等）
2. **選択後の検査** — `rejectionReason` が種別・上限を見て、渡せないファイルは理由を出して弾く
   （スマホの FileDialog は `accept` を尊重しないことがあるため）。プリセットを切り替えて渡せなくなった
   添付も入力欄から外す
3. **送信時の 400** — `api/chat.py` の `_reject_unsupported_attachments` が、プリセットが受け取れない種別を
   含むリクエストを 400 で拒否する。文言は音声だけ専用（「音声を渡せるのは Gemini…」）、他は
   「{kind} は渡せません」の汎用文言。プリセットが解決できないときはここでは判定しない

`/v1/models`（`adapters/openai/router.py`）は各プリセットに `attachment_kinds` を付けて返し、
フロントの `Model` 型（`api/chat.ts`）→ `App.tsx` → `ChatView` → `MessageInput` へ渡る。

### 保存・配信・削除

- アップロード: `POST /api/chat/sessions/{id}/attachments`（複数可）。レスポンスは
  `[{"id", "url", "mime_type", "kind", "filename"}]`
- 配信: `GET /api/chat/attachments/{id}`。テキストは charset が無ければ `; charset=utf-8` を付けて返す
  （保存は原文のバイト列のまま）
- メッセージのレスポンス（`api/utils.py` の `message_to_dict` → `_attachment_to_dict`）は
  `attachments: [{"id", "mime_type", "filename"}]`（mime・filename は引けたときだけ）。
  フロントは mime から種別を導出して描き分ける
- セッション削除（`DELETE /api/chat/sessions/{id}`）で、そのセッションの添付の実ファイルを消す

### 入力欄と表示

- 選択はファイルダイアログのほか、**入力欄へのクリップボード貼り付け**でもできる（`handlePaste`）。
  クリップボードにテキストも載っているときは既定の貼り付けも止めない（Office やブラウザからの
  コピーは「テキスト＋画像」が同時に載るため）
- 入力欄のプレビューと吹き出し（`ChatBubbles/attachments.tsx`）は種別で描き分ける:
  画像はサムネイル、音声はファイル名チップ＋`<audio controls>`、テキストはファイル名チップ
  （吹き出し側はクリックで別タブ表示。入力欄のチップは送信前のローカルファイルなので別タブ表示しない）

### 種別ごとの差分

#### 画像

- 受け入れ: `image/*` をすべて受ける。プロバイダーが扱えない形式はプロバイダー側の変換で落ちる
  （claude_cli は jpeg / png / gif / webp 以外を捨てる）
- 受け取れるのは `sarashina` 以外（宣言上）

#### 音声 — 曲を聴かせる

- 受け入れ: `ALLOWED_AUDIO_MIME_TYPES`（= `audio/mpeg` / `audio/mp3` / `audio/wav` / `audio/x-wav` /
  `audio/ogg` / `audio/flac` / `audio/aac`。Gemini が inline_data で受け取れる形式に合わせる）
- **受け取れるのは `google`（Gemini）だけ**。他のプリセットでは入口で止まる
- `input_audio` の `format`（mp3 / wav / ogg / flac / aac）から google が mime を復元する。未知の format は
  パート化せず捨てる（不正な mime で API を落とさないため）
- 痕跡は `[音声を聴かせた]`（ファイル名は出さない）

#### テキスト — ファイルを読ませる

- 受け入れ: `text/*`・テキスト系 `application/*`、MIME が当てにならないときは `TEXT_EXTENSIONS`
  （`.txt` `.md` `.csv` `.json` `.yaml` `.py` `.ts` `.sh` `.srt` など）。上限 1 MB
- **全プロバイダーが受け取れる**（テキストパートはモデル能力に依存しない）
- 中身は `decode_text` で UTF-8（BOM 可）→ CP932 の順に試し、どちらでも読めなければ置換文字で読む
- `<file name="...">` で包む（名前は HTML エスケープ。ファイル名が無ければ `<file>`）。先頭の `\n\n` は
  claude_cli の `_content_text` がテキストパートを区切りなしで連結するための対策
- claude_cli は `<turn_context>` の手前をユーザ発言として `<ユーザ名>` タグで包むので、ファイルは
  「ユーザが渡したもの」側に入る
- 痕跡にファイル名を残す（`[テキストファイルを渡した: README.md]`）。「さっきの README」と言えるように。
  ファイル名が無いときは `[テキストファイルを渡した]`

## 設計判断と棄却案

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

## 制約・将来枠

- **音声の実機未確認**: テストは SDK 境界までのモックで、実際に Gemini へ曲を送って応答を得るところは
  通していない
- **サイズ・レイテンシ（未計測）**: Gemini の inline data はリクエスト 20MB 前後が上限で、超えると File API
  経由になる。Chotgor は base64 を毎回埋め込むため、長い曲はメモリとレイテンシに効く
- **音声の痕跡にファイル名を出すか（未判断）**: `filename` 列は全種別で埋まるので、出すなら
  `[音声を聴かせた: kalafina_hikari.mp3]` のように具体的にできる。現状はテキストだけ名前を出す
- **PDF（未実装）**: `claude_cli` 経由で Anthropic の `document` ブロックが通ることは実測済み
  （2026-08-19、PDF 内テキストの読み取りに成功）。同じ添付の抽象へ乗せられる。docx などの
  バイナリ文書は、テキスト抽出を挟むかモデルのネイティブ文書入力に渡すか未検討
- **動画（未実装）**: Gemini は対応。同じ経路に乗る
- **テキスト上限の設定化（未実装）**: `MAX_TEXT_ATTACHMENT_BYTES` は定数

### 既知の不整合（2026-12-10 棚卸し・未対応）

詳細は `docs/history/spec_audit_2026-12-10.md` を参照。

- **キャラクター削除で添付の実ファイルが残る**: `delete_character_cascade` はファイルを消さない
  （セッション削除は消す）。`uploads_dir` に孤児ファイルが溜まる
- **`anthropic` / `ollama` が画像を宣言しつつ渡していない**: 既定の `{"image", "text"}` を継承しているが、
  anthropic は `image_url` を Anthropic の image ブロックへ変換していない（推定: API エラー）、ollama は
  `_build_messages` でテキストパート以外を黙って捨てる。要件⑤「黙って捨てない」に反する
- **SVG**: `.svg` は `TEXT_EXTENSIONS` にあるが、ブラウザは `image/svg+xml` で送るので画像と判定され、
  claude_cli（対応 media_type 外）と google（`data:image/(\w+)` に合わない）で黙って捨てられる（推定）
- **プリセット切替で添付を外すとき理由を出さない**: `MessageInput` の切替時の処理は `setAttachmentError` を
  呼ばず、チップが黙って消えるだけ（軽微）

## 変更履歴

- 2026-03-10 1on1 で画像を送信・永続化・プレビュー表示（当時は `chat_images` テーブル・`/images` API・
  `ChatImage`）（`ce666af`）
- 2026-08-19 claude_cli でも添付画像を渡せるようにする（stream-json 入力へ一本化。最新ターンの画像だけ）（`b43889d`）
- 2026-08-20 音声添付の設計合意（`4c304ab`）。以下 Phase 1〜5 を同日実装（着手時点のテスト 2198 件）
  - Phase 1: 「画像」前提の汎用化。`chat_images` → `chat_attachments`、`chat_messages.images` → `attachments`、
    `ChatImage` → `ChatAttachment`、API `/images` → `/attachments`、`image_ids` → `attachment_ids`、
    `api/chat_images.py` → `api/chat_attachments.py`、`ChatBubbles/images.tsx` → `attachments.tsx`（`addf9b0`）
  - Phase 2: 添付の寿命を `content.py` へ引き上げ、google でも履歴の画像を送らなくなった。音声許可に
    `audio/x-wav` を追加（`749255b`）
  - Phase 3: 音声の受け入れ（`input_audio`・Gemini の Part 化）（`0b2148d`）
  - Phase 4: 入口ガード（`SUPPORTED_ATTACHMENT_KINDS`・`/v1/models` の `attachment_kinds`・`accept` 動的化・
    送信時 400）（`ded72de`）
  - Phase 5: 表示（`<audio>` プレイヤー・プレビュー）（`38e2747`）
- 2026-10-03 入力欄へのクリップボード貼り付けで添付できるようにする（`4de1202`）
- 2026-10-06 テキスト添付。種別 `text`・`resolve_upload_mime`・`chat_attachments.filename` 列
  （`_migrate_add_attachment_filename`）・1 MB 上限・`charset=utf-8` 配信・`<file>` タグ・名前付き痕跡。
  既定の能力宣言を `{"image", "text"}`、google を `{"image", "audio", "text"}` に（`ec40446`）。
  キャラクター向けガイドへ追記（`3d4d097`）
- 2026-10-17 sarashina プロバイダー追加。能力宣言は `{"text"}`（画像不可）（`23462ab`）
- 2026-11-03 棚卸しでテキスト添付の全設計項目が実装済みであることを確認（`3c99a00`）
- 2026-12-10 audio_attachment.md と text_attachment.md を本書へ統合しテンプレへ整形。着手前の現状表
  （旧 `chat_images.py` 等の行番号表）・Phase 表・改修ファイル見積もり・テスト観点を変更履歴へ畳んだ
  （テスト観点のうち寿命と痕跡・パートの出し分け・ホワイトリスト外 400・非対応プロバイダー 400・
  `attachment_kinds` は `tests/test_content.py` / `test_attachment_guard.py` / `test_text_attachment.py` /
  `test_google_provider.py` 等にある。マイグレーションの冪等性は実 DB のコピーで確認したのみ）。
  送信 API のパスを `/messages/stream` に、ファイル名は全種別で DB に保存している旨に、レスポンスの
  `attachments` に `filename` を含める旨に、sarashina（画像不可）を可否表に反映
