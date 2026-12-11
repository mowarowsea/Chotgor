# 部屋と体の書き留め（look / note）

> 状態: 稼働中
> 最終更新: 2026-12-11（実装）
> 主なコード: `backend/character_actions/surroundings.py`, `backend/character_actions/executor.py`, `backend/character_actions/tool_specs.py`
> 関連: [character_resident_rules.md](character_resident_rules.md)（本人から見た条件）, [ARCHITECTURE.md](ARCHITECTURE.md) §2（キャラ削除）

## 概要

キャラ本人が、自分の部屋・相手の部屋・自分の体について、変わらない事実を書き留めて読み返すためのツール。
会話のたびに部屋の家具や体の特徴をその場で作ってしまう（捏造する）のを、本人が自分で書いた記述を見て防ぐ。

- `look(target)`: 書き留めた内容を読む
- `note(target, content)`: 全文を上書きする

`target` は `my_room`（自分の部屋）／`user_room`（相手の部屋）／`my_body`（自分の体）の3つ。

## 仕様

### 書くもの・書かないもの

- 書く: 身体的特徴・服装や髪型などのスタイル、部屋に何があるか、ちょっとした歴史
  （例: 「カーペットに茶色の染み。もわがコーヒーをこぼしたやつ」）
- 書かない: 短期的な状態（いま眠い・いま散らかっている・いま着ている服など）。ツール説明でそう伝える

### 保存

- `data/character_files/{character_id}/{target}.txt`（UTF-8 のテキスト）。環境変数 `CHARACTER_FILES_DIR` で置き場を差し替えられる
- `note` は全文上書き。一時ファイルに書いてから置き換える（書き込み途中で止まっても半端なファイルが残らない）
- 空の `content` で `note` すると、中身が空になる（消す手段を兼ねる）
- 置き場は保存口 `CharacterFileStore`（読む・書く・キャラ分を消す）の向こうに隔離している。`look` / `note` / キャラ削除は保存口だけを呼ぶ。
  既定はローカルの `LocalCharacterFileStore`。Google Drive 等へ移すときは実装を作って `set_store` で差し替える
- 書き手は本人だけ。UI・API からの編集口は作らない（読みたいときはファイルを直接開く）

### 露出

- 常駐ツール（1on1・うつつ・バッチ等、キャラ本人のツール一覧に常にある）
- `look` は未作成のファイルを「まだ何も書き留めていない」と返す（エラーにしない）
- `target` が3つ以外ならエラー文を返す

### キャラ削除

`data/character_files/{character_id}/` ごと消す（`memory/manager.delete_character_with_inscribed_memories`）。

## 設計判断と棄却案

- **システムプロンプトへ毎回注入する** — 本人が「見る」行為として扱いたい（look の名前どおり）。毎回の注入はトークンとキャッシュの両方に効く。
  必要なときに本人が見る方式にした
- **SQLite に持つ** — ユーザが「テキストファイル」で持つことを望んだ。手で開いて読める・直せるのも利点
- **追記モード（carve_narrative のような append）** — 部屋の様子は「いまの全体像」を保つもので、追記を重ねると矛盾が残る。全上書きのみ
- **`read_dear_ghost` とファイル読み込みを共通化する** — 重なるのは「読んで、無ければ文言を返す」数行だけ。DEAR_GHOST はリポジトリで版管理する文書で、
  外の置き場へ移す理由が無い。隔離は本人が書くデータ（こちら）の保存口だけにした
- **target を自由な名前にする** — 置き場が際限なく増える。3つに固定

## 制約・将来枠

- 文字数の上限は設けていない
- 相手の部屋（`user_room`）も本人の主観で書く。相手（ユーザ）が直す口はない

## 変更履歴

- 2026-12-11 実装
