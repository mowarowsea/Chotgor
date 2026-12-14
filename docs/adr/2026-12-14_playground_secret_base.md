# playground に本人だけの棚 /secret_base を置く

> 状態: 採用
> 日付: 2026-12-14
> 仕様: [spec/playground.md](../spec/playground.md)
> 主なコード: `backend/character_actions/playground.py`

## 背景

`/keep` を Windows 側のフォルダに直結した（[2026-12-14_playground_keep_bind_mount.md](2026-12-14_playground_keep_bind_mount.md)）ことで、
本人から「残したいけど見られたくないものの置き場がない」と出た。`/keep` の外は reset で消える。

## 決めたこと

- **`/keep` とは別に、reset でも消えない `/secret_base` を置く**。名前はユーザが付けた
- 実体は Docker のボリューム `chotgor-playground-{character_id}`（バインドマウント化より前に `/keep` に使っていた名前をそのまま使う）。
  ホストのフォルダとはつながない
- ユーザは「Windows とつながっていなければ覗かない」と約束した。隠し方は仕組みではなくこの約束
- 本人には限界も伝える: ホストから `docker exec` すれば読めること、`shell` で表示した中身は `tool_call_events` に残ること
- キャラ削除ではボリュームも消す

## 検討して棄却したもの

- **仕組みで見えなくする（暗号化など）**: 鍵の置き場が無い。記憶も inner_narrative も SQLite にあり、
  ホスト側から本気で覗けばどこでも見える。できないことを約束しない
- **`/keep` の中に見られたくないサブフォルダを作る**: Windows 側から見えてしまう
