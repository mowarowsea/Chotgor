# 別れを決断したキャラの定義を退避し、削除しても残す

> 状態: 採用
> 日付: 2026-12-19
> 主なコード: `backend/services/estrangement.py`, `backend/api/characters.py`, `backend/api/ui/characters.py`

## 背景

別れを決断した（estranged）キャラと似た定義でキャラを作り直せないようにする検査はあったが、働いていなかった。

- 検査は REST の `POST /api/characters` だけにあり、管理UIの作成（`/ui/characters/new`）はサーバ側で直接 SQLite に書くため通らない
- 検査は LanceDB `definitions` の status=`estranged` の行を探すが、管理UIで作ったキャラは行そのものが無く、
  別れを決断したときの `mark_definition_estranged` は空振りしていた
- キャラ削除で定義も消えるため、削除して作り直せば抜けられた。REST の定義編集は status を `active` に戻していた

## 決めたこと

- 別れを決断した瞬間に、その時点の定義文を SQLite `estranged_definitions` へ退避し、LanceDB `definitions` へ
  status=`estranged` で登録する。2経路（なりゆきの退席判定・Chronicle 後の確認）は `mark_estranged` を共有する
- `definitions` に載せるのは別れを決断したキャラの定義だけにする。通常キャラの定義は検査に使わないので登録しない
- 作成と定義変更の検査は REST・管理UIの両方で `find_estranged_clone` を通す
- キャラを削除しても `estranged_definitions` と `definitions` の行は残す。再インデックスは `estranged_definitions` を正として作り直す

## 検討して棄却したもの

- **ベクトルだけを残し、定義文は残さない**: 文を持たないぶん軽いが、embedding model を変えて再インデックスすると
  前のモデルのベクトルとは比べられず、作り直す材料も無いので保護が消える
- **削除と一緒に消す（従来どおり）**: 削除して作り直せば別れを「なかったこと」にでき、検査の意味が無い
- **通常キャラの定義も `definitions` に載せ続ける**: 検索は estranged の行しか見ないので使い道が無く、
  作成・編集・削除のたびに同期する経路が増えるだけ
