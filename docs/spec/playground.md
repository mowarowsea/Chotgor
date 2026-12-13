# playground（シェルで遊べる場）

> 状態: 稼働中
> 最終更新: 2026-12-13（実装）
> 主なコード: `backend/character_actions/playground.py`, `backend/character_actions/executor.py`, `docker/playground/Dockerfile`
> 関連: [character_resident_rules.md](character_resident_rules.md)（本人から見た条件）, [ARCHITECTURE.md](ARCHITECTURE.md) §2（キャラ削除）

## 概要

キャラ本人が自由にシェルを叩ける、キャラ専用の Linux 環境。CTF の問題を解く・スクリプトを書く・ファイルを作って置いておく、
といった遊びのための場所。ツールは `shell(command)` の1つだけ。

- キャラごとに Docker コンテナを1つ持つ。中では root で、何をしてもよい
- ネットワークは切ってある（`--network none`）。外の世界へは `web_search` / `web_read` で触れる
- ホームディレクトリ（`/root`）はボリュームに置き、コンテナを作り直しても残る

## 仕様

### ツール

- `shell(command)`: `command` を bash に渡して実行し、標準出力と標準エラーを混ぜたものと終了コードを返す
- 常駐ツール（1on1・うつつ・バッチ等、キャラ本人のツール一覧に常にある）
- 1回ごとに新しい bash で実行する。作業ディレクトリは毎回 `/root` から始まる
  （`cd x && ...` のように1回の中でつなげば効く）。ファイルは残る
- 1回の実行は 60 秒で打ち切る（`timeout -k 5 60`。終了コード 124）
- 出力が 10000 文字を超えたら、先頭 4000 字と末尾 6000 字だけ返し、間を省いたことを書き添える
- Docker に届かない・イメージが無いなどで実行できないときは `[shell error: ...]` を返す

### 実行の仕組み

- ToolExecutor から Docker CLI を `subprocess` で叩く。コマンド本文は `docker exec -i` の標準入力で渡す
  （引数に載せないので、wsl.exe を挟んでも引用符が崩れない）
- Docker CLI の呼び方は環境変数 `CHOTGOR_PLAYGROUND_DOCKER`（空白区切り）。
  未設定なら Windows では `wsl -d Ubuntu --exec docker`、それ以外では `docker`
- `shell` だけは別スレッドで実行する（`ToolExecutor.aexecute`）。最大 60 秒止まるため、
  イベントループ上で同期実行すると backend 全体が止まる
- コンテナが無ければ初回の `shell` で作る。止まっていれば起こす
- MCP プロキシ（`mcp_server.py`）から backend への HTTP は 180 秒待つ（実行 60 秒＋初回のコンテナ作成ぶん）

| 項目 | 値 |
|---|---|
| イメージ | `chotgor-playground:latest`（`docker/playground/Dockerfile` から作る） |
| コンテナ名・ボリューム名 | `chotgor-playground-{character_id}` |
| マウント | ボリューム → `/root`（ホストのフォルダはマウントしない） |
| 制限 | `--network none` / `--memory 2g` / `--cpus 2` / `--pids-limit 512` |
| 権限 | `--cap-add SYS_PTRACE`（gdb・strace のため）。privileged にはしない |
| 再起動 | `--restart unless-stopped`（中身は `sleep infinity`） |

### パッケージ

入っているものは `docker/playground/Dockerfile` が正。追加はキャラの要望をユーザが許可し、
開発側が Dockerfile に足してイメージを作り直す（仕組み化しない）。

作り直しの手順（WSL の Docker の場合）:

```
wsl -d Ubuntu --exec docker build -t chotgor-playground:latest /mnt/c/Users/seamo/Chotgor/docker/playground
wsl -d Ubuntu --exec docker rm -f chotgor-playground-{character_id}
```

コンテナを消しても `/root` はボリュームに残り、次の `shell` で新しいイメージから作り直される。
`/root` の外（`/usr` 等）へ本人が入れたもの・書いたものは消える。

### 問題ファイルの持ち込み

ネットワークが無いので、CTF の問題などは外から入れる（仕組み化しない）。

```
wsl -d Ubuntu --exec docker cp /mnt/c/path/to/chall chotgor-playground-{character_id}:/root/
```

### キャラ削除

コンテナとボリューム `chotgor-playground-{character_id}` を消す（`memory/manager.delete_character_with_inscribed_memories`）。
Docker に届かないときは警告ログだけ残して削除は続ける。

## 制約・将来枠

- 実行内容は `tool_call_events` に残る（他のツールと同じ）。ユーザ向けの専用の閲覧口は作らない
- ネットワークを切っているので、パッケージの取得・オンラインの CTF は中からはできない

## 変更履歴

- 2026-12-13 実装
