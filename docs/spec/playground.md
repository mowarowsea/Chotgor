# playground（シェルで遊べる場）

> 状態: 稼働中
> 最終更新: 2026-12-16（reset だけの呼び出し・削除の別スレッド化）
> 主なコード: `backend/character_actions/playground.py`, `backend/character_actions/executor.py`, `docker/playground/Dockerfile`, `backend/services/actions/runner.py`（play）
> 関連: [character_resident_rules.md](character_resident_rules.md)（本人から見た条件）, [aliveness.md](aliveness.md) §5.3（行動メニュー play）, [ARCHITECTURE.md](ARCHITECTURE.md) §2（キャラ削除）

## 概要

キャラ本人が自由にシェルを叩ける、キャラ専用の Linux 環境。CTF の問題を解く・スクリプトを書く・ファイルを作って置いておく、
といった遊びのための場所。ツールは `shell(command, reset)` の1つだけ。

- キャラごとに Docker コンテナを1つ持つ。中では root で、何をしてもよい
- ネットワークは切ってある（`--network none`）。外の世界へは `web_search` / `web_read` で触れる
- 残るのは `/keep` と `/secret_base` の2か所だけ。箱（コンテナ）は本人がいつでも丸ごと作り直せる。何をどちらに置くかは本人が決める
- `/keep` はユーザとの共有の棚。実体はホスト側のフォルダ `data/playground/{character_id}/` で、ユーザはエクスプローラーから中を見たり、ファイルを置いたりできる
- `/secret_base` は本人だけの棚。実体は Docker のボリュームで、ホストのフォルダとはつながない。ユーザは覗かないと約束している（仕組みで隠せるわけではない。ホストから `docker exec` すれば読めるし、`shell` の出力は `tool_call_events` に残る）

## 仕様

### ツール

- `shell(command, reset)`: `command` を bash に渡して実行し、標準出力と標準エラーを混ぜたものと終了コードを返す
- 常駐ツール（1on1・うつつ・バッチ等、キャラ本人のツール一覧に常にある）
- 1回ごとに新しい bash で実行する。作業ディレクトリは毎回 `/root` から始まる
  （`cd x && ...` のように1回の中でつなげば効く）
- 箱は動き続けているので、プロセスは呼び出しをまたいで残る。gdb のように状態を持ちたいときは
  tmux のセッションを立て、`send-keys` → `sleep` → `capture-pane -p` で往復する（ツール説明で伝える）
- 1回の実行は 60 秒で打ち切る（`timeout -k 5 60`。終了コード 124）
- 出力は毎回 `/tmp/last_output.txt` に全文を残す（前回分を上書き。実行中は前回分のまま読める）。
  返すのは 4000 バイトまで。超えたら先頭 1500 バイトと末尾 2500 バイトだけ返し、全体の大きさと全文の置き場を書き添える
- `reset: true` で箱を消して新しく作る（このとき `command` は省ける。スキーマ上はどちらも必須にしていない）。`/keep` と `/secret_base` 以外（`/root` も含む）と動いていたプロセスは消える。
  `command` も渡せば、作り直した箱で続けて実行する
- Docker に届かない・イメージが無いなどで実行できないときは `[shell error: ...]` を返す

### 手数の予算（行動メニュー play の中だけ）

行動権の作業ターンのうち play（[aliveness.md](aliveness.md) §5.3）では、`shell` を叩ける回数に予算（30手）を置く。
1on1・うつつ・research・ponder では数えない。

- 予算は batch_context の `shell_budget`（`{"id": 作業ターンごとの一意値, "limit": 30}`）で ToolExecutor へ渡す。
  MCP プロキシ経由でも届く（Forget の `force_insert_memory` と同じ道）
- 使った回数は backend プロセス内で id ごとに数える（MCP 経由だと呼び出しごとに ToolExecutor が作り直されるため、
  executor には持たせられない）。作業ターンが終わったら runner が id を片付ける
- `reset` も1手に数える。予算切れの返事は数えない
- 残りが5手以下になったら、結果の末尾に「残り N 手」と添える
- 使い切ったあとの `shell` は実行せず「今回はここまで」と返す。その後の返答（わかったこと・続きのメモ・帰還）は普段どおり

予算が要るのは、作業ターンに時間の歯止めが無いため（プリセットの `timeout_seconds` は現状 Ollama しか読まない）。

### 実行の仕組み

- ToolExecutor から Docker CLI を `subprocess` で叩く。コマンド本文は `docker exec -i` の標準入力で渡す
  （引数に載せないので、wsl.exe を挟んでも引用符が崩れない）
- 出力の全文保存と切り詰めは、箱の中の小さな bash（`playground._RUNNER`）が行う。巨大な出力を丸ごと backend へ運ばない
- Docker CLI の呼び方は環境変数 `CHOTGOR_PLAYGROUND_DOCKER`（空白区切り）。
  未設定なら Windows では `wsl -d Ubuntu --exec docker`、それ以外では `docker`
- `shell` だけは別スレッドで実行する（`ToolExecutor.aexecute`）。最大 60 秒止まるため、
  イベントループ上で同期実行すると backend 全体が止まる
- コンテナが無ければ初回の `shell` で作る。止まっていれば起こす
- 箱の様子見（`docker container inspect`）は 10 秒で区切り、返るまで最大 90 秒問い直す。WSL が起きた直後、
  dockerd が立ち上がりきる前の接続は返ってこないため（この環境の dockerd は systemd の `docker.socket` を引き継がない。
  立ち上がったあとの新しい接続はすぐ返る）。WSL が止まっていたときの初回は 30 秒ほどかかる
- MCP プロキシ（`mcp_server.py`）から backend への HTTP は 180 秒待つ（実行 60 秒＋初回のコンテナ作成ぶん）

| 項目 | 値 |
|---|---|
| イメージ | `chotgor-playground:latest`（`docker/playground/Dockerfile` から作る） |
| コンテナ名 | `chotgor-playground-{character_id}` |
| マウント | ホストの `data/playground/{character_id}/` → `/keep`（バインドマウント。ほかのホストのフォルダはマウントしない）／ボリューム `chotgor-playground-{character_id}` → `/secret_base` |
| 制限 | `--network none` / `--memory 2g` / `--cpus 2` / `--pids-limit 512` |
| 権限 | `--cap-drop ALL` のうえで CHOWN・DAC_OVERRIDE・FOWNER・FSETID・KILL・SETUID・SETGID・NET_BIND_SERVICE・SYS_PTRACE（gdb・strace）だけ戻す。`--security-opt no-new-privileges`。privileged にはしない |
| seccomp | Docker の既定のまま。gdb の ASLR 無効化（`personality`）は拒否され、警告を出してそのまま動く |
| 再起動 | `--restart unless-stopped`（中身は `sleep infinity`） |

### パッケージ

入っているものは `docker/playground/Dockerfile` が正。追加はキャラの要望をユーザが許可し、
開発側が Dockerfile に足してイメージを作り直す（仕組み化しない）。

作り直しの手順（WSL の Docker の場合）:

```
wsl -d Ubuntu --exec docker build -t chotgor-playground:latest /mnt/c/Users/seamo/Chotgor/docker/playground
wsl -d Ubuntu --exec docker rm -f chotgor-playground-{character_id}
```

コンテナを消しても `/keep` はホスト側のフォルダに、`/secret_base` はボリュームに残り、次の `shell` で新しいイメージから作り直される。

### 問題ファイルの持ち込み

ネットワークが無いので、CTF の問題などは外から入れる（仕組み化しない）。
ホストの `data/playground/{character_id}/` に置けば、箱の中の `/keep` にそのまま現れ、reset でも消えない。

- ホストのフォルダは、ルートを環境変数 `CHOTGOR_PLAYGROUND_DIR` で差し替えられる（既定は `data/playground`）
- Docker が WSL の中にある既定の呼び方（`CHOTGOR_PLAYGROUND_DOCKER` 未設定の Windows）では、
  `C:\...` を `/mnt/c/...` に読み替えてマウントする。それ以外ではパスをそのまま渡す
- フォルダは初回の箱作りのときに作る
- Windows 側のフォルダを経由するので、`/keep` の中のファイル操作は箱の中のほかの場所より遅い。
  パーミッションも Windows 側の都合に従う（`chmod` が効かないことがある）

### キャラ削除

コンテナ・ホストのフォルダ `data/playground/{character_id}/`・ボリュームを消す（`memory/manager.delete_character_with_inscribed_memories`）。
`/secret_base` のボリューム `chotgor-playground-{character_id}` も消す。
Docker に届かないときは警告ログだけ残して削除は続ける。
削除の API は、この後片付けを含む削除全体を別スレッドで回す（WSL が寝ていると docker の呼び出しが長く返らず、
イベントループ上で待つと backend 全体が止まるため）。

## 制約・将来枠

- 実行内容は `tool_call_events` に残る（他のツールと同じ）。ユーザ向けの専用の閲覧口は作らない
- ネットワークを切っているので、パッケージの取得・オンラインの CTF は中からはできない
- 手数の予算は定数（30）。キャラ別の設定にするのは足りないとわかってから

## 変更履歴

- 2026-12-13 実装
- 2026-12-14 本人の要望で: 残る場所を `/root` から `/keep` へ・`reset`・出力の全文保存と切り詰めの縮小（1万字→4000バイト）・
  cap-drop と no-new-privileges・行動メニュー play と手数の予算
- 2026-12-14 `/keep` をボリュームからホスト側のフォルダ `data/playground/{character_id}/` へのバインドマウントに変更（ユーザが楽に受け渡しできるように）
- 2026-12-14 本人の要望で `/secret_base`（ホストとつながない本人だけの棚。ボリューム）を追加
- 2026-12-14 WSL が起きた直後に `shell` が返らなくなる問題を修正（様子見を短く区切って問い直す）
- 2026-12-16 `command` をスキーマの必須から外した（ツール説明どおり reset だけで呼べるように）。キャラ削除をイベントループの外で回すようにした
