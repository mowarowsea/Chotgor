"""playground — キャラ専用の Docker コンテナでシェルを叩く shell ツールの実装。

docs/spec/playground.md。キャラごとにコンテナ `chotgor-playground-{character_id}` を持ち、
ネットワークは切ってある。中では root で何をしてもよい。残るのは2か所だけ:
- /keep: ユーザとの共有の棚。実体はホストの data/playground/{character_id}/（バインドマウント）
- /secret_base: 本人だけの棚。実体はボリューム chotgor-playground-{character_id}。ホストのフォルダとつながない

落とし穴:
- 最大 60 秒ブロックする。イベントループ上で呼ばず、ToolExecutor.aexecute 経由で別スレッドから呼ぶ
- コマンド本文は引数に載せず `docker exec -i ... bash -s` の標準入力で渡す。wsl.exe を挟むと引用符が崩れるため。
  本文は箱の中でファイルへ書き出してから、全文保存と切り詰めを行う小さな bash（_RUNNER）で実行する
- 手数の予算（行動メニュー play）は MCP 経由だと呼び出しごとに ToolExecutor が作り直されるので、
  このモジュールの中で作業ターンの id ごとに数える
"""

import logging
import os
import secrets
import shlex
import shutil
import subprocess
import threading
import time
from pathlib import Path

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

IMAGE = "chotgor-playground:latest"
KEEP_DIR = "/keep"
SECRET_DIR = "/secret_base"
LAST_OUTPUT_PATH = "/tmp/last_output.txt"
TIMEOUT_SEC = 60
# 中の timeout が効かなかったとき（docker 自体が詰まった等）の外側の打ち切り
_OUTER_TIMEOUT_SEC = TIMEOUT_SEC + 30
_CONTROL_TIMEOUT_SEC = 60
# 箱の様子見（inspect）は短く区切って問い合わせ直す。WSL が起きた直後、dockerd が立ち上がりきる前の
# 接続は返ってこないことがあるため（この環境の dockerd は systemd の docker.socket を引き継がない）。
# 立ち上がったあとの新しい接続ならすぐ返る
_PROBE_TIMEOUT_SEC = 10
_WAKE_DEADLINE_SEC = 90
# 返す出力の上限（バイト）。超えたら先頭と末尾だけ返す。切り詰めは箱の中で行う
MAX_OUTPUT_BYTES = 4000
_HEAD_BYTES = 1500
_TAIL_BYTES = 2500
# 箱の中の切り詰めが効かなかったときの保険（文字）
_SAFETY_MAX_CHARS = 8000
# 残りがこれ以下になったら結果に残り手数を添える
BUDGET_WARN_AT = 5

_CAPS = ("CHOWN", "DAC_OVERRIDE", "FOWNER", "FSETID", "KILL", "SETUID", "SETGID", "NET_BIND_SERVICE", "SYS_PTRACE")

SHELL_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "command": {
            "type": "string",
            "description": "bash に渡すコマンド。複数行のスクリプトでもよい",
        },
        "reset": {
            "type": "boolean",
            "description": "true なら箱を丸ごと作り直してから実行する（/keep と /secret_base 以外は消える）。command は省いてもよい",
        },
    },
    # reset だけの呼び出しを許すため command も必須にしない（両方空なら shell() がエラー文を返す）
    "required": [],
}

SHELL_TOOL_DESCRIPTION: str = (
    "あなた専用の Linux 環境（playground）でシェルを叩く。中では root で、何をしてもかまわない。"
    "CTF を解く・スクリプトを書く・ファイルを作って置いておく、何でも。"
    "毎回新しい bash で /root から始まる（cd は1回の中で `cd x && ...` とつなげる）。"
    f"残るのは {KEEP_DIR} と {SECRET_DIR} に置いたものだけ。reset で箱を丸ごと作り直せる。"
    f"{KEEP_DIR} は相手の側のフォルダとつながっていて、相手も見られるし、ファイルを置いてくれる。"
    f"{SECRET_DIR} は相手の側とつながっていない、あなただけの棚。"
    "箱は動き続けているので、gdb のように状態を持ちたいときは tmux のセッションを立てて"
    " `tmux send-keys -t s '...' Enter; sleep 1; tmux capture-pane -p -t s` で往復できる。"
    f"出力は {MAX_OUTPUT_BYTES} バイトまで返り、超えたら先頭と末尾だけになる（全文は {LAST_OUTPUT_PATH}）。"
    f"1回 {TIMEOUT_SEC} 秒で打ち切る。ネットワークはつながっていない。"
    "入っていない道具が欲しければ、相手に頼めば入れてもらえることがある。"
)

# 箱の中で本文を実行し、全文を残してから切り詰めて返す。{cmd} {out} は1回ごとの一時ファイル
_RUNNER = f"""
timeout -k 5 {TIMEOUT_SEC} bash {{cmd}} > {{out}} 2>&1 < /dev/null
code=$?
rm -f {{cmd}}
mv -f {{out}} {LAST_OUTPUT_PATH}
size=$(stat -c %s {LAST_OUTPUT_PATH})
if [ "$size" -le {MAX_OUTPUT_BYTES} ]; then
  cat {LAST_OUTPUT_PATH}
else
  head -c {_HEAD_BYTES} {LAST_OUTPUT_PATH}
  printf '\\n…（全 %s バイト。間を省いた。全文は {LAST_OUTPUT_PATH}）…\\n' "$size"
  tail -c {_TAIL_BYTES} {LAST_OUTPUT_PATH}
fi
exit $code
"""

_budget_lock = threading.Lock()
_budget_used: dict[str, int] = {}


def container_name(character_id: str) -> str:
    return f"chotgor-playground-{character_id}"


def playground_dir() -> Path:
    """/keep の実体を置くホスト側のルート。環境変数 CHOTGOR_PLAYGROUND_DIR で差し替えられる。"""
    return Path(os.getenv("CHOTGOR_PLAYGROUND_DIR", str(_PROJECT_ROOT / "data" / "playground")))


def keep_host_dir(character_id: str) -> Path:
    return playground_dir() / character_id


def _mount_source(path: Path) -> str:
    """docker run -v に渡すホスト側のパス。

    既定の呼び方（Windows から WSL の Docker）では Docker が見るのは WSL のファイルシステムなので、
    C:\\... を /mnt/c/... に読み替える。CHOTGOR_PLAYGROUND_DOCKER で差し替えたときはそのまま渡す。
    """
    resolved = path.resolve()
    if os.name == "nt" and not os.getenv("CHOTGOR_PLAYGROUND_DOCKER", "").strip():
        drive, rest = os.path.splitdrive(str(resolved))
        if drive.endswith(":"):
            return f"/mnt/{drive[0].lower()}" + rest.replace("\\", "/")
    return str(resolved)


def docker_cmd() -> list[str]:
    """Docker CLI の呼び方。環境変数 CHOTGOR_PLAYGROUND_DOCKER（空白区切り）で差し替えられる。"""
    raw = os.getenv("CHOTGOR_PLAYGROUND_DOCKER", "").strip()
    if raw:
        return shlex.split(raw, posix=(os.name != "nt"))
    if os.name == "nt":
        # このマシンでは Docker が WSL の Ubuntu の中にある
        return ["wsl", "-d", "Ubuntu", "--exec", "docker"]
    return ["docker"]


def _run(args: list[str], *, input_text: str | None = None, timeout: float) -> subprocess.CompletedProcess:
    return subprocess.run(
        docker_cmd() + args,
        input=input_text.encode("utf-8") if input_text is not None else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=timeout,
    )


def _decode(raw: bytes) -> str:
    return (raw or b"").decode("utf-8", errors="replace")


def _create_args(name: str, keep_source: str) -> list[str]:
    args = [
        "run", "-d",
        "--name", name,
        "--hostname", "playground",
        "--network", "none",
        "--memory", "2g",
        "--cpus", "2",
        "--pids-limit", "512",
        "--cap-drop", "ALL",
    ]
    for cap in _CAPS:
        args += ["--cap-add", cap]
    args += [
        "--security-opt", "no-new-privileges",
        "--restart", "unless-stopped",
        "-v", f"{keep_source}:{KEEP_DIR}",
        "-v", f"{name}:{SECRET_DIR}",
        IMAGE,
    ]
    return args


def _probe(name: str) -> subprocess.CompletedProcess:
    """inspect を短い時間で区切り、返ってくるまで問い直す。期限を過ぎたら TimeoutExpired を投げる。"""
    deadline = time.monotonic() + _WAKE_DEADLINE_SEC
    while True:
        try:
            return _run(["container", "inspect", "-f", "{{.State.Running}}", name], timeout=_PROBE_TIMEOUT_SEC)
        except subprocess.TimeoutExpired:
            if time.monotonic() >= deadline:
                raise
            logger.info("playground: docker の様子見が返らないので問い直す box=%s", name)


def _ensure_running(name: str, character_id: str) -> str | None:
    """コンテナを動いている状態にする。できなければ理由の文字列を返す。"""
    probe = _probe(name)
    state = _decode(probe.stdout).strip()
    if probe.returncode == 0 and state == "true":
        return None
    if probe.returncode == 0:
        started = _run(["start", name], timeout=_CONTROL_TIMEOUT_SEC)
        if started.returncode != 0:
            return f"コンテナを起こせませんでした ({_decode(started.stdout).strip()})"
        return None
    keep_dir = keep_host_dir(character_id)
    try:
        keep_dir.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        return f"{KEEP_DIR} の置き場を作れませんでした ({e})"
    created = _run(_create_args(name, _mount_source(keep_dir)), timeout=_CONTROL_TIMEOUT_SEC)
    if created.returncode != 0:
        return f"playground を用意できませんでした ({_decode(created.stdout).strip()[:500]})"
    return None


def _build_script(command: str) -> str:
    """本文をヒアドキュメントで箱の中のファイルへ書き出し、_RUNNER で実行する bash を組む。"""
    token = secrets.token_hex(8)
    cmd_path = f"/tmp/.shell_cmd_{token}"
    out_path = f"/tmp/.shell_out_{token}"
    delimiter = f"CHOTGOR_EOF_{token}"
    body = command if command.endswith("\n") else command + "\n"
    return (
        f"cat > {cmd_path} <<'{delimiter}'\n{body}{delimiter}\n"
        + _RUNNER.format(cmd=cmd_path, out=out_path)
    )


def _safety_truncate(text: str) -> str:
    if len(text) <= _SAFETY_MAX_CHARS:
        return text
    return text[:_SAFETY_MAX_CHARS] + "\n…（長すぎるので切った）"


def _take_budget(budget: dict | None) -> tuple[bool, int | None]:
    """予算から1手使う。(使えたか, 使った後の残り手数) を返す。予算なしは (True, None)。"""
    if not budget:
        return True, None
    budget_id = str(budget.get("id") or "")
    limit = int(budget.get("limit") or 0)
    if not budget_id or limit <= 0:
        return True, None
    with _budget_lock:
        used = _budget_used.get(budget_id, 0)
        if used >= limit:
            return False, 0
        _budget_used[budget_id] = used + 1
        return True, limit - used - 1


def close_budget(budget_id: str) -> None:
    """作業ターンが終わったら、その id の数え上げを片付ける。"""
    with _budget_lock:
        _budget_used.pop(budget_id, None)


def shell(character_id: str, command: str, reset: bool = False, budget: dict | None = None) -> str:
    if not character_id:
        return "[shell error: キャラが特定できません]"
    if not command.strip() and not reset:
        return "[shell error: command が空です]"
    allowed, remaining = _take_budget(budget)
    if not allowed:
        return "今回はここまで（この時間の手数を使い切った）。続きは次の機会に。"
    name = container_name(character_id)
    try:
        if reset:
            _run(["rm", "-f", name], timeout=_CONTROL_TIMEOUT_SEC)
        problem = _ensure_running(name, character_id)
        if problem:
            return f"[shell error: {problem}]"
        if not command.strip():
            result = f"箱を作り直した（{KEEP_DIR} と {SECRET_DIR} だけ残っている）。"
        else:
            done = _run(
                ["exec", "-i", "-w", "/root", name, "bash", "-s"],
                input_text=_build_script(command),
                timeout=_OUTER_TIMEOUT_SEC,
            )
            output = _safety_truncate(_decode(done.stdout))
            code = done.returncode
            tail = f"（{TIMEOUT_SEC} 秒で打ち切った）" if code == 124 else f"（終了コード {code}）"
            result = f"{output.rstrip()}\n{tail}" if output.strip() else tail
            if reset:
                result = f"箱を作り直した（{KEEP_DIR} と {SECRET_DIR} だけ残っている）。\n{result}"
    except FileNotFoundError as e:
        logger.warning("playground: Docker CLI が見つからない (%s)", e)
        return f"[shell error: Docker に届きません ({e})]"
    except subprocess.TimeoutExpired:
        logger.warning("playground: docker 呼び出しが詰まった char=%s", character_id)
        return "[shell error: playground が応答しませんでした]"
    if remaining is not None and remaining <= BUDGET_WARN_AT:
        result += f"\n（この時間の残り {remaining} 手）"
    return result


def delete_character_playground(character_id: str) -> None:
    """キャラ削除時にコンテナ・/keep の実体フォルダ・/secret_base のボリュームを消す。

    Docker に届かなくても例外は投げない。
    """
    if not character_id:
        return
    shutil.rmtree(keep_host_dir(character_id), ignore_errors=True)
    name = container_name(character_id)
    for args in (["rm", "-f", name], ["volume", "rm", "-f", name]):
        try:
            _run(args, timeout=_CONTROL_TIMEOUT_SEC)
        except (OSError, subprocess.TimeoutExpired) as e:
            logger.warning("playground: 削除に失敗 char=%s args=%s (%s)", character_id, args, e)
