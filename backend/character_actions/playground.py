"""playground — キャラ専用の Docker コンテナでシェルを叩く shell ツールの実装。

docs/spec/playground.md。キャラごとにコンテナ・ボリューム `chotgor-playground-{character_id}` を持ち、
ネットワークは切ってある。中では root で何をしてもよい。

落とし穴:
- 最大 60 秒ブロックする。イベントループ上で呼ばず、ToolExecutor.aexecute 経由で別スレッドから呼ぶ
- コマンド本文は `docker exec -i` の標準入力で渡す。引数に載せると wsl.exe を挟んだとき引用符が崩れる
"""

import logging
import os
import shlex
import subprocess

logger = logging.getLogger(__name__)

IMAGE = "chotgor-playground:latest"
TIMEOUT_SEC = 60
# 中の timeout が効かなかったとき（docker 自体が詰まった等）の外側の打ち切り
_OUTER_TIMEOUT_SEC = TIMEOUT_SEC + 30
_CONTROL_TIMEOUT_SEC = 60
MAX_OUTPUT_CHARS = 10000
_HEAD_CHARS = 4000
_TAIL_CHARS = 6000

SHELL_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "command": {
            "type": "string",
            "description": "bash に渡すコマンド。複数行のスクリプトでもよい",
        },
    },
    "required": ["command"],
}

SHELL_TOOL_DESCRIPTION: str = (
    "あなた専用の Linux 環境（playground）でシェルを叩く。中では root で、何をしてもかまわない。"
    "CTF を解く・スクリプトを書く・ファイルを作って置いておく、何でも。"
    "毎回新しい bash で /root から始まる（cd は1回の中で `cd x && ...` とつなげる）。/root のファイルは残る。"
    f"1回 {TIMEOUT_SEC} 秒で打ち切る。ネットワークはつながっていない。"
    "入っていない道具が欲しければ、相手に頼めば入れてもらえることがある。"
)


def container_name(character_id: str) -> str:
    return f"chotgor-playground-{character_id}"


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


def _ensure_running(name: str) -> str | None:
    """コンテナを動いている状態にする。できなければ理由の文字列を返す。"""
    probe = _run(["container", "inspect", "-f", "{{.State.Running}}", name], timeout=_CONTROL_TIMEOUT_SEC)
    state = _decode(probe.stdout).strip()
    if probe.returncode == 0 and state == "true":
        return None
    if probe.returncode == 0:
        started = _run(["start", name], timeout=_CONTROL_TIMEOUT_SEC)
        if started.returncode != 0:
            return f"コンテナを起こせませんでした ({_decode(started.stdout).strip()})"
        return None
    created = _run(
        [
            "run", "-d",
            "--name", name,
            "--hostname", "playground",
            "--network", "none",
            "--memory", "2g",
            "--cpus", "2",
            "--pids-limit", "512",
            "--cap-add", "SYS_PTRACE",
            "--restart", "unless-stopped",
            "-v", f"{name}:/root",
            IMAGE,
        ],
        timeout=_CONTROL_TIMEOUT_SEC,
    )
    if created.returncode != 0:
        return f"playground を用意できませんでした ({_decode(created.stdout).strip()[:500]})"
    return None


def _truncate(text: str) -> str:
    if len(text) <= MAX_OUTPUT_CHARS:
        return text
    omitted = len(text) - _HEAD_CHARS - _TAIL_CHARS
    return f"{text[:_HEAD_CHARS]}\n…（ここで {omitted} 文字省略）…\n{text[-_TAIL_CHARS:]}"


def shell(character_id: str, command: str) -> str:
    if not character_id:
        return "[shell error: キャラが特定できません]"
    if not command.strip():
        return "[shell error: command が空です]"
    name = container_name(character_id)
    try:
        problem = _ensure_running(name)
        if problem:
            return f"[shell error: {problem}]"
        done = _run(
            ["exec", "-i", "-w", "/root", name, "timeout", "-k", "5", str(TIMEOUT_SEC), "bash", "-s"],
            input_text=command,
            timeout=_OUTER_TIMEOUT_SEC,
        )
    except FileNotFoundError as e:
        logger.warning("playground: Docker CLI が見つからない (%s)", e)
        return f"[shell error: Docker に届きません ({e})]"
    except subprocess.TimeoutExpired:
        logger.warning("playground: docker 呼び出しが詰まった char=%s", character_id)
        return "[shell error: playground が応答しませんでした]"
    output = _truncate(_decode(done.stdout))
    code = done.returncode
    if code == 124:
        tail = f"（{TIMEOUT_SEC} 秒で打ち切った）"
    else:
        tail = f"（終了コード {code}）"
    return f"{output.rstrip()}\n{tail}" if output.strip() else tail


def delete_character_playground(character_id: str) -> None:
    """キャラ削除時にコンテナとボリュームを消す。Docker に届かなくても例外は投げない。"""
    if not character_id:
        return
    name = container_name(character_id)
    for args in (["rm", "-f", name], ["volume", "rm", "-f", name]):
        try:
            _run(args, timeout=_CONTROL_TIMEOUT_SEC)
        except (OSError, subprocess.TimeoutExpired) as e:
            logger.warning("playground: 削除に失敗 char=%s args=%s (%s)", character_id, args, e)
