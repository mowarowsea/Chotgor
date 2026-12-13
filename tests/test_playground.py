"""playground（shell ツール、docs/spec/playground.md）のテスト。

Docker は叩かず、playground._run を偽物に差し替えて「どんな docker 呼び出しが出るか」と
「その結果をどう返すか」を検証する。
"""

import asyncio
import subprocess
from unittest.mock import MagicMock

import pytest

from backend.character_actions import playground
from backend.character_actions.executor import ToolExecutor
from backend.character_actions.tool_specs import BASE_TOOL_SPECS


def _done(code: int = 0, out: str = "") -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess(args=[], returncode=code, stdout=out.encode("utf-8"))


class FakeDocker:
    """docker の部分コマンド（inspect / start / run / exec / rm …）ごとに返事を決める偽物。

    calls に (args, input_text) を順に積む。
    """

    def __init__(self, *, state: str | None = "true", exec_result=None, run_code: int = 0):
        # state: None=コンテナ無し / "true"=動いている / "false"=止まっている
        self.state = state
        self.exec_result = exec_result or _done(0, "hello\n")
        self.run_code = run_code
        self.calls: list[tuple[list[str], str | None]] = []

    def __call__(self, args, *, input_text=None, timeout):
        self.calls.append((list(args), input_text))
        head = args[0]
        if head == "container":
            if self.state is None:
                return _done(1, "Error: No such container")
            return _done(0, self.state + "\n")
        if head == "start":
            return _done(0)
        if head == "run":
            return _done(self.run_code, "" if self.run_code == 0 else "Unable to find image")
        if head == "exec":
            if isinstance(self.exec_result, Exception):
                raise self.exec_result
            return self.exec_result
        return _done(0)

    def heads(self) -> list[str]:
        return [a[0] for a, _ in self.calls]


@pytest.fixture
def fake(monkeypatch):
    f = FakeDocker()
    monkeypatch.setattr(playground, "_run", f)
    return f


class TestShellExecution:
    """shell の実行と結果の返し方を検証する。

    - コマンド本文は引数ではなく標準入力で bash -s に渡る（wsl.exe を挟んでも引用符が崩れないため）
    - 作業ディレクトリは /root、中の timeout で 60 秒に打ち切る指定が付く
    - 結果は出力＋終了コード。124 は「打ち切った」と言い換える
    - 長い出力は先頭と末尾だけ残し、省いた文字数を書き添える
    - 空のコマンド・キャラ不明はエラー文（Docker は叩かない）
    """

    def test_command_goes_through_stdin(self, fake):
        cmd = "echo 'it''s' \"$HOME\" | tr a-z A-Z\nls -la"
        out = playground.shell("c1", cmd)
        exec_args, stdin = fake.calls[-1]
        assert exec_args[:2] == ["exec", "-i"]
        assert "-w" in exec_args and exec_args[exec_args.index("-w") + 1] == "/root"
        assert "chotgor-playground-c1" in exec_args
        assert exec_args[-6:] == ["timeout", "-k", "5", "60", "bash", "-s"]
        assert stdin == cmd
        assert cmd not in " ".join(exec_args)
        assert out == "hello\n（終了コード 0）"

    def test_nonzero_and_timeout(self, fake):
        fake.exec_result = _done(1, "No such file\n")
        assert playground.shell("c1", "cat x").endswith("（終了コード 1）")
        fake.exec_result = _done(124, "")
        assert playground.shell("c1", "sleep 100") == "（60 秒で打ち切った）"

    def test_long_output_truncated(self, fake):
        body = "A" * 5000 + "M" * 3000 + "Z" * 7000
        fake.exec_result = _done(0, body)
        out = playground.shell("c1", "yes")
        assert out.startswith("A" * 4000)
        assert "（ここで 5000 文字省略）" in out
        assert ("Z" * 6000) in out and "M" not in out

    def test_empty_command_and_missing_character(self, fake):
        assert playground.shell("c1", "   ").startswith("[shell error:")
        assert playground.shell("", "ls").startswith("[shell error:")
        assert fake.calls == []


class TestContainerLifecycle:
    """コンテナの用意を検証する。

    - 動いていればそのまま exec
    - 止まっていれば start してから exec
    - 無ければ run で作る。ネット無し・/root をキャラ名義のボリュームへ・ptrace 許可・資源の上限つき
    - 作れない（イメージが無い等）・Docker に届かない・詰まった、はエラー文で返す（例外にしない）
    """

    def test_running(self, fake):
        playground.shell("c1", "ls")
        assert fake.heads() == ["container", "exec"]

    def test_stopped_is_started(self, fake):
        fake.state = "false"
        playground.shell("c1", "ls")
        assert fake.heads() == ["container", "start", "exec"]

    def test_missing_is_created_isolated(self, fake):
        fake.state = None
        playground.shell("c1", "ls")
        assert fake.heads() == ["container", "run", "exec"]
        run_args = fake.calls[1][0]
        joined = " ".join(run_args)
        assert "--network none" in joined
        assert "-v chotgor-playground-c1:/root" in joined
        assert "--cap-add SYS_PTRACE" in joined
        assert "--memory" in run_args and "--pids-limit" in run_args
        assert "--privileged" not in run_args
        assert run_args[-1] == playground.IMAGE

    def test_create_failure(self, fake):
        fake.state = None
        fake.run_code = 125
        out = playground.shell("c1", "ls")
        assert out.startswith("[shell error:") and "Unable to find image" in out
        assert "exec" not in fake.heads()

    def test_docker_unreachable(self, monkeypatch):
        def boom(*a, **k):
            raise FileNotFoundError("wsl")
        monkeypatch.setattr(playground, "_run", boom)
        assert playground.shell("c1", "ls").startswith("[shell error: Docker に届きません")

    def test_hang(self, fake):
        fake.exec_result = subprocess.TimeoutExpired(cmd="docker", timeout=90)
        assert playground.shell("c1", "ls").startswith("[shell error:")


class TestDelete:
    """キャラ削除でコンテナとボリュームを消すことを検証する。

    - rm -f とボリュームの rm -f を両方出す（名前はキャラ ID 入り）
    - Docker に届かなくても例外を投げない（キャラ削除を止めない）
    - キャラ ID が空なら何もしない（全消しの事故を防ぐ）
    """

    def test_removes_container_and_volume(self, fake):
        playground.delete_character_playground("c1")
        assert [a for a, _ in fake.calls] == [
            ["rm", "-f", "chotgor-playground-c1"],
            ["volume", "rm", "-f", "chotgor-playground-c1"],
        ]

    def test_unreachable_is_swallowed(self):
        # conftest の autouse で _run は FileNotFoundError を投げる
        playground.delete_character_playground("c1")

    def test_empty_id_does_nothing(self, fake):
        playground.delete_character_playground("")
        assert fake.calls == []


class TestWiring:
    """ツールとしての配線を検証する。

    - shell は全文脈共通の台帳（BASE_TOOL_SPECS）に載る
    - executor は本人の character_id で shell を呼ぶ（他キャラの playground には入れない）
    - aexecute は shell を別スレッドで回す（イベントループを止めない）。他のツールは従来どおり同期
    - Docker CLI の呼び方は環境変数で差し替えられる
    """

    def _executor(self):
        return ToolExecutor(
            character_id="c9", session_id="s1",
            memory_manager=MagicMock(), working_memory_manager=MagicMock(),
        )

    def test_in_base_specs(self):
        assert "shell" in [s.name for s in BASE_TOOL_SPECS]

    def test_executor_uses_own_character(self, fake):
        out = self._executor().execute("shell", {"command": "id"}, record=False)
        assert "chotgor-playground-c9" in fake.calls[-1][0]
        assert out.startswith("hello")

    def test_aexecute_runs_shell_in_thread(self, monkeypatch):
        import threading

        seen = {}

        def fake_shell(cid, cmd):
            seen["thread"] = threading.current_thread()
            return "ok"

        monkeypatch.setattr(playground, "shell", fake_shell)
        ex = self._executor()
        monkeypatch.setattr(ex, "execute", lambda name, inp: fake_shell("c9", inp["command"]))
        assert asyncio.run(ex.aexecute("shell", {"command": "id"})) == "ok"
        assert seen["thread"] is not threading.main_thread()

    def test_docker_cmd_env(self, monkeypatch):
        monkeypatch.setenv("CHOTGOR_PLAYGROUND_DOCKER", "docker --context x")
        assert playground.docker_cmd() == ["docker", "--context", "x"]
