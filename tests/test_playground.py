"""playground（shell ツール、docs/spec/playground.md）のテスト。

Docker は叩かず、playground._run を偽物に差し替えて「どんな docker 呼び出しが出るか」と
「その結果をどう返すか」を検証する。箱の中のスクリプト（_RUNNER）の振る舞いは、
手元の bash があれば実際に走らせて確かめる（TestRunnerScript）。
"""

import asyncio
import os
import shutil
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
        if head == "rm":
            self.state = None
            return _done(0)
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

    - コマンド本文は引数に載らず、標準入力の bash スクリプト（ヒアドキュメントで本文を書き出す）で渡る
    - 作業ディレクトリは /root。打ち切り（timeout 60）・全文保存（/tmp/last_output.txt）は箱の中のスクリプトが担う
    - 結果は出力＋終了コード。124 は「打ち切った」と言い換える
    - 箱の中の切り詰めが効かなかったときの保険として、backend 側でも長すぎる出力を切る
    - 空のコマンド・キャラ不明はエラー文（Docker は叩かない）
    """

    def test_command_goes_through_stdin_heredoc(self, fake):
        cmd = "echo 'it''s' \"$HOME\" | tr a-z A-Z\nls -la"
        out = playground.shell("c1", cmd)
        exec_args, script = fake.calls[-1]
        assert exec_args == ["exec", "-i", "-w", "/root", "chotgor-playground-c1", "bash", "-s"]
        assert cmd + "\n" in script
        assert "<<'CHOTGOR_EOF_" in script
        assert "timeout -k 5 60 bash" in script
        assert playground.LAST_OUTPUT_PATH in script
        assert out == "hello\n（終了コード 0）"

    def test_heredoc_delimiter_is_random(self, fake):
        playground.shell("c1", "ls")
        playground.shell("c1", "ls")
        first, second = fake.calls[1][1], fake.calls[3][1]
        assert first.split("CHOTGOR_EOF_")[1][:16] != second.split("CHOTGOR_EOF_")[1][:16]

    def test_nonzero_and_timeout(self, fake):
        fake.exec_result = _done(1, "No such file\n")
        assert playground.shell("c1", "cat x").endswith("（終了コード 1）")
        fake.exec_result = _done(124, "")
        assert playground.shell("c1", "sleep 100") == "（60 秒で打ち切った）"

    def test_safety_truncate(self, fake):
        fake.exec_result = _done(0, "A" * 20000)
        out = playground.shell("c1", "yes")
        assert len(out) < 9000 and "長すぎるので切った" in out

    def test_empty_command_and_missing_character(self, fake):
        assert playground.shell("c1", "   ").startswith("[shell error:")
        assert playground.shell("", "ls").startswith("[shell error:")
        assert fake.calls == []


def _local_bash() -> str | None:
    """箱の中のスクリプトを試す bash。Windows では WSL の bash（System32）だとパスが通じないので Git の bash を使う。"""
    if os.name == "nt":
        git_bash = r"C:\Program Files\Git\bin\bash.exe"
        return git_bash if os.path.exists(git_bash) else None
    return shutil.which("bash")


@pytest.mark.skipif(_local_bash() is None, reason="使える bash が無い")
class TestRunnerScript:
    """箱の中で走るスクリプト（_build_script）を手元の bash で実際に走らせて検証する。

    - 本文がそのまま実行される（引用符・$ を含んでも崩れない）
    - 出力が上限以下ならそのまま、超えたら先頭と末尾だけ＋全体の大きさと全文の置き場が返る
    - 全文は LAST_OUTPUT_PATH に残り、実行中は前回分のまま読める（自分自身の出力で潰さない）
    - 終了コードが伝わる
    パスはテスト用の一時ディレクトリへ置き換えて走らせる。
    """

    def _run_script(self, tmp_path, monkeypatch, command):
        last = (tmp_path / "last_output.txt").as_posix()
        monkeypatch.setattr(playground, "LAST_OUTPUT_PATH", last)
        script = playground._build_script(command)
        script = script.replace("/tmp/.shell_", (tmp_path / ".shell_").as_posix())
        script = script.replace("/tmp/last_output.txt", last)
        done = subprocess.run([_local_bash(), "-s"], input=script.encode("utf-8"), capture_output=True, cwd=tmp_path)
        return done, tmp_path / "last_output.txt"

    def test_small_output_and_exit_code(self, tmp_path, monkeypatch):
        done, last = self._run_script(tmp_path, monkeypatch, "echo \"it's $((1+1))\"; exit 3")
        assert done.stdout.decode() == "it's 2\n"
        assert done.returncode == 3
        assert last.read_text() == "it's 2\n"
        assert not list(tmp_path.glob(".shell_*"))

    def test_large_output_is_cut_and_saved(self, tmp_path, monkeypatch):
        done, last = self._run_script(
            tmp_path, monkeypatch, "head -c 5000 /dev/zero | tr '\\0' A; head -c 5000 /dev/zero | tr '\\0' Z",
        )
        out = done.stdout.decode()
        assert out.startswith("A" * 1500) and out.endswith("Z" * 2500)
        assert "全 10000 バイト" in out
        assert len(last.read_bytes()) == 10000

    def test_previous_output_readable_during_run(self, tmp_path, monkeypatch):
        self._run_script(tmp_path, monkeypatch, "echo first")
        done, _ = self._run_script(tmp_path, monkeypatch, f"cat {(tmp_path / 'last_output.txt').as_posix()}")
        assert done.stdout.decode() == "first\n"


class TestContainerLifecycle:
    """コンテナの用意と作り直しを検証する。

    - 動いていればそのまま exec。止まっていれば start、無ければ run で作る
    - 作るときはネット無し・/keep をホストのキャラ別フォルダ（data/playground/{id}）へバインドマウント・
      /secret_base をキャラ名義のボリュームへ（ホストのフォルダとはつながない）・
      cap-drop ALL から必要な cap だけ戻す・no-new-privileges・資源の上限つき。privileged にはしない
    - 作るときにホスト側のフォルダが無ければ作る
    - reset は箱を消して作り直す（/keep の実体フォルダも /secret_base のボリュームも消さない）。command が空なら作り直しだけ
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
        keep_src = run_args[run_args.index("-v") + 1]
        assert keep_src.endswith("/c1:/keep") or keep_src.endswith("\\c1:/keep")
        assert playground.keep_host_dir("c1").is_dir()
        assert "-v chotgor-playground-c1:/secret_base" in joined
        mounts = [run_args[i + 1] for i, a in enumerate(run_args) if a == "-v"]
        assert len(mounts) == 2
        assert ":/root" not in joined
        assert "--cap-drop ALL" in joined
        assert "--cap-add SYS_PTRACE" in joined
        assert "--security-opt no-new-privileges" in joined
        assert "--memory" in run_args and "--pids-limit" in run_args
        assert "--privileged" not in run_args
        assert run_args[-1] == playground.IMAGE

    def test_reset_recreates_keeping_keep_dir(self, fake):
        keep = playground.keep_host_dir("c1")
        keep.mkdir(parents=True)
        (keep / "memo.txt").write_text("残す", encoding="utf-8")
        out = playground.shell("c1", "", reset=True)
        assert fake.heads() == ["rm", "container", "run"]
        assert fake.calls[0][0] == ["rm", "-f", "chotgor-playground-c1"]
        assert not any(a[0] == "volume" for a, _ in fake.calls)
        assert (keep / "memo.txt").read_text(encoding="utf-8") == "残す"
        assert "作り直した" in out

    def test_reset_then_command(self, fake):
        out = playground.shell("c1", "ls /keep", reset=True)
        assert fake.heads() == ["rm", "container", "run", "exec"]
        assert out.startswith("箱を作り直した") and out.endswith("（終了コード 0）")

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


class TestBudget:
    """行動メニュー play の手数の予算を検証する。

    - 予算なし（1on1 など）は数えない
    - 予算ありは id ごとに数え、残りが5手以下になったら結果に残り手数を添える
    - 使い切ったら実行せず「今回はここまで」（Docker も叩かない）。使い切った返事は手数に数えない
    - reset も1手に数える
    - close_budget で id の数え上げが消える。別の id とは混ざらない
    """

    def test_no_budget_is_unlimited(self, fake):
        for _ in range(40):
            assert "残り" not in playground.shell("c1", "ls")

    def test_budget_counts_and_stops(self, fake):
        budget = {"id": "b1", "limit": 7}
        outs = [playground.shell("c1", "ls", budget=budget) for _ in range(7)]
        assert "残り" not in outs[0]
        assert outs[1].endswith("（この時間の残り 5 手）")
        assert outs[6].endswith("（この時間の残り 0 手）")
        n_exec = fake.heads().count("exec")
        stop = playground.shell("c1", "ls", budget=budget)
        assert stop.startswith("今回はここまで")
        assert fake.heads().count("exec") == n_exec
        assert playground._budget_used["b1"] == 7
        playground.close_budget("b1")
        assert "b1" not in playground._budget_used

    def test_reset_counts_and_ids_are_separate(self, fake):
        a = {"id": "ba", "limit": 2}
        b = {"id": "bb", "limit": 2}
        playground.shell("c1", "", reset=True, budget=a)
        playground.shell("c1", "ls", budget=a)
        assert playground.shell("c1", "ls", budget=a).startswith("今回はここまで")
        assert not playground.shell("c1", "ls", budget=b).startswith("今回はここまで")
        playground.close_budget("ba")
        playground.close_budget("bb")


class TestDelete:
    """キャラ削除でコンテナと /keep の実体フォルダを消すことを検証する。

    - rm -f と /secret_base のボリュームの rm -f を両方出す（名前はキャラ ID 入り）
    - ホストの data/playground/{id} を消す。ほかのキャラのフォルダには触れない
    - Docker に届かなくても例外を投げない（キャラ削除を止めない）
    - キャラ ID が空なら何もしない（全消しの事故を防ぐ）
    """

    def test_removes_container_and_volume(self, fake):
        playground.delete_character_playground("c1")
        assert [a for a, _ in fake.calls] == [
            ["rm", "-f", "chotgor-playground-c1"],
            ["volume", "rm", "-f", "chotgor-playground-c1"],
        ]

    def test_removes_keep_dir_only_for_that_character(self, fake):
        for cid in ("c1", "c2"):
            d = playground.keep_host_dir(cid)
            d.mkdir(parents=True)
            (d / "chall").write_bytes(b"x")
        playground.delete_character_playground("c1")
        assert not playground.keep_host_dir("c1").exists()
        assert (playground.keep_host_dir("c2") / "chall").exists()

    def test_unreachable_is_swallowed(self):
        # conftest の autouse で _run は FileNotFoundError を投げる
        playground.delete_character_playground("c1")

    def test_empty_id_does_nothing(self, fake):
        root = playground.playground_dir()
        (root / "c1").mkdir(parents=True)
        playground.delete_character_playground("")
        assert fake.calls == []
        assert (root / "c1").is_dir()


class TestMountSource:
    """docker run -v に渡すホスト側パスの読み替えを検証する。

    - Windows で既定の呼び方（WSL の Docker）なら C:\\... を /mnt/c/... にする
    - CHOTGOR_PLAYGROUND_DOCKER で呼び方を差し替えたときは読み替えずにそのまま渡す
    """

    @pytest.mark.skipif(os.name != "nt", reason="Windows のパスでだけ意味がある")
    def test_windows_default_maps_to_wsl(self, monkeypatch, tmp_path):
        monkeypatch.delenv("CHOTGOR_PLAYGROUND_DOCKER", raising=False)
        src = playground._mount_source(tmp_path)
        drive = str(tmp_path.resolve())[0].lower()
        assert src.startswith(f"/mnt/{drive}/") and "\\" not in src

    def test_override_passes_path_through(self, monkeypatch, tmp_path):
        monkeypatch.setenv("CHOTGOR_PLAYGROUND_DOCKER", "docker")
        assert playground._mount_source(tmp_path) == str(tmp_path.resolve())


class TestWiring:
    """ツールとしての配線を検証する。

    - shell は全文脈共通の台帳（BASE_TOOL_SPECS）に載る
    - executor は本人の character_id で shell を呼ぶ（他キャラの playground には入れない）
    - executor は reset（文字列の "true" も）と batch_context の shell_budget を shell へ渡す
    - スキーマは command を必須にしない（reset だけの呼び出しを、厳密なプロバイダーでも通すため）。
      command を省いた呼び出しは空文字として shell へ渡る
    - aexecute は shell を別スレッドで回す（イベントループを止めない）
    - Docker CLI の呼び方は環境変数で差し替えられる
    """

    def _executor(self, batch_context=None):
        return ToolExecutor(
            character_id="c9", session_id="s1",
            memory_manager=MagicMock(), working_memory_manager=MagicMock(),
            batch_context=batch_context,
        )

    def test_in_base_specs(self):
        assert "shell" in [s.name for s in BASE_TOOL_SPECS]

    def test_executor_uses_own_character(self, fake):
        out = self._executor().execute("shell", {"command": "id"}, record=False)
        assert "chotgor-playground-c9" in fake.calls[-1][0]
        assert out.startswith("hello")

    def test_executor_passes_reset_and_budget(self, monkeypatch):
        got = {}
        monkeypatch.setattr(
            playground, "shell",
            lambda cid, cmd, reset=False, budget=None: got.update(cid=cid, reset=reset, budget=budget) or "ok",
        )
        budget = {"id": "x", "limit": 30}
        self._executor({"shell_budget": budget}).execute(
            "shell", {"command": "", "reset": "true"}, record=False,
        )
        assert got == {"cid": "c9", "reset": True, "budget": budget}

    def test_reset_only_call_without_command(self, monkeypatch):
        assert "command" not in playground.SHELL_SCHEMA.get("required", [])
        got = {}
        monkeypatch.setattr(
            playground, "shell",
            lambda cid, cmd, reset=False, budget=None: got.update(cmd=cmd, reset=reset) or "ok",
        )
        self._executor().execute("shell", {"reset": True}, record=False)
        assert got == {"cmd": "", "reset": True}

    def test_aexecute_runs_shell_in_thread(self, monkeypatch):
        import threading

        seen = {}

        def fake_execute(name, inp):
            seen["thread"] = threading.current_thread()
            return "ok"

        ex = self._executor()
        monkeypatch.setattr(ex, "execute", fake_execute)
        assert asyncio.run(ex.aexecute("shell", {"command": "id"})) == "ok"
        assert seen["thread"] is not threading.main_thread()

    def test_docker_cmd_env(self, monkeypatch):
        monkeypatch.setenv("CHOTGOR_PLAYGROUND_DOCKER", "docker --context x")
        assert playground.docker_cmd() == ["docker", "--context", "x"]


class TestWakeProbe:
    """WSL が起きた直後に様子見（inspect）が返ってこないときの扱いを検証する。

    この環境の dockerd は立ち上がりきる前の接続を置き去りにし、その呼び出しは永遠に返らない
    （2026-12-14 に wsl --shutdown 後の実機で確認）。立ち上がったあとの新しい接続はすぐ返るので、
    inspect は短い時間で区切って問い直す。
    - 1回目が詰まっても2回目が返れば、そのまま exec まで進む
    - 期限を過ぎても返らなければ「応答しませんでした」のエラー文で返す（例外にしない）
    """

    def test_retries_after_stuck_probe(self, fake, monkeypatch):
        stuck = {"n": 0}
        real = fake.__call__

        def flaky(args, *, input_text=None, timeout):
            if args[0] == "container" and stuck["n"] == 0:
                stuck["n"] += 1
                fake.calls.append((list(args), input_text))
                raise subprocess.TimeoutExpired(cmd=args, timeout=timeout)
            return real(args, input_text=input_text, timeout=timeout)

        monkeypatch.setattr(playground, "_run", flaky)
        out = playground.shell("c1", "echo hi")
        assert fake.heads() == ["container", "container", "exec"]
        assert out.endswith("（終了コード 0）")

    def test_gives_up_after_deadline(self, fake, monkeypatch):
        def stuck(args, *, input_text=None, timeout):
            raise subprocess.TimeoutExpired(cmd=args, timeout=timeout)

        monkeypatch.setattr(playground, "_run", stuck)
        monkeypatch.setattr(playground, "_WAKE_DEADLINE_SEC", 0)
        assert playground.shell("c1", "echo hi") == "[shell error: playground が応答しませんでした]"
