import json
import subprocess
import sys
from pathlib import Path

import pytest

from leanrun.runner import run_once
from leanrun.trace import Trace, Usage

SKILLS = Path(__file__).parent / "fixtures" / "skills"
WITH_SKILL = {"skill_id": "magic-number", "skills_root": SKILLS}


class FakeAdapter:
    name = "fake"
    skills_dir = ".fake/skills"

    def __init__(self, script: str):
        self.script = script

    def build_cmd(self, prompt, model, repo):
        return [sys.executable, "-c", self.script, prompt]

    def build_env(self, base, home):
        return dict(base)

    def parse_events(self, lines):
        list(lines)
        return Trace(
            model="fake-1",
            events=[],
            usage=Usage(1, 2, 3, 4),
            complete=True,
            skills_available=["magic-number"],
        )

    def version(self):
        return "0"


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    path = tmp_path / "repo"
    path.mkdir()
    for args in (
        ["init", "-q"],
        [
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@t",
            "commit",
            "-q",
            "--allow-empty",
            "-m",
            "i",
        ],
    ):
        subprocess.run(["git", "-C", str(path), *args], check=True)
    return path


def run(adapter, repo: Path, tmp_path: Path, **kwargs):
    meta = run_once(
        adapter,
        "p",
        repo=repo,
        ref="HEAD",
        out_root=tmp_path / "out",
        **{"condition": "none"} | kwargs,
    )
    run_dir = tmp_path / "out" / meta["run_id"]
    assert json.loads((run_dir / "meta.json").read_text()) == meta
    worktrees = subprocess.run(
        ["git", "-C", str(repo), "worktree", "list"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert len(worktrees.stdout.splitlines()) == 1
    return meta, run_dir


def test_saves_output_from_a_fresh_worktree(repo, tmp_path):
    meta, run_dir = run(FakeAdapter("import os; print(os.getcwd())"), repo, tmp_path)
    assert (run_dir / "raw.jsonl").read_text().strip().endswith("tree")
    assert meta["failure"] is None
    assert meta["model"] == "fake-1"
    assert meta["usage"]["total"] == 10


@pytest.mark.parametrize(
    ("script", "kwargs", "reason"),
    [
        ("raise SystemExit(3)", {}, "agent exited 3"),
        ("import time; time.sleep(30)", {"timeout": 0.5}, "timeout"),
    ],
)
def test_failed_runs_are_recorded(repo, tmp_path, script, kwargs, reason):
    meta, _ = run(FakeAdapter(script), repo, tmp_path, **kwargs)
    assert reason in meta["failure"]
    assert meta["usage"]["total"] == 10


def test_repo_without_commits_fails_loud(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path / "empty")], check=True)
    with pytest.raises(RuntimeError, match="rev-parse"):
        run(FakeAdapter(""), tmp_path / "empty", tmp_path)


SHOW = "import os, sys; print(os.path.exists('.fake/skills/magic-number/SKILL.md')); print(sys.argv[1])"


@pytest.mark.parametrize(
    ("condition", "installed", "inlined"),
    [("skill", True, False), ("inline", False, True), ("none", False, False)],
)
def test_conditions(repo, tmp_path, condition, installed, inlined):
    meta, run_dir = run(
        FakeAdapter(SHOW), repo, tmp_path, condition=condition, **WITH_SKILL
    )
    out = (run_dir / "raw.jsonl").read_text()
    assert out.splitlines()[0] == str(installed)
    assert ("# Magic number" in out) is inlined
    assert "description:" not in out
    assert meta["prompt"] == "p"
    assert meta["skill_fired"] is False
    assert meta["failure"] is None


def test_skill_condition_needs_a_skill(repo, tmp_path):
    with pytest.raises(RuntimeError, match="needs a skill"):
        run(FakeAdapter(""), repo, tmp_path, condition="skill")


@pytest.mark.parametrize("name", ["../x", "..", "missing"])
def test_bad_skill_names_fail_loud(repo, tmp_path, name):
    with pytest.raises(RuntimeError):
        run(FakeAdapter(""), repo, tmp_path, skill_id=name, skills_root=SKILLS)


@pytest.mark.parametrize(
    ("check", "passed", "exit_code"),
    [("test -f made", True, 0), ("echo nope; false", False, 1)],
)
def test_check_runs_in_the_worktree(repo, tmp_path, check, passed, exit_code):
    meta, run_dir = run(FakeAdapter("open('made', 'w')"), repo, tmp_path, check=check)
    assert (meta["passed"], meta["check_exit"]) == (passed, exit_code)
    assert (run_dir / "check.log").exists()
    assert meta["failure"] is None


def test_check_does_not_see_the_installed_skill(repo, tmp_path):
    meta, _ = run(
        FakeAdapter(""),
        repo,
        tmp_path,
        condition="skill",
        check="test ! -e .fake/skills/magic-number",
        **WITH_SKILL,
    )
    assert meta["passed"] is True


def test_check_timeout_is_a_failure(repo, tmp_path):
    meta, _ = run(FakeAdapter(""), repo, tmp_path, check="sleep 30", check_timeout=0.5)
    assert "check timeout" in meta["failure"] and meta["passed"] is False


def test_over_cap_run_is_killed_and_check_skipped(repo, tmp_path):
    script = "print('x', flush=True); import time; time.sleep(30)"
    meta, run_dir = run(
        FakeAdapter(script), repo, tmp_path, token_cap=9, check="true", timeout=20
    )
    assert meta["failure"] == "token cap: 10 > 9"
    assert (meta["passed"], meta["check_exit"]) == (False, None)
    assert not (run_dir / "check.log").exists()


def test_run_that_finishes_over_cap_still_fails(repo, tmp_path):
    meta, _ = run(FakeAdapter(""), repo, tmp_path, token_cap=9, check="true")
    assert meta["failure"] == "token cap: 10 > 9" and meta["passed"] is False


def test_child_processes_do_not_outlive_the_agent(repo, tmp_path):
    marker = tmp_path / "late"
    script = (
        "import subprocess, sys; subprocess.Popen([sys.executable, '-c', "
        f"\"import time; time.sleep(1); open({str(marker)!r}, 'w')\"])"
    )
    run(FakeAdapter(script), repo, tmp_path, check="sleep 2")
    assert not marker.exists()


def test_agent_and_check_do_not_see_the_harness_venv(repo, tmp_path, monkeypatch):
    venv = tmp_path / "venv"
    monkeypatch.setenv("VIRTUAL_ENV", str(venv))
    monkeypatch.setenv("PATH", f"{venv / 'bin'}:{sys.prefix}/bin:/usr/bin:/bin")
    probe = 'echo "${VIRTUAL_ENV:-unset} $PATH"'
    script = f"import subprocess; subprocess.run(['sh', '-c', {probe!r}])"
    meta, run_dir = run(FakeAdapter(script), repo, tmp_path, check=probe)
    assert meta["failure"] is None
    for log in ("raw.jsonl", "check.log"):
        assert (run_dir / log).read_text() == "unset /usr/bin:/bin\n"


class SilentAdapter(FakeAdapter):
    """Like Codex: no usage until the run completes, no skills list."""

    def parse_events(self, lines):
        list(lines)
        return Trace(
            model=None,
            events=[],
            usage=None,
            complete=False,
            skills_available=None,
        )


def test_missing_usage_is_null_not_zero(repo, tmp_path):
    meta, _ = run(
        SilentAdapter("print('x')"),
        repo,
        tmp_path,
        condition="skill",
        model="m",
        **WITH_SKILL,
    )
    assert meta["usage"] is None
    assert (meta["model"], meta["model_source"]) == ("m", "requested")
    assert meta["failure"] == "no final usage event in transcript"
