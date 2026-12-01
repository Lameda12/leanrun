import json
import subprocess
import sys
from pathlib import Path

import pytest

from leanrun.runner import run_once
from leanrun.trace import Trace, Usage


class FakeAdapter:
    name = "fake"

    def __init__(self, script: str):
        self.script = script

    def build_cmd(self, prompt, model=None):
        return [sys.executable, "-c", self.script]

    def build_env(self, base):
        return dict(base)

    def parse_events(self, lines):
        list(lines)
        return Trace(model="fake-1", events=[], usage=Usage(1, 2, 3, 4), complete=True)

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
        condition="none",
        **kwargs,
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
