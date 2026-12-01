import json
import os
import signal
import subprocess
import tempfile
import uuid
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from leanrun.adapters.base import Adapter


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {proc.stderr.strip()}")
    return proc.stdout.strip()


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _exec(argv: list[str], cwd: Path, env: dict, run_dir: Path, timeout: float) -> int:
    with (
        (run_dir / "raw.jsonl").open("wb") as out,
        (run_dir / "stderr.log").open("wb") as err,
    ):
        proc = subprocess.Popen(
            argv,
            cwd=cwd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=err,
            start_new_session=True,
        )
        try:
            return proc.wait(timeout=timeout)
        finally:
            if proc.poll() is None:
                # Kill the whole group so the agent's own subprocesses die too.
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()


def _record_trace(adapter: Adapter, run_dir: Path, meta: dict) -> None:
    raw = run_dir / "raw.jsonl"
    if not raw.exists():
        return
    try:
        with raw.open(encoding="utf-8") as lines:
            trace = adapter.parse_events(lines)
    except (OSError, ValueError) as e:
        meta["failure"] = meta["failure"] or f"parse failed: {e}"
        return
    meta["model"] = trace.model
    meta["usage"] = asdict(trace.usage) | {"total": trace.usage.total}
    meta["usage_complete"] = trace.complete
    if trace.error:
        meta["failure"] = meta["failure"] or f"agent error: {trace.error}"
    elif not trace.complete:
        meta["failure"] = meta["failure"] or "no result event in transcript"


def run_once(
    adapter: Adapter,
    prompt: str,
    *,
    repo: Path,
    ref: str,
    out_root: Path,
    condition: str,
    model: str | None = None,
    task_id: str | None = None,
    skill_id: str | None = None,
    run_index: int = 0,
    timeout: float = 600,
) -> dict:
    """Run one agent invocation in a fresh worktree. Returns the meta dict."""
    try:
        sha = _git(repo, "rev-parse", "--verify", f"{ref}^{{commit}}")
    except RuntimeError as e:
        raise RuntimeError(
            f"no commit {ref!r} in {repo}: commit first, or pass --repo/--ref ({e})"
        ) from e
    run_id = f"{datetime.now(UTC):%Y%m%dT%H%M%S}-{uuid.uuid4().hex[:6]}"
    run_dir = out_root / run_id
    run_dir.mkdir(parents=True)

    meta = {
        "run_id": run_id,
        "agent": adapter.name,
        "agent_version": None,
        "model": None,
        "requested_model": model,
        "condition": condition,
        "task_id": task_id,
        "skill_id": skill_id,
        "run_index": run_index,
        "prompt": prompt,
        "repo": str(repo),
        "base_ref": sha,
        "argv": None,
        "start": _now(),
        "end": None,
        "exit_code": None,
        "failure": None,
        "usage": None,
        "usage_complete": False,
    }
    try:
        meta["agent_version"] = adapter.version()
        meta["argv"] = argv = adapter.build_cmd(prompt, model)
        # Outside the repo, so no parent CLAUDE.md is picked up.
        with tempfile.TemporaryDirectory(prefix="leanrun-") as tmp:
            tree = Path(tmp) / "tree"
            _git(repo, "worktree", "add", "--detach", str(tree), sha)
            try:
                env = adapter.build_env(os.environ)
                meta["exit_code"] = _exec(argv, tree, env, run_dir, timeout)
                if meta["exit_code"] != 0:
                    meta["failure"] = f"agent exited {meta['exit_code']}"
            finally:
                _git(repo, "worktree", "remove", "--force", str(tree))
    except subprocess.TimeoutExpired:
        meta["failure"] = f"timeout after {timeout}s"
    except BaseException as e:
        meta["failure"] = f"{type(e).__name__}: {e}"
        raise
    finally:
        meta["end"] = _now()
        _record_trace(adapter, run_dir, meta)
        (run_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta
