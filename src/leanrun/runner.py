import io
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from collections.abc import Callable, Mapping
from contextlib import suppress
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from leanrun.adapters.base import Adapter

CONDITIONS = ("skill", "inline", "none")
TOKEN_CAP = 400_000
_POLL_SECONDS = 1.0


class TokenCapError(Exception):
    """The running agent has to be stopped: over the cap, or its usage is unreadable."""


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


def _exec(
    argv: list[str],
    cwd: Path,
    env: dict[str, str],
    out_path: Path,
    err_path: Path | None,
    timeout: float,
    watch: Callable[[], None] = lambda: None,
) -> int:
    """Run argv with output going straight to disk. err_path None merges stderr."""
    with out_path.open("wb") as out, (err_path or Path(os.devnull)).open("wb") as err:
        proc = subprocess.Popen(
            argv,
            cwd=cwd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=err if err_path else subprocess.STDOUT,
            start_new_session=True,
        )
        deadline = time.monotonic() + timeout
        try:
            while True:
                left = max(0.0, deadline - time.monotonic())
                try:
                    return proc.wait(timeout=min(left, _POLL_SECONDS))
                except subprocess.TimeoutExpired:
                    if time.monotonic() >= deadline:
                        raise subprocess.TimeoutExpired(argv, timeout) from None
                    watch()
        finally:
            # Kill the whole group, so nothing the process started outlives it.
            with suppress(ProcessLookupError, PermissionError):
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()


def _clean_env(base: Mapping[str, str]) -> dict[str, str]:
    """Drop what `uv run` adds, so runs never see leanrun's own dependencies."""
    added = ("VIRTUAL_ENV", "UV", "UV_RUN_RECURSION_DEPTH")
    env = {k: v for k, v in base.items() if k not in added}
    venvs = [base.get("VIRTUAL_ENV")]
    if sys.prefix != sys.base_prefix:
        venvs.append(sys.prefix)
    own = {str(Path(v) / "bin") for v in venvs if v}
    if "PATH" in env:
        paths = env["PATH"].split(os.pathsep)
        env["PATH"] = os.pathsep.join(p for p in paths if p not in own)
    return env


def _cap_reason(total: int, cap: int) -> str:
    return f"token cap: {total} > {cap}"


def _enforce_cap(adapter: Adapter, raw: Path, cap: int) -> None:
    try:
        data = raw.read_bytes()
        complete = data[: data.rfind(b"\n") + 1].decode()
        usage = adapter.parse_events(io.StringIO(complete)).usage
    except (OSError, ValueError) as e:
        # A cap that cannot be measured cannot be enforced.
        raise TokenCapError(f"parse failed: {e}") from e
    if usage and usage.total > cap:
        raise TokenCapError(_cap_reason(usage.total, cap))


def _skill_body(skill_md: Path) -> str:
    text = skill_md.read_text(encoding="utf-8")
    if not text.startswith("---\n"):
        return text.strip()
    _, fence, body = text[4:].partition("\n---\n")
    if not fence:
        raise RuntimeError(f"unterminated frontmatter in {skill_md}")
    return body.strip()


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
    meta["model"] = trace.model or meta["requested_model"]
    meta["model_source"] = "transcript" if trace.model else "requested"
    if trace.usage:
        meta["usage"] = asdict(trace.usage) | {"total": trace.usage.total}
    meta["usage_complete"] = trace.complete
    meta["skills_loaded"] = trace.skills_loaded
    skill = meta["skill_id"]
    meta["skill_fired"] = skill in trace.skills_loaded if skill else None
    available = trace.skills_available
    if trace.usage and trace.usage.total > meta["token_cap"]:
        meta["failure"] = _cap_reason(trace.usage.total, meta["token_cap"])
    elif (
        meta["condition"] == "skill"
        and available is not None
        and skill not in available
    ):
        meta["failure"] = meta["failure"] or f"skill {skill!r} not visible to the agent"
    elif trace.error:
        meta["failure"] = meta["failure"] or f"agent error: {trace.error}"
    elif not trace.complete:
        meta["failure"] = meta["failure"] or "no final usage event in transcript"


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
    skills_root: Path = Path("skills"),
    check: str | None = None,
    token_cap: int = TOKEN_CAP,
    run_index: int = 0,
    timeout: float = 600,
    check_timeout: float = 120,
) -> dict:
    """Run one agent invocation in a fresh worktree. Returns the meta dict."""
    if condition not in CONDITIONS:
        raise RuntimeError(f"unknown condition {condition!r}")
    if skill_id is None and condition != "none":
        raise RuntimeError(f"condition {condition!r} needs a skill")
    source = None
    if skill_id is not None:
        if Path(skill_id).name != skill_id or skill_id in ("", ".", ".."):
            raise RuntimeError(f"skill name {skill_id!r} must be a single folder name")
        source = skills_root / skill_id
        if not (source / "SKILL.md").is_file():
            raise RuntimeError(f"no SKILL.md in {source}")
    # shortcut: inline carries SKILL.md only; add bundled files when a skill under test needs them.
    agent_prompt = (
        f"{_skill_body(source / 'SKILL.md')}\n\n{prompt}"
        if condition == "inline"
        else prompt
    )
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
        "model_source": None,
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
        "token_cap": token_cap,
        "skills_loaded": None,
        "skill_fired": None,
        "check_cmd": check,
        "check_exit": None,
        "passed": None,
    }
    try:
        meta["agent_version"] = adapter.version()
        common = _git(repo, "rev-parse", "--path-format=absolute", "--git-common-dir")
        main_checkout = Path(common).resolve().parent
        meta["argv"] = argv = adapter.build_cmd(agent_prompt, model, main_checkout)
        # Outside the repo, so no parent CLAUDE.md is picked up.
        with tempfile.TemporaryDirectory(prefix="leanrun-") as tmp:
            tree = Path(tmp) / "tree"
            home = Path(tmp) / "home"
            home.mkdir()
            _git(repo, "worktree", "add", "--detach", str(tree), sha)
            try:
                installed = None
                if skill_id is not None:
                    installed = tree / adapter.skills_dir / skill_id
                    if installed.exists():
                        raise RuntimeError(
                            f"base ref already has {adapter.skills_dir}/{skill_id}"
                        )
                if condition == "skill":
                    shutil.copytree(source, installed)  # follows symlinks: real copies
                raw = run_dir / "raw.jsonl"
                base_env = _clean_env(os.environ)
                env = adapter.build_env(base_env, home)
                try:
                    meta["exit_code"] = _exec(
                        argv,
                        tree,
                        env,
                        raw,
                        run_dir / "stderr.log",
                        timeout,
                        watch=lambda: _enforce_cap(adapter, raw, token_cap),
                    )
                    if meta["exit_code"] != 0:
                        meta["failure"] = f"agent exited {meta['exit_code']}"
                except subprocess.TimeoutExpired:
                    meta["failure"] = f"timeout after {timeout}s"
                except TokenCapError as e:
                    meta["failure"] = str(e)
                _record_trace(adapter, run_dir, meta)
                if check is not None and meta["failure"] is None:
                    if condition == "skill":
                        # The check must see the agent's work, not the harness's files.
                        shutil.rmtree(installed, ignore_errors=True)
                    try:
                        meta["check_exit"] = _exec(
                            ["bash", "-c", check],
                            tree,
                            base_env,  # same for every agent
                            run_dir / "check.log",
                            None,
                            check_timeout,
                        )
                    except subprocess.TimeoutExpired:
                        meta["failure"] = f"check timeout after {check_timeout}s"
            finally:
                _git(repo, "worktree", "remove", "--force", str(tree))
    except BaseException as e:
        meta["failure"] = f"{type(e).__name__}: {e}"
        raise
    finally:
        meta["end"] = _now()
        if meta["usage"] is None:
            _record_trace(adapter, run_dir, meta)
        if meta["failure"]:
            meta["passed"] = False
        elif check is not None:
            meta["passed"] = meta["check_exit"] == 0
        (run_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta
