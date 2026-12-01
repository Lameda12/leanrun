import io
import json
import os
import platform
import shutil
import subprocess
import tempfile
import uuid
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from leanrun import procs
from leanrun.adapters.base import Adapter

CONDITIONS = ("skill", "inline", "none")
TOKEN_CAP = 400_000


class TokenCapError(Exception):
    """The running agent has to be stopped: over the cap, or its usage is unreadable."""


def _git(repo: Path, *args: str) -> str:
    proc = procs.capture(["git", "-C", str(repo), *args])
    if proc.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {proc.stderr.strip()}")
    return proc.stdout.strip()


def _now() -> str:
    return datetime.now(UTC).isoformat()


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
    # utf-8-sig drops a Windows BOM; text mode already turns CRLF into LF.
    text = skill_md.read_text(encoding="utf-8-sig")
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
        "platform": platform.system(),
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
        meta["argv"] = argv = adapter.build_cmd(model, main_checkout)
        # Outside the repo, so no parent CLAUDE.md is picked up.
        with tempfile.TemporaryDirectory(
            prefix="leanrun-", ignore_cleanup_errors=True
        ) as tmp:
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
                base_env = procs.clean_env(os.environ)
                env = adapter.build_env(base_env, home)
                try:
                    # Exactly what the agent reads, bytes unchanged on every OS.
                    prompt_file = run_dir / "prompt.txt"
                    prompt_file.write_bytes(agent_prompt.encode("utf-8"))
                    meta["exit_code"] = procs.run(
                        argv,
                        cwd=tree,
                        env=env,
                        out_path=raw,
                        err_path=run_dir / "stderr.log",
                        stdin_path=prompt_file,
                        timeout=timeout,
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
                        meta["check_exit"] = procs.run(
                            check,
                            cwd=tree,
                            env=base_env,  # same for every agent
                            out_path=run_dir / "check.log",
                            timeout=check_timeout,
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
        (run_dir / "meta.json").write_text(
            json.dumps(meta, indent=2) + "\n", encoding="utf-8"
        )
    return meta
