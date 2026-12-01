"""Everything platform-specific: finding binaries, environments, launch and tree kill."""

import os
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Iterable, Mapping
from contextlib import suppress
from pathlib import Path

WINDOWS = os.name == "nt"
_POLL_SECONDS = 1.0


def _fold(text: str) -> str:
    """Windows compares environment names and paths without regard to case."""
    return text.casefold() if WINDOWS else text


def env_get(env: Mapping[str, str], name: str) -> str | None:
    return next((v for k, v in env.items() if _fold(k) == _fold(name)), None)


def without(
    env: Mapping[str, str],
    names: Iterable[str] = (),
    prefixes: Iterable[str] = (),
    keep: Iterable[str] = (),
) -> dict[str, str]:
    """Copy env, dropping exact names and prefixes unless the name is in keep."""
    drop = {_fold(n) for n in names}
    starts = tuple(_fold(p) for p in prefixes)
    kept = {_fold(n) for n in keep}
    return {
        k: v
        for k, v in env.items()
        if _fold(k) in kept or not (_fold(k) in drop or _fold(k).startswith(starts))
    }


def clean_env(base: Mapping[str, str]) -> dict[str, str]:
    """Drop what `uv run` adds, so runs never see leanrun's own dependencies."""
    env = without(base, names=("VIRTUAL_ENV", "UV", "UV_RUN_RECURSION_DEPTH"))
    venvs = [env_get(base, "VIRTUAL_ENV")]
    if sys.prefix != sys.base_prefix:
        venvs.append(sys.prefix)
    bin_dir = "Scripts" if WINDOWS else "bin"

    def norm(path: str) -> str:
        return _fold(os.path.normpath(path))

    own = {norm(str(Path(v) / bin_dir)) for v in venvs if v}
    for key in [k for k in env if _fold(k) == _fold("PATH")]:
        paths = env[key].split(os.pathsep)
        env[key] = os.pathsep.join(p for p in paths if not p or norm(p) not in own)
    return env


def resolve(name: str, path: str | None = None) -> str:
    """Full path of a binary. Needed on Windows, where agents are often .cmd shims."""
    found = shutil.which(name, path=path)
    if found is None:
        raise RuntimeError(f"{name!r} not found on PATH")
    return found


def capture(argv: list[str], timeout: float = 120) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [resolve(argv[0]), *argv[1:]],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )


def version(name: str) -> str:
    proc = capture([name, "--version"], timeout=30)
    if proc.returncode != 0:
        raise RuntimeError(f"{name} --version failed: {proc.stderr.strip()}")
    return proc.stdout.strip()


def _kill_tree(proc: subprocess.Popen) -> None:
    if not WINDOWS:
        # The group outlives its leader, so this also reaps stragglers.
        with suppress(ProcessLookupError, PermissionError):
            os.killpg(proc.pid, signal.SIGKILL)
    elif proc.poll() is None:
        # shortcut: taskkill walks the tree from a live root only, so children of an
        # exited root survive. Use a Job Object if that starts to matter.
        with suppress(OSError, RuntimeError, subprocess.TimeoutExpired):
            capture(["taskkill", "/T", "/F", "/PID", str(proc.pid)], timeout=30)
        proc.kill()
    proc.wait()


def run(
    command: list[str] | str,
    *,
    cwd: Path,
    env: Mapping[str, str],
    out_path: Path,
    timeout: float,
    err_path: Path | None = None,
    stdin_path: Path | None = None,
    watch: Callable[[], None] = lambda: None,
) -> int:
    """Run to completion with output going straight to disk; return the exit code.

    A list is an argv. A string is a line for the platform shell (sh or cmd.exe).
    err_path None merges stderr into out_path. watch may raise to stop the run.
    """
    shell = isinstance(command, str)
    if not shell:
        command = [resolve(command[0], env_get(env, "PATH")), *command[1:]]
    with (
        open(stdin_path or os.devnull, "rb") as stdin,
        out_path.open("wb") as out,
        open(err_path or os.devnull, "wb") as err,
    ):
        proc = subprocess.Popen(
            command,
            shell=shell,
            cwd=cwd,
            env=dict(env),
            stdin=stdin,
            stdout=out,
            stderr=err if err_path else subprocess.STDOUT,
            start_new_session=True,  # ignored on Windows
        )
        deadline = time.monotonic() + timeout
        try:
            while True:
                left = max(0.0, deadline - time.monotonic())
                try:
                    return proc.wait(timeout=min(left, _POLL_SECONDS))
                except subprocess.TimeoutExpired:
                    if time.monotonic() >= deadline:
                        raise subprocess.TimeoutExpired(command, timeout) from None
                    watch()
        finally:
            _kill_tree(proc)
