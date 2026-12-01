import os
import sys

import pytest

from leanrun import procs


def test_missing_binary_has_a_clear_error():
    with pytest.raises(RuntimeError, match="'no-such-binary-xyz' not found on PATH"):
        procs.resolve("no-such-binary-xyz")


@pytest.mark.parametrize(("windows", "left"), [(True, []), (False, ["Claude_Code"])])
def test_env_names_ignore_case_only_on_windows(monkeypatch, windows, left):
    monkeypatch.setattr(procs, "WINDOWS", windows)
    env = procs.without({"Claude_Code": "1"}, prefixes=["CLAUDE"])
    assert list(env) == left
    assert (procs.env_get({"Path": "x"}, "PATH") == "x") is windows


def test_windows_venv_uses_scripts_and_any_path_spelling(monkeypatch, tmp_path):
    monkeypatch.setattr(procs, "WINDOWS", True)
    monkeypatch.setattr(procs.sys, "prefix", procs.sys.base_prefix)
    own = str(tmp_path / "Venv" / "Scripts")
    env = procs.clean_env(
        {"Virtual_Env": str(tmp_path / "venv"), "Path": os.pathsep.join([own, "keep"])}
    )
    assert env == {"Path": "keep"}


@pytest.mark.parametrize("code", [0, 7])
def test_run_returns_the_exit_code_through_the_platform_shell(tmp_path, code):
    line = f'"{sys.executable}" -c "raise SystemExit({code})"'
    got = procs.run(
        line, cwd=tmp_path, env=os.environ, out_path=tmp_path / "log", timeout=60
    )
    assert got == code
