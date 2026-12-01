from pathlib import Path

import pytest

from leanrun import procs
from leanrun.adapters.codex import CodexAdapter
from leanrun.trace import Usage

FIXTURES = Path(__file__).parent / "fixtures"


def lines(name: str) -> list[str]:
    path = FIXTURES / f"codex-0.167.0-{name}.jsonl"
    return path.read_text(encoding="utf-8").splitlines(keepends=True)


def parse(raw: list[str]):
    return CodexAdapter().parse_events(raw)


def test_parses_recorded_skill_run():
    trace = parse(lines("skill-load"))
    # input_tokens 52589 includes the 49408 cached ones.
    assert trace.usage == Usage(input=3181, output=325, cache_read=49408, cache_write=0)
    assert trace.usage.total == 52589 + 325
    assert trace.complete and trace.error is None
    assert trace.model is None and trace.skills_available is None
    assert trace.skills_loaded == ["magic-number"]
    assert [e.kind for e in trace.events].count("tool_call") == 3


def test_reading_other_files_is_not_a_skill_load():
    raw = [x.replace(".agents/skills", "docs") for x in lines("skill-load")]
    assert parse(raw).skills_loaded == []


def test_parses_recorded_file_edit():
    trace = parse(lines("file-edit"))
    changes = [e.data for e in trace.events if e.name == "file_change"]
    assert [c["kind"] for c in changes[0]] == ["add", "update"]
    assert trace.skills_loaded == []


def test_parses_recorded_failure():
    trace = parse(lines("bad-model"))
    assert trace.usage is None and not trace.complete
    assert "not supported" in trace.error


def test_run_without_turn_completed_has_no_usage():
    trace = parse(lines("skill-load")[:-1])
    assert trace.usage is None and not trace.complete


@pytest.mark.parametrize(
    "bad",
    [
        '{"type":"mystery"}\n',
        '{"type":"item.completed","item":{"type":"hologram","id":"x"}}\n',
        "not json\n",
    ],
)
def test_unknown_or_corrupt_lines_fail_loud(bad):
    with pytest.raises(ValueError):
        parse([bad, *lines("skill-load")])


def test_skill_load_survives_windows_paths_and_crlf():
    # Synthetic variant of the recording: no real Windows transcript exists yet.
    raw = [
        x.replace(".agents/skills", r".agents\\\\skills").replace(r"\n", r"\r\n")
        for x in lines("skill-load")
    ]
    assert parse(raw).skills_loaded == ["magic-number"]


def test_cmd_requires_a_model():
    with pytest.raises(RuntimeError, match="--model"):
        CodexAdapter().build_cmd(None, Path("/repo"))


def test_cmd_isolates_user_config_and_reads_stdin():
    repo = Path("/re.po")
    cmd = CodexAdapter().build_cmd("m", repo)
    assert cmd[-1] == "-"
    assert {"--ignore-user-config", "--ephemeral", "--disable=plugins"} <= set(cmd)
    assert f"projects={{'{repo}'={{trust_level='untrusted'}}}}" in cmd
    assert not any("bypass" in a or "danger" in a for a in cmd)


@pytest.mark.parametrize(
    ("windows", "home_names"), [(False, ["HOME"]), (True, ["HOME", "USERPROFILE"])]
)
def test_env_hides_home_but_keeps_auth(monkeypatch, windows, home_names):
    monkeypatch.setattr(procs, "WINDOWS", windows)
    user = Path("/u")
    base = {name: str(user) for name in home_names}
    base |= {"CODEX_SANDBOX": "x", "CLAUDECODE": "1", "PATH": "p"}
    env = CodexAdapter().build_env(base, Path("/empty"))
    assert env == {name: str(Path("/empty")) for name in home_names} | {
        "CODEX_HOME": str(user / ".codex"),
        "PATH": "p",
    }


def test_env_without_home_does_not_crash():
    env = CodexAdapter().build_env({}, Path("/empty"))
    assert env["CODEX_HOME"] == str(Path.home() / ".codex")
