from pathlib import Path

import pytest

from leanrun.adapters.codex import CodexAdapter
from leanrun.trace import Usage

FIXTURES = Path(__file__).parent / "fixtures"


def lines(name: str) -> list[str]:
    path = FIXTURES / f"codex-0.167.0-{name}.jsonl"
    return path.read_text().splitlines(keepends=True)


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


def test_cmd_requires_a_model():
    with pytest.raises(RuntimeError, match="--model"):
        CodexAdapter().build_cmd("p", None, Path("/repo"))


def test_cmd_isolates_user_config():
    cmd = CodexAdapter().build_cmd("-flag-like", "m", Path("/re.po"))
    assert cmd[-2:] == ["--", "-flag-like"]
    assert {"--ignore-user-config", "--ephemeral", "--disable=plugins"} <= set(cmd)
    assert 'projects={"/re.po"={trust_level="untrusted"}}' in cmd
    assert not any("bypass" in a or "danger" in a for a in cmd)


def test_env_hides_home_but_keeps_auth():
    env = CodexAdapter().build_env(
        {"HOME": "/u", "CODEX_SANDBOX": "x", "CLAUDECODE": "1", "PATH": "/bin"},
        Path("/empty"),
    )
    assert env == {"HOME": "/empty", "CODEX_HOME": "/u/.codex", "PATH": "/bin"}
