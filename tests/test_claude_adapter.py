import json
from pathlib import Path

import pytest

from leanrun.adapters.claude import ClaudeAdapter
from leanrun.trace import Usage

FIXTURE = Path(__file__).parent / "fixtures" / "claude-2.1.332-read-tool.jsonl"


def lines() -> list[str]:
    return FIXTURE.read_text(encoding="utf-8").splitlines(keepends=True)


def parse(raw: list[str]):
    return ClaudeAdapter().parse_events(raw)


def test_parses_recorded_transcript():
    trace = parse(lines())
    assert trace.model == "claude-opus-5-5"
    assert trace.usage == Usage(input=4, output=108, cache_read=25369, cache_write=6617)
    assert trace.usage.total == 32098
    assert trace.complete and trace.error is None
    assert [(e.kind, e.name) for e in trace.events] == [
        ("tool_call", "Read"),
        ("tool_result", "Read"),
        ("text", None),
    ]


def test_without_result_event_sums_messages_and_flags_incomplete():
    trace = parse(lines()[:-1])
    assert not trace.complete
    # Input and cache match the result event; per-message output_tokens undercounts (20 vs 108).
    assert trace.usage == Usage(input=4, output=20, cache_read=25369, cache_write=6617)


def test_repeated_message_id_is_counted_once():
    raw = lines()[:-1]
    assert parse([*raw, raw[1]]).usage == parse(raw).usage


def test_truncated_final_line_is_incomplete_not_fatal():
    raw = lines()
    trace = parse([*raw[:-1], raw[-1][:40]])
    assert not trace.complete


@pytest.mark.parametrize("bad", ['{"type":"mystery"}\n', "not json\n"])
def test_unknown_or_corrupt_lines_fail_loud(bad):
    with pytest.raises(ValueError):
        parse([bad, *lines()])


def test_error_result_is_reported():
    raw = lines()
    result = json.loads(raw[-1]) | {"is_error": True, "subtype": "error_max_turns"}
    assert parse([*raw[:-1], json.dumps(result)]).error == "error_max_turns"


def test_cmd_isolates_global_config_and_takes_no_prompt():
    cmd = ClaudeAdapter().build_cmd(None, Path("/repo"))
    assert "--setting-sources=project,local" in cmd
    assert "--strict-mcp-config" in cmd
    assert not any("skip-permissions" in a or "bypass" in a for a in cmd)
    assert not any('"' in a for a in cmd)  # Windows .cmd shims mangle quotes
    settings = Path(cmd[cmd.index("--settings") + 1])
    assert json.loads(settings.read_text(encoding="utf-8")) == {
        "autoMemoryEnabled": False
    }


def test_env_strips_parent_session_variables():
    env = ClaudeAdapter().build_env(
        {
            "CLAUDECODE": "1",
            "CLAUDE_CODE_SIMPLE": "1",
            "ANTHROPIC_BASE_URL": "x",
            "PATH": "/bin",
        },
        Path("/unused"),
    )
    assert env == {"PATH": "/bin"}


def test_parses_skill_load_from_recorded_transcript():
    path = FIXTURE.with_name("claude-2.1.332-skill-load.jsonl")
    trace = parse(path.read_text(encoding="utf-8").splitlines(keepends=True))
    assert trace.usage == Usage(
        input=10, output=283, cache_read=58356, cache_write=5509
    )
    assert "magic-number" in trace.skills_available
    assert trace.skills_loaded == ["magic-number"]


def test_failed_skill_call_is_not_a_load():
    path = FIXTURE.with_name("claude-2.1.332-skill-load.jsonl")
    raw = path.read_text(encoding="utf-8").replace('"success":true', '"success":false')
    assert parse(raw.splitlines(keepends=True)).skills_loaded == []
