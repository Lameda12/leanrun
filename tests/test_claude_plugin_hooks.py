"""Recorded answer: do a plugin's hooks run in `claude -p`? Claude Code 2.1.332.

Both runs used the adapter's flags plus --include-hook-events, on Ponytail from
packs/ponytail/. Loaded with --plugin-dir: yes. Copied to the worktree's
.claude/skills/ponytail: the plugin does not load at all.
"""

import json
from pathlib import Path

from leanrun.adapters.claude import ClaudeAdapter

FIXTURES = Path(__file__).parent / "fixtures"


def load(name: str) -> tuple[list[str], list[dict]]:
    path = FIXTURES / f"claude-2.1.332-{name}.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    return lines, [json.loads(line) for line in lines]


def third_party_plugins(events: list[dict]) -> list[str]:
    init = next(e for e in events if e.get("subtype") == "init")
    return [p["name"] for p in init["plugins"] if p["path"] != "builtin"]


def test_plugin_dir_runs_activation_hooks_headless():
    lines, events = load("plugin-dir-hooks")
    assert third_party_plugins(events) == ["ponytail"]
    responses = {
        e["hook_event"]: e for e in events if e.get("subtype") == "hook_response"
    }
    assert set(responses) == {"SessionStart", "UserPromptSubmit"}
    assert all(r["exit_code"] == 0 for r in responses.values())
    assert responses["SessionStart"]["output"].startswith("PONYTAIL MODE ACTIVE")
    # Hook events must not trip the fail-loud parser.
    assert ClaudeAdapter().parse_events(lines).complete


def test_plugin_copied_into_project_skills_dir_is_not_loaded():
    lines, events = load("project-skills-dir-plugin")
    assert third_party_plugins(events) == []
    assert not [e for e in events if e.get("subtype", "").startswith("hook_")]
    assert ClaudeAdapter().parse_events(lines).complete
