import json
import subprocess
from collections.abc import Iterable, Mapping

from leanrun.trace import Event, Trace, Usage

# Variables a parent Claude Code session leaks into children; they change what the child loads.
_LEAKED_PREFIXES = ("CLAUDE", "ANTHROPIC_BASE_URL", "AI_AGENT")
_IGNORED_TYPES = {"rate_limit_event"}


def _message_usage(u: dict) -> Usage:
    return Usage(
        u["input_tokens"],
        u["output_tokens"],
        u["cache_read_input_tokens"],
        u["cache_creation_input_tokens"],
    )


def _sum(usages: Iterable[Usage]) -> Usage:
    items = list(usages)
    return Usage(
        sum(u.input for u in items),
        sum(u.output for u in items),
        sum(u.cache_read for u in items),
        sum(u.cache_write for u in items),
    )


class ClaudeAdapter:
    name = "claude"
    skills_dir = ".claude/skills"

    def build_cmd(self, prompt: str, model: str | None = None) -> list[str]:
        cmd = [
            "claude",
            "-p",
            "--output-format=stream-json",
            "--verbose",
            # Keeps the user's global plugins, hooks, skills and MCP servers out of the run.
            "--setting-sources=project,local",
            "--strict-mcp-config",
            "--settings",
            '{"autoMemoryEnabled": false}',
            "--permission-mode=acceptEdits",
            "--no-session-persistence",
        ]
        if model:
            cmd.append(f"--model={model}")
        return [*cmd, "--", prompt]

    def build_env(self, base: Mapping[str, str]) -> dict[str, str]:
        return {k: v for k, v in base.items() if not k.startswith(_LEAKED_PREFIXES)}

    def parse_events(self, lines: Iterable[str]) -> Trace:
        """Parse stream-json lines. Raises ValueError on anything unrecognised."""
        model = None
        available: list[str] = []
        loaded: list[str] = []
        events: list[Event] = []
        tool_names: dict[str, str] = {}
        per_message: dict[str, Usage] = {}
        result = None
        for number, line in enumerate(lines, 1):
            try:
                event = json.loads(line)
                kind = event["type"]
                if kind == "system":
                    if event["subtype"] == "init":
                        model = event["model"]
                        available = event["skills"]
                elif kind in ("assistant", "user"):
                    message = event["message"]
                    if kind == "assistant":
                        # One message can span several events that repeat its usage.
                        per_message[message["id"]] = _message_usage(message["usage"])
                    content = message["content"]
                    for block in content if isinstance(content, list) else []:
                        if block["type"] == "tool_use":
                            tool_names[block["id"]] = block["name"]
                            events.append(
                                Event(
                                    "tool_call",
                                    block["name"],
                                    block["id"],
                                    block["input"],
                                )
                            )
                        elif block["type"] == "tool_result":
                            call_id = block["tool_use_id"]
                            name = tool_names.get(call_id)
                            outcome = event.get("tool_use_result")
                            if (
                                name == "Skill"
                                and isinstance(outcome, dict)
                                and outcome.get("success")
                            ):
                                loaded.append(outcome["commandName"])
                            events.append(
                                Event(
                                    "tool_result", name, call_id, block.get("content")
                                )
                            )
                        elif block["type"] == "text" and kind == "assistant":
                            events.append(Event("text", data=block["text"]))
                elif kind == "result":
                    result = event
                elif kind not in _IGNORED_TYPES:
                    raise ValueError(f"unknown event type {kind!r}")
            except json.JSONDecodeError as e:
                if not line.endswith("\n"):  # killed mid-write
                    break
                raise ValueError(f"line {number}: invalid JSON: {e}") from e
            except (KeyError, TypeError, ValueError) as e:
                raise ValueError(f"line {number}: {type(e).__name__}: {e}") from e

        if result is None:
            return Trace(
                model,
                events,
                _sum(per_message.values()),
                complete=False,
                skills_available=available,
                skills_loaded=loaded,
            )
        # modelUsage covers every model the run billed, including side calls.
        try:
            usage = _sum(
                Usage(
                    m["inputTokens"],
                    m["outputTokens"],
                    m["cacheReadInputTokens"],
                    m["cacheCreationInputTokens"],
                )
                for m in result["modelUsage"].values()
            )
            error = result["subtype"] if result["is_error"] else None
        except (KeyError, TypeError, AttributeError) as e:
            raise ValueError(f"result event: {type(e).__name__}: {e}") from e
        return Trace(model, events, usage, True, error, available, loaded)

    def version(self) -> str:
        proc = subprocess.run(
            ["claude", "--version"],
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
        return proc.stdout.strip()
