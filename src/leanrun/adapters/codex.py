import json
import re
import subprocess
from collections.abc import Iterable, Mapping
from pathlib import Path

from leanrun.trace import Event, Trace, Usage

# Variables a parent agent session leaks into children.
_LEAKED_PREFIXES = ("CODEX_", "CLAUDE", "ANTHROPIC_BASE_URL", "AI_AGENT")
_KEPT = ("CODEX_HOME", "CODEX_API_KEY")
# Features that load the user's own plugins, connectors, memories and hooks.
_DISABLED = ("plugins", "apps", "memories", "hooks")
_NAME_LINE = re.compile(r"^name:[ \t]*[\"']?([\w.:-]+)[\"']?[ \t]*$", re.MULTILINE)


class CodexAdapter:
    name = "codex"
    skills_dir = ".agents/skills"

    def build_cmd(self, prompt: str, model: str | None, repo: Path) -> list[str]:
        if not model:
            # The JSON stream never names the model, so an unpinned run is unrecordable.
            raise RuntimeError("codex runs need an explicit --model")
        cmd = [
            "codex",
            "exec",
            "--json",
            "--ephemeral",
            "--ignore-user-config",
            "--ignore-rules",
            *(f"--disable={feature}" for feature in _DISABLED),
            "--sandbox=workspace-write",
            # The process gets an empty HOME (see build_env); its shell commands don't.
            "-c",
            f"shell_environment_policy.set.HOME={json.dumps(str(Path.home()))}",
            # Without a trust level, exec saves one to the user's config.toml.
            "-c",
            f'projects={{{json.dumps(str(repo))}={{trust_level="untrusted"}}}}',
            f"--model={model}",
        ]
        return [*cmd, "--", prompt]

    def build_env(self, base: Mapping[str, str], home: Path) -> dict[str, str]:
        env = {
            k: v
            for k, v in base.items()
            if k in _KEPT or not k.startswith(_LEAKED_PREFIXES)
        }
        # Keep auth where it is; hide the user's ~/.agents/skills behind an empty HOME.
        env.setdefault("CODEX_HOME", str(Path(base["HOME"]) / ".codex"))
        env["HOME"] = str(home)
        return env

    def parse_events(self, lines: Iterable[str]) -> Trace:
        """Parse `codex exec --json` lines. Raises ValueError on anything unrecognised.

        shortcut: usage arrives only in turn.completed, so the token cap cannot stop a
        run midway. Live usage needs the app-server protocol or session rollout files.
        """
        events: list[Event] = []
        loaded: list[str] = []
        usage = None
        failed = last_error = None
        for number, line in enumerate(lines, 1):
            try:
                event = json.loads(line)
                kind = event["type"]
                if kind in ("item.started", "item.updated", "item.completed"):
                    item = event["item"]
                    done = kind == "item.completed"
                    match item["type"]:
                        case "agent_message":
                            if done:
                                events.append(Event("text", data=item["text"]))
                        case "command_execution":
                            if done:
                                command = item["command"]
                                output = item["aggregated_output"]
                                events += [
                                    Event(
                                        "tool_call", item["type"], item["id"], command
                                    ),
                                    Event(
                                        "tool_result", item["type"], item["id"], output
                                    ),
                                ]
                                # A load is the skill file's contents reaching the agent.
                                if (
                                    ".agents/skills" in command
                                    and "SKILL.md" in command
                                ):
                                    loaded += _NAME_LINE.findall(output)
                        case "file_change":
                            if done:
                                events.append(
                                    Event(
                                        "tool_call",
                                        item["type"],
                                        item["id"],
                                        item["changes"],
                                    )
                                )
                        case "error":
                            if done:
                                last_error = item["message"]
                        case other:
                            raise ValueError(f"unknown item type {other!r}")
                elif kind == "turn.completed":
                    u = event["usage"]
                    cached = u["cached_input_tokens"]
                    written = u["cache_write_input_tokens"]
                    # input_tokens includes cached and written; reasoning is in output.
                    turn = Usage(
                        u["input_tokens"] - cached - written,
                        u["output_tokens"],
                        cached,
                        written,
                    )
                    usage = turn if usage is None else usage + turn
                elif kind == "turn.failed":
                    failed = event["error"]["message"]
                elif kind == "error":
                    last_error = event["message"]
                elif kind not in ("thread.started", "turn.started"):
                    raise ValueError(f"unknown event type {kind!r}")
            except json.JSONDecodeError as e:
                if not line.endswith("\n"):  # killed mid-write
                    break
                raise ValueError(f"line {number}: invalid JSON: {e}") from e
            except (KeyError, TypeError, ValueError) as e:
                raise ValueError(f"line {number}: {type(e).__name__}: {e}") from e
        complete = usage is not None and failed is None
        return Trace(
            model=None,
            events=events,
            usage=usage,
            complete=complete,
            error=failed or (None if complete else last_error),
            skills_available=None,
            skills_loaded=loaded,
        )

    def version(self) -> str:
        proc = subprocess.run(
            ["codex", "--version"],
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
        return proc.stdout.strip()
