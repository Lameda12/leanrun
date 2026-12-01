import json
from pathlib import Path
from typing import Annotated

import typer

from leanrun.adapters.claude import ClaudeAdapter
from leanrun.adapters.codex import CodexAdapter
from leanrun.runner import CONDITIONS, TOKEN_CAP, run_once

app = typer.Typer(no_args_is_help=True, add_completion=False)
ADAPTERS = {"claude": ClaudeAdapter, "codex": CodexAdapter}


@app.callback()
def main() -> None:
    """Measure tokens per solved task for coding agents."""


@app.command()
def run(
    agent: str,
    prompt: str,
    condition: Annotated[str, typer.Option(help=" | ".join(CONDITIONS))] = "none",
    skill: Annotated[
        str | None, typer.Option(help="Skill name; required for skill and inline.")
    ] = None,
    skills_dir: Path = Path("skills"),
    check: Annotated[
        str | None,
        typer.Option(help="Shell command run in the worktree; exit 0 passes."),
    ] = None,
    token_cap: Annotated[int, typer.Option(min=1)] = TOKEN_CAP,
    repo: Annotated[
        Path, typer.Option(help="Git repo to branch the worktree from.")
    ] = Path(),
    ref: str = "HEAD",
    model: str | None = None,
    out: Path = Path("runs/adhoc"),
    timeout: float = 600,
) -> None:
    """Run one prompt in a fresh worktree and save raw.jsonl + meta.json."""
    if agent not in ADAPTERS:
        raise typer.BadParameter(f"unknown agent {agent!r}; have {', '.join(ADAPTERS)}")
    if condition not in CONDITIONS:
        raise typer.BadParameter(f"condition must be one of {', '.join(CONDITIONS)}")
    if condition != "none" and skill is None:
        raise typer.BadParameter(f"--condition {condition} needs --skill")
    try:
        meta = run_once(
            ADAPTERS[agent](),
            prompt,
            repo=repo.resolve(),
            ref=ref,
            out_root=out,
            condition=condition,
            skill_id=skill,
            skills_root=skills_dir.resolve(),
            check=check,
            token_cap=token_cap,
            model=model,
            timeout=timeout,
        )
    except (OSError, RuntimeError) as e:
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(1) from e
    typer.echo(json.dumps({"run_dir": str(out / meta["run_id"]), **meta}, indent=2))
    if meta["failure"] or meta["passed"] is False:
        reason = meta["failure"] or f"check exited {meta['check_exit']}"
        typer.echo(f"run failed: {reason}", err=True)
        raise typer.Exit(1)
