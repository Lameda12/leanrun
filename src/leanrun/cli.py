import json
from pathlib import Path
from typing import Annotated

import typer

from leanrun.adapters.claude import ClaudeAdapter
from leanrun.runner import run_once

app = typer.Typer(no_args_is_help=True, add_completion=False)
ADAPTERS = {"claude": ClaudeAdapter}


@app.callback()
def main() -> None:
    """Measure tokens per solved task for coding agents."""


@app.command()
def run(
    agent: str,
    prompt: str,
    condition: Annotated[
        str, typer.Option(help="Only 'none' is implemented.")
    ] = "none",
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
    if condition != "none":
        raise typer.BadParameter(f"condition {condition!r} is not implemented yet")
    try:
        meta = run_once(
            ADAPTERS[agent](),
            prompt,
            repo=repo.resolve(),
            ref=ref,
            out_root=out,
            condition=condition,
            model=model,
            timeout=timeout,
        )
    except (OSError, RuntimeError) as e:
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(1) from e
    typer.echo(json.dumps({"run_dir": str(out / meta["run_id"]), **meta}, indent=2))
    if meta["failure"]:
        typer.echo(f"run failed: {meta['failure']}", err=True)
        raise typer.Exit(1)
