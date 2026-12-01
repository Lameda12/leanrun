from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Protocol

from leanrun.trace import Trace


class Adapter(Protocol):
    name: str
    skills_dir: str  # project-level skills folder, relative to the worktree

    def build_cmd(self, model: str | None, repo: Path) -> list[str]:
        """argv for a run that reads its prompt from stdin.

        repo is the main checkout the run's worktree belongs to.
        """
        ...

    def build_env(self, base: Mapping[str, str], home: Path) -> dict[str, str]:
        """Agent environment. home is an empty per-run folder, usable as HOME."""
        ...

    def parse_events(self, lines: Iterable[str]) -> Trace: ...

    def version(self) -> str: ...
