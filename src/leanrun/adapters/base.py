from collections.abc import Iterable, Mapping
from typing import Protocol

from leanrun.trace import Trace


class Adapter(Protocol):
    name: str
    skills_dir: str  # project-level skills folder, relative to the worktree

    def build_cmd(self, prompt: str, model: str | None = None) -> list[str]: ...

    def build_env(self, base: Mapping[str, str]) -> dict[str, str]: ...

    def parse_events(self, lines: Iterable[str]) -> Trace: ...

    def version(self) -> str: ...
