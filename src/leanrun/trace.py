from dataclasses import dataclass, field
from typing import Any, Literal


@dataclass(frozen=True)
class Usage:
    input: int = 0
    output: int = 0
    cache_read: int = 0
    cache_write: int = 0

    @property
    def total(self) -> int:
        return self.input + self.output + self.cache_read + self.cache_write


@dataclass(frozen=True)
class Event:
    kind: Literal["text", "tool_call", "tool_result"]
    name: str | None = None  # tool name
    call_id: str | None = None
    data: Any = None  # text, tool input, or tool output


@dataclass(frozen=True)
class Trace:
    model: str | None
    events: list[Event]
    usage: Usage
    complete: bool  # False: no final result event, so output tokens are undercounted
    error: str | None = None
    skills_available: list[str] = field(default_factory=list)
    skills_loaded: list[str] = field(default_factory=list)  # successful loads only
