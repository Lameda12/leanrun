from dataclasses import dataclass, field
from typing import Any, Literal, Self


@dataclass(frozen=True)
class Usage:
    input: int = 0
    output: int = 0
    cache_read: int = 0
    cache_write: int = 0

    def __add__(self, other: Self) -> Self:
        return Usage(
            self.input + other.input,
            self.output + other.output,
            self.cache_read + other.cache_read,
            self.cache_write + other.cache_write,
        )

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
    usage: Usage | None  # None: the transcript reports no usage at all
    complete: bool  # False: no final usage event, so usage is missing or undercounted
    error: str | None = None
    # None: the transcript does not list skills
    skills_available: list[str] | None = field(default_factory=list)
    skills_loaded: list[str] = field(default_factory=list)  # successful loads only
