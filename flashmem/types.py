"""Data exchanged between memory construction, retrieval and reading."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Source:
    """One turn with a stable ID inside a single conversation history."""

    source_id: str
    text: str
    speaker: str = ""
    timestamp: str = ""


@dataclass(frozen=True)
class Memory:
    """A compact entry linked to one or more original turns."""

    text: str
    source_ids: tuple[str, ...]


@dataclass(frozen=True)
class Excerpt:
    """A verbatim slice of a source, with a half-open character range."""

    source_id: str
    start: int
    end: int
    text: str


@dataclass(frozen=True)
class Evidence:
    memories: tuple[Memory, ...]
    excerpts: tuple[Excerpt, ...]
