"""FlashMEM agent interfaces. Each store owns one independent history."""

from __future__ import annotations

from .construction import MemoryBuilder
from .retrieval import MemoryRetriever
from .types import Evidence, Excerpt, Memory, Source

__all__ = ["Evidence", "Excerpt", "Memory", "MemoryStore", "Source"]


class MemoryStore(MemoryBuilder, MemoryRetriever):
    """Interface shared by conversation and benchmark clients."""

    def answer(self, question: str, *, question_time: str | None = None) -> str:
        """Answer from the history currently visible to this store."""
        raise NotImplementedError("Implement MemoryStore.answer with a reader backend")
