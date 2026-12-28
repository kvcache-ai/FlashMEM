"""Query API for one conversation history."""

from ..types import Evidence


class MemoryRetriever:
    def retrieve(self, question: str) -> Evidence:
        """Return selected memories and excerpts from their linked sources."""
        raise NotImplementedError(
            "Implement MemoryRetriever.retrieve for your memory store"
        )
