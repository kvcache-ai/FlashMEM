"""Incremental construction API."""

from collections.abc import Sequence

from ..types import Memory, Source


class MemoryBuilder:
    def build(self, new_sources: Sequence[Source]) -> Sequence[Memory]:
        """Append a chronological batch and return its new source-linked entries."""
        raise NotImplementedError("Implement MemoryBuilder.build for your memory store")
