"""In-memory BM25 baseline for passage retrieval."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Mapping


def _terms(text: str) -> list[str]:
    return re.findall(r"\w+", text.casefold())


class BM25:
    """Rank passages by title and text, breaking ties in insertion order."""

    def __init__(self, documents: Mapping[str, str]):
        self.counts = {name: Counter(_terms(text)) for name, text in documents.items()}
        self.lengths = {
            name: sum(counts.values()) for name, counts in self.counts.items()
        }
        size = len(documents)
        mean = sum(self.lengths.values()) / size or 1
        self.norms = {
            name: 1.5 * (0.25 + 0.75 * length / mean)
            for name, length in self.lengths.items()
        }
        frequency = Counter(term for counts in self.counts.values() for term in counts)
        self.idf = {
            term: math.log(1 + (size - n + 0.5) / (n + 0.5))
            for term, n in frequency.items()
        }

    def search(self, question: str, top_k: int) -> list[str]:
        if top_k < 1 or not question.strip():
            raise ValueError("Supply a question and a positive top_k")
        terms = dict.fromkeys(_terms(question))

        def score(name: str) -> float:
            counts = self.counts[name]
            return sum(
                self.idf[term] * counts[term] * 2.5 / (counts[term] + self.norms[name])
                for term in terms
                if term in counts
            )

        return sorted(self.counts, key=score, reverse=True)[:top_k]
