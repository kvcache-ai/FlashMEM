"""Retrieve documents, save independent KV states, and answer new questions."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from .client import Client
from .retrieval import BM25


@dataclass(frozen=True)
class FlashMEMConfig:
    server_url: str = "http://127.0.0.1:30014"
    model: str = "flashmem"
    recompute_rate: float = 0.3
    backend: str = "triton"
    max_tokens: int = 96
    draft_device: str = "server"
    draft_model: str = "Qwen/Qwen2.5-0.5B-Instruct"

    def __post_init__(self):
        if not 0 <= self.recompute_rate <= 1 or self.max_tokens < 1:
            raise ValueError("Use a recompute_rate in [0, 1] and positive max_tokens")
        if self.backend not in ("torch", "triton"):
            raise ValueError("Choose the torch or triton scoring backend")
        if self.draft_device not in ("server", "cpu", "cuda"):
            raise ValueError("Choose draft_device='server', 'cpu' or 'cuda'")
        if self.draft_device == "cuda" and self.backend != "triton":
            raise ValueError("The CUDA draft uses the Triton backend")
        if self.draft_device != "server" and not self.draft_model:
            raise ValueError("Provide a model ID or local path for the local draft")


@dataclass(frozen=True)
class Answer:
    text: str
    sources: tuple[str, ...]
    matched_tokens: int
    recomputed_tokens: int

    @property
    def reused_tokens(self) -> int:
        return self.matched_tokens - self.recomputed_tokens


class FlashMEM:
    """One corpus, an optional local draft and a single SGLang reader."""

    def __init__(
        self,
        documents: Mapping[str, str],
        *,
        config: FlashMEMConfig | None = None,
        openai_client=None,
    ):
        self.config = config or FlashMEMConfig()
        self.client = Client(
            self.config.server_url,
            openai_client=openai_client,
            model=self.config.model,
            cpu_draft_model=self.config.draft_model
            if self.config.draft_device == "cpu"
            else None,
            cuda_draft_model=self.config.draft_model
            if self.config.draft_device == "cuda"
            else None,
        )
        if (
            not isinstance(documents, Mapping)
            or not documents
            or any(
                not isinstance(value, str) or not value.strip()
                for item in documents.items()
                for value in item
            )
        ):
            raise ValueError("Provide a mapping of nonempty document names to text")
        # Stable boundaries keep token positions identical across retrieval orders.
        self._chunks = {name: f"{name}\n{text}\n\n" for name, text in documents.items()}
        self._index = BM25(self._chunks)
        self._ids: dict[str, str] = {}

    def retrieve(self, question: str, top_k: int = 2) -> dict[str, str]:
        """Return the exact reader chunks in local BM25 order. No server is needed."""
        return {
            name: self._chunks[name] for name in self._index.search(question, top_k)
        }

    def select(self, question: str, top_k: int = 2) -> dict:
        """Rank tokens without saving reader KV. A CPU draft runs locally."""
        passages = self.retrieve(question, top_k)
        return self.client.select(
            list(passages.values()),
            question,
            self.config.recompute_rate,
            self.config.backend,
        )

    def save_kv(
        self, doc_ids: Sequence[str] | None = None, *, refresh: bool = False
    ) -> None:
        """Prepare both caches once per document. Refresh after eviction or restart."""
        for name in self._chunks if doc_ids is None else doc_ids:
            if name in self._ids and not refresh:
                continue
            chunk = self._chunks[name]
            self._ids.pop(name, None)
            chunk_id = self.client.prepare(chunk)
            self.client.save_kv(chunk)
            self._ids[name] = chunk_id

    def query(
        self,
        question: str,
        *,
        top_k: int = 2,
        doc_ids: Sequence[str] | None = None,
    ) -> Answer:
        """Use BM25 or pass document names in the order returned by another retriever."""
        names = tuple(
            self._index.search(question, top_k) if doc_ids is None else doc_ids
        )
        if not question.strip() or not names or len(set(names)) != len(names):
            raise ValueError("Provide a question and distinct document names")
        missing = [name for name in names if name not in self._ids]
        if missing:
            raise ValueError(
                f"Call save_kv() before querying these documents: {missing}"
            )
        selected = self.client.score(
            [self._ids[name] for name in names],
            question,
            self.config.recompute_rate,
            self.config.backend,
        )
        lengths = selected["chunk_lengths"]
        positions = selected["positions"]
        total = sum(lengths)
        if (
            len(lengths) != len(names)
            or min(lengths) <= 0
            or positions != sorted(set(positions))
            or any(not 0 <= pos < total for pos in positions)
        ):
            raise ValueError("Invalid document lengths or recomputation positions")

        result = self.client.read(
            [self._chunks[name] for name in names],
            f"Question: {question}\nAnswer:",
            positions,
            self.config.max_tokens,
        )
        # This prompt starts with the documents, with no other cached prefix.
        meta = result["meta_info"]
        matched = meta.get("cached_tokens")
        if matched != total:
            raise ValueError(
                f"Reader matched {matched} of {total} document tokens. "
                "Check the worker and call save_kv(refresh=True)."
            )
        if not math.isclose(meta.get("recomputation_rate", -1), len(positions) / total):
            raise ValueError("Reader and selector disagree on the recomputation rate")
        return Answer(result["text"], names, matched, len(positions))
