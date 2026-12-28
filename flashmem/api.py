"""Passage retrieval and question answering over a fixed corpus."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from serving.reader import Answer, FlashMEMConfig, Reader

from .retrieval.bm25 import BM25


class FlashMEM(Reader):
    """Add local BM25 retrieval to a reader that also accepts external rankings."""

    def __init__(
        self,
        documents: Mapping[str, str],
        *,
        config: FlashMEMConfig | None = None,
        openai_client=None,
    ):
        super().__init__(documents, config=config, openai_client=openai_client)
        self._index = BM25(self.chunks)

    def retrieve(self, question: str, top_k: int = 2) -> dict[str, str]:
        """Return the exact reader chunks in local BM25 order. No server is needed."""
        return {name: self.chunks[name] for name in self._index.search(question, top_k)}

    def select(self, question: str, top_k: int = 2) -> dict:
        """Rank tokens without saving reader KV. Use the configured selector."""
        passages = self.retrieve(question, top_k)
        return self.client.select(
            list(passages.values()),
            question,
            self.config.recompute_rate,
            self.config.backend,
        )

    def query(
        self,
        question: str,
        *,
        top_k: int = 2,
        doc_ids: Sequence[str] | None = None,
    ) -> Answer:
        """Use BM25 or pass document names in the order returned by another retriever."""
        if doc_ids is None:
            doc_ids = self._index.search(question, top_k)
        return self.read(question, doc_ids)
