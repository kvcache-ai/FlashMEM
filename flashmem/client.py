"""Non-streaming SGLang requests over /generate or OpenAI Completions."""

from __future__ import annotations

import json
from functools import cached_property
from urllib.error import HTTPError
from urllib.request import Request, urlopen


class Client:
    """Select locally or on the SGLang worker that serves the reader."""

    def __init__(
        self,
        url: str,
        *,
        openai_client=None,
        model: str = "flashmem",
        cpu_draft_model: str | None = None,
    ):
        self.endpoint = url.rstrip("/") + "/generate"
        self.tokenize_endpoint = url.rstrip("/") + "/v1/tokenize"
        self.openai = openai_client
        self.model = model
        self.cpu_draft_model = cpu_draft_model

    @cached_property
    def _draft(self):
        if self.cpu_draft_model is None:
            return None
        try:
            from .cpu_draft import CPUDraft
        except ImportError as error:
            raise ValueError(
                "Install CPU draft support with python -m pip install -e '.[cpu]'"
            ) from error
        return CPUDraft(self.cpu_draft_model)

    def generate(self, text: str, max_new_tokens: int = 32, **params) -> dict:
        if self.openai is not None:
            completion = self.openai.completions.create(
                model=self.model,
                prompt=text,
                stream=False,
                temperature=0,
                max_tokens=max_new_tokens,
                extra_body={"fusionrag_params": params} if params else None,
            )
            choice = completion.choices[0]
            if choice.finish_reason == "abort":
                raise ValueError("SGLang aborted the completion")
            return {
                "text": choice.text,
                "meta_info": getattr(choice, "metadata", None) or {},
            }

        payload = {
            "text": text,
            "stream": False,
            "sampling_params": {"temperature": 0, "max_new_tokens": max_new_tokens},
        }
        if params:
            payload["fusionrag_params"] = params
        return self._post(self.endpoint, payload)

    def _post(self, endpoint: str, payload: dict) -> dict:
        request = Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urlopen(request, timeout=180) as response:
                result = json.load(response)
        except HTTPError as error:
            detail = error.read(1024).decode(errors="replace")
            raise ValueError(f"SGLang returned HTTP {error.code}: {detail}") from error
        if not isinstance(result, dict) or result.get("error"):
            raise ValueError(f"SGLang request failed: {result}")
        reason = result.get("meta_info", {}).get("finish_reason") or {}
        if reason.get("type") == "abort":
            raise ValueError(reason.get("message", "SGLang aborted the request"))
        return result

    def _selector(self, text: str, **params) -> dict:
        response = self.generate(text, 1, flashmem_selection=params)
        try:
            result = response["meta_info"]["flashmem_selection"][0]
        except (KeyError, TypeError, IndexError) as error:
            raise ValueError(
                "Expected FlashMEM selector metadata. Check the patched SGLang server."
            ) from error
        if not isinstance(result, dict):
            raise TypeError("Malformed FlashMEM selector metadata")
        if result.get("error"):
            raise ValueError(result["error"])
        return result

    def prepare(self, chunk: str) -> str:
        """Store selector keys and return their draft-local ID."""
        if self._draft is not None:
            return self._draft.prepare(chunk)
        return self._selector(chunk, op="prepare", layers="last_half")["chunk_id"]

    def score(
        self,
        chunk_ids: list[str],
        query: str,
        rate: float = 0.3,
        backend: str = "triton",
    ) -> dict:
        """Rank the concatenated document tokens in the caller's order."""
        if self._draft is not None:
            return self._draft.score(chunk_ids, query, rate)
        return self._selector(
            query,
            op="score",
            chunks=chunk_ids,
            layers="last_half",
            backend=backend,
            rate=rate,
            return_token_ids=False,
        )

    def save_kv(self, chunk: str) -> None:
        """Prefill one independent reader chunk without decoding an answer."""
        if self._draft is not None:
            payload = {"model": self.model, "prompt": chunk, "add_special_tokens": True}
            if self.openai is None:
                result = self._post(self.tokenize_endpoint, payload)
            else:
                result = self.openai.post(
                    "/tokenize", cast_to=dict[str, object], body=payload
                )
            if result.get("tokens") != self._draft.encode(chunk):
                raise ValueError(
                    "CPU draft and reader token IDs differ. Use a draft with the "
                    "reader's tokenizer or choose draft_device='server'."
                )
        self.generate(
            chunk,
            0,
            save_cache=True,
            prefix_prompt="",
            prompt_list=[chunk],
            prefix_prompt_list=[],
        )

    def read(
        self, chunks: list[str], query: str, positions: list[int], max_tokens: int = 32
    ) -> dict:
        """Read already saved chunks. Tokenize each as it was prepared."""
        prefix = "".join(chunks)
        return self.generate(
            prefix + query,
            max_tokens,
            save_cache=False,
            rope=True,
            load_preprocess_cache=False,
            prefix_prompt=prefix,
            prefix_prompt_list=chunks,
            prompt_list=[*chunks, query],
            recompute_idx=positions,
        )

    def select(
        self, chunks: list[str], query: str, rate: float = 0.3, backend: str = "triton"
    ) -> dict:
        """One-shot selection for clients without a persistent index."""
        if not chunks or not all(chunks) or not query or not 0 <= rate <= 1:
            raise ValueError("Provide nonempty chunks, a query and a rate in [0, 1]")
        return self.score([self.prepare(text) for text in chunks], query, rate, backend)

    def reuse(self, chunks: list[str], query: str, positions: list[int]) -> dict:
        """One-shot reader prefill and generation."""
        for chunk in chunks:
            self.save_kv(chunk)
        return self.read(chunks, query, positions)
