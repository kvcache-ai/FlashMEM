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
        selector_device: str = "server",
        selector_model: str | None = None,
    ):
        self.endpoint = url.rstrip("/") + "/generate"
        self.tokenize_endpoint = url.rstrip("/") + "/v1/tokenize"
        self.openai = openai_client
        self.model = model
        self.selector_device = selector_device
        self.selector_model = selector_model
        self._reader_ids: dict[str, list[int]] = {}

    @cached_property
    def _local_selector(self):
        if self.selector_device == "cuda":
            try:
                from .selector.cuda import CUDASelector

                return CUDASelector(self.selector_model)
            except ImportError as error:
                raise ValueError(
                    "Install the prepared SGLang runtime for the CUDA selector"
                ) from error
        if self.selector_device == "server":
            return None
        try:
            from .selector.cpu import CPUSelector
        except ImportError as error:
            raise ValueError(
                "Install CPU selector support with python -m pip install -e '.[cpu]'"
            ) from error
        return CPUSelector(self.selector_model)

    def generate(
        self, text: str | list[int], max_new_tokens: int = 32, **params
    ) -> dict:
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
            "text" if isinstance(text, str) else "input_ids": text,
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

    def _server_selector(self, text: str, **params) -> dict:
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
        """Cache the passage keys and return the ID assigned by the selector."""
        if self._local_selector is not None:
            return self._local_selector.prepare(chunk)
        result = self._server_selector(chunk, op="prepare", layers="last_half")
        return result["chunk_id"]

    def score(
        self,
        chunk_ids: list[str],
        query: str,
        rate: float = 0.3,
        backend: str = "triton",
    ) -> dict:
        """Rank the concatenated document tokens in the caller's order."""
        if self._local_selector is not None:
            return self._local_selector.score(chunk_ids, query, rate)
        return self._server_selector(
            query,
            op="score",
            chunks=chunk_ids,
            layers="last_half",
            backend=backend,
            rate=rate,
            return_token_ids=False,
        )

    def _tokenize(self, text: str) -> list[int]:
        payload = {"model": self.model, "prompt": text, "add_special_tokens": True}
        if self.openai is None:
            result = self._post(self.tokenize_endpoint, payload)
        else:
            result = self.openai.post(
                "/tokenize", cast_to=dict[str, object], body=payload
            )
        tokens = result.get("tokens")
        if not tokens:
            raise ValueError("Reader returned no token IDs")
        return tokens

    def save_kv(self, chunk: str) -> None:
        """Prefill one independent reader chunk without decoding an answer."""
        if self._local_selector is not None:
            tokens = self._tokenize(chunk)
            if tokens != self._local_selector.encode(chunk):
                raise ValueError(
                    "Local selector and reader token IDs differ. Use a selector with the "
                    "reader's tokenizer or choose selector_device='server'."
                )
        self.generate(
            chunk,
            0,
            save_cache=True,
            prefix_prompt="",
            prompt_list=[chunk],
            prefix_prompt_list=[],
        )

        if self._local_selector is not None and self.openai is None:
            self._reader_ids[chunk] = tokens

    def read(
        self, chunks: list[str], query: str, positions: list[int], max_tokens: int = 32
    ) -> dict:
        """Read already saved chunks. Tokenize each as it was prepared."""
        prefix = "".join(chunks)
        if chunks and all(chunk in self._reader_ids for chunk in chunks):
            # Reuse the verified reader IDs, in retrieval order. Let the reader
            # tokenize the short suffix even when the selector vocabulary differs.
            prompt = [token for chunk in chunks for token in self._reader_ids[chunk]]
            prompt.extend(self._tokenize(query))
        else:
            prompt = prefix + query
        return self.generate(
            prompt,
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
