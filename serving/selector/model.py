"""Shared document cache and query scoring for local Qwen selectors."""

from __future__ import annotations

import hashlib
from contextlib import ExitStack
from threading import Lock

import torch
from transformers import AutoModel, AutoTokenizer


def _rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply full-head NeoX RoPE at the new positions, leaving cached keys intact."""
    left, right = x.chunk(2, dim=-1)
    return x * cos + torch.cat((-right, left), dim=-1) * sin


class SelectorModel:
    """Cache pre-RoPE keys once per passage, then score in retrieval order."""

    def __init__(self, model, *, device, dtype):
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        self.model = (
            AutoModel.from_pretrained(model, dtype=dtype, attn_implementation="sdpa")
            .to(device)
            .eval()
        )
        # Unpadded single sequences can use SDPA's implicit causal mask.
        # Let Transformers build its own masks for sliding attention.
        self._mask = None if self.model.has_sliding_layers else {"full_attention": None}
        count = len(self.model.layers)
        self.layers = list(range(count // 2, count))
        self._keys: dict[str, torch.Tensor] = {}
        self._cache_bytes = 0
        self._lock = Lock()

    def encode(self, text: str) -> list[int]:
        ids = self.tokenizer.encode(text, add_special_tokens=True)
        if not ids or len(ids) > self.model.config.max_position_embeddings:
            raise ValueError(
                "Input must be nonempty and fit the selector context window"
            )
        return ids

    def _capture(self, ids, kind):
        """Hook Q or K after optional per-head normalization and before RoPE."""
        outputs = []
        with ExitStack() as hooks:
            for index in self.layers:
                attn = self.model.layers[index].self_attn
                module = getattr(attn, f"{kind}_norm", None)
                if module is None:
                    module = getattr(attn, f"{kind}_proj")

                def record(_module, _args, output, dim=attn.head_dim):
                    outputs.append(output.reshape(ids.size(1), -1, dim).clone())

                hooks.enter_context(module.register_forward_hook(record))
            self.model(input_ids=ids, attention_mask=self._mask, use_cache=False)
        return torch.stack(outputs)

    @torch.inference_mode()
    def prepare(self, chunk: str) -> str:
        key = hashlib.sha256(chunk.encode("utf-8")).hexdigest()
        with self._lock:
            if key not in self._keys:
                ids = torch.tensor([self.encode(chunk)], device=self.model.device)
                keys = self._capture(ids, "k")
                self._keys[key] = keys
                self._cache_bytes += keys.numel() * keys.element_size()
        return key

    def _query(self, ids):
        return self._capture(ids, "q")

    @torch.inference_mode()
    def score(self, chunk_ids: list[str], query: str, rate: float) -> dict:
        if not chunk_ids or not 0 <= rate <= 1:
            raise ValueError("Provide saved chunks and a rate in [0, 1]")
        with self._lock:
            docs = [self._keys[key] for key in chunk_ids]
            lengths = [doc.size(1) for doc in docs]
            total = sum(lengths)
            ids = self.encode(query)
            if total + len(ids) > self.model.config.max_position_embeddings:
                raise ValueError(
                    "Documents and query exceed the selector context window"
                )
            tokens = torch.tensor([ids], device=self.model.device)
            q = self._query(tokens).float()
            positions = torch.arange(total + len(ids), device=q.device)[None, :]
            cos, sin = self.model.rotary_emb(q, positions)
            cos, sin = cos[0, :, None, :], sin[0, :, None, :]
            q = _rotate(q, cos[total:], sin[total:])
            scores, entropies = [], []
            # Bound temporary FP32 storage by gathering a few layers at a time.
            for start in range(0, len(self.layers), self.layer_batch_size):
                block = slice(start, start + self.layer_batch_size)
                keys = torch.cat([doc[block] for doc in docs], dim=1).float()
                k = _rotate(keys, cos[:total], sin[:total])
                values, entropy = self._score_layers(q[block], k)
                scores.append(values)
                entropies.append(entropy)
            scores = torch.cat(scores).mean(0)
            ranked = scores.argsort(descending=True, stable=True)
            return {
                "op": "score",
                "backend": self.backend,
                "cache_device": q.device.type,
                "cache_entries": len(self._keys),
                "cache_bytes": self._cache_bytes,
                "chunk_lengths": lengths,
                "layers": self.layers,
                "layer_entropies": dict(
                    zip(map(str, self.layers), torch.cat(entropies).tolist())
                ),
                "scores": scores.tolist(),
                "positions": ranked[: int(rate * total)].sort().values.tolist(),
            }
