"""Query-guided token selection on a local Qwen draft, independent of SGLang."""

from __future__ import annotations

import hashlib
from contextlib import ExitStack
from threading import Lock

import torch
from transformers import AutoConfig, AutoModel, AutoTokenizer


def _rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply full-head NeoX RoPE at the new positions, leaving cached keys intact."""
    left, right = x.chunk(2, dim=-1)
    return x * cos + torch.cat((-right, left), dim=-1) * sin


def _attention(q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, float]:
    """Average over query tokens and heads, normalizing over all documents at once."""
    length, heads, dim = q.shape
    kv_heads = k.shape[1]
    scores = k.new_zeros(k.shape[0])
    entropy = k.new_zeros(())
    # Bound temporary attention memory without repeating keys for grouped heads.
    for block in q.split(16):
        grouped = block.transpose(0, 1).reshape(kv_heads, heads // kv_heads, -1, dim)
        logits = torch.einsum("hgqd,khd->hgqk", grouped, k) * dim**-0.5
        probs = logits.softmax(-1)
        scores += probs.sum((0, 1, 2))
        entropy -= (probs * probs.clamp_min(1e-20).log()).sum()
    rows = length * heads
    return scores / rows, float(entropy / rows)


class CPUDraft:
    """Cache independent pre-RoPE keys and score retrieved passages on the CPU."""

    def __init__(self, model: str):
        config = AutoConfig.from_pretrained(model)
        if config.model_type not in ("qwen2", "qwen3"):
            raise ValueError(
                "Use a Qwen2, Qwen2.5 or Qwen3 text checkpoint for the CPU draft"
            )
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        self.model = (
            AutoModel.from_pretrained(model, config=config, dtype=torch.float32)
            .cpu()
            .eval()
        )
        count = len(self.model.layers)
        self.layers = list(range(count // 2, count))
        self._keys: dict[str, dict[int, torch.Tensor]] = {}
        self._cache_bytes = 0
        self._lock = Lock()

    def encode(self, text: str) -> list[int]:
        ids = self.tokenizer.encode(text, add_special_tokens=True)
        if not ids or len(ids) > self.model.config.max_position_embeddings:
            raise ValueError(
                "CPU draft input must be nonempty and fit its context window"
            )
        return ids

    def _capture(self, ids: list[int], kind: str) -> dict[int, torch.Tensor]:
        """Capture only K or Q, after optional Qwen3 normalization and before RoPE."""
        captured = {}
        with self._lock, ExitStack() as hooks:
            for index in self.layers:
                attn = self.model.layers[index].self_attn
                module = getattr(attn, f"{kind}_norm", None)
                if module is None:
                    module = getattr(attn, f"{kind}_proj")

                def record(_module, _args, output, layer=index, dim=attn.head_dim):
                    captured[layer] = output.reshape(len(ids), -1, dim).clone()

                hooks.enter_context(module.register_forward_hook(record))
            self.model(input_ids=torch.tensor([ids], device="cpu"), use_cache=False)
        return captured

    @torch.inference_mode()
    def prepare(self, chunk: str) -> str:
        key = hashlib.sha256(chunk.encode("utf-8")).hexdigest()
        if key not in self._keys:
            keys = self._capture(self.encode(chunk), "k")
            self._keys[key] = keys
            self._cache_bytes += sum(
                t.numel() * t.element_size() for t in keys.values()
            )
        return key

    @torch.inference_mode()
    def score(self, chunk_ids: list[str], query: str, rate: float) -> dict:
        if not chunk_ids or not 0 <= rate <= 1:
            raise ValueError("Provide saved chunks and a rate in [0, 1]")
        docs = [self._keys[key] for key in chunk_ids]
        lengths = [doc[self.layers[0]].shape[0] for doc in docs]
        total = sum(lengths)
        ids = self.encode(query)
        if total + len(ids) > self.model.config.max_position_embeddings:
            raise ValueError("Documents and query exceed the CPU draft context window")

        queries = self._capture(ids, "q")
        positions = torch.arange(total + len(ids), device="cpu")[None, :]
        cos, sin = self.model.rotary_emb(queries[self.layers[0]], positions)
        cos, sin = cos[0, :, None, :], sin[0, :, None, :]
        layer_scores, entropies = [], {}
        for layer in self.layers:
            keys = torch.cat([doc[layer] for doc in docs])
            k = _rotate(keys, cos[:total], sin[:total])
            q = _rotate(queries[layer], cos[total:], sin[total:])
            scores, entropy = _attention(q, k)
            layer_scores.append(scores)
            entropies[str(layer)] = entropy

        scores = torch.stack(layer_scores).mean(0).tolist()
        # Stable sort favors earlier tokens for ties, matching the server selector.
        ranked = sorted(range(total), key=scores.__getitem__, reverse=True)
        return {
            "op": "score",
            "backend": "torch",
            "cache_device": "cpu",
            "cache_entries": len(self._keys),
            "cache_bytes": self._cache_bytes,
            "chunk_lengths": lengths,
            "layers": self.layers,
            "layer_entropies": entropies,
            "scores": scores,
            "positions": sorted(ranked[: int(total * rate)]),
        }
