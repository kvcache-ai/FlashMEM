"""Score local selector projections on CPU without SGLang."""

import torch

from .model import SelectorModel


def _attention(q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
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
    return scores / rows, entropy / rows


class CPUSelector(SelectorModel):
    backend = "torch"
    layer_batch_size = 1

    def __init__(self, model: str):
        super().__init__(model, device="cpu", dtype=torch.float32)

    def _score_layers(self, q, k):
        scores, entropy = _attention(q[0], k[0])
        return scores[None], entropy[None]
