# SPDX-License-Identifier: Apache-2.0
# Adapted for FlashMEM. See serving/NOTICE.
"""Global document softmax scoring, without materializing an attention matrix."""

import torch
import triton
import triton.language as tl


# Query and chunk lengths vary per request. Reuse the compiled kernel.
@triton.jit(do_not_specialize=["M", "N"])
def _rows(
    Q,
    K,
    LSE,
    ENT,
    M,
    N,
    H: tl.constexpr,
    HK: tl.constexpr,
    D: tl.constexpr,
    BD: tl.constexpr,
    BM: tl.constexpr = 16,
    BN: tl.constexpr = 64,
):
    layer = tl.program_id(2)
    Q += layer * M * H * D
    K += layer * N * HK * D
    LSE += layer * M * H
    h = tl.program_id(0)
    rows = tl.program_id(1) * BM + tl.arange(0, BM)
    cols = tl.arange(0, BN)
    d = tl.arange(0, BD)
    q = tl.load(
        Q + (rows[:, None] * H + h) * D + d[None, :],
        (rows[:, None] < M) & (d[None, :] < D),
        0,
    )
    maximum = tl.full((BM,), -float("inf"), tl.float32)
    total = tl.full((BM,), 0, tl.float32)
    weighted = tl.full((BM,), 0, tl.float32)
    for start in range(tl.cdiv(N, BN)):
        keys = start * BN + cols
        k = tl.load(
            K + (keys[None, :] * HK + h // (H // HK)) * D + d[:, None],
            (keys[None, :] < N) & (d[:, None] < D),
            0,
        )
        logits = tl.dot(q, k, input_precision="ieee") * (D**-0.5)
        logits = tl.where(keys[None, :] < N, logits, -float("inf"))
        updated = tl.maximum(maximum, tl.max(logits, 1))
        rescale = tl.exp(maximum - updated)
        p = tl.exp(logits - updated[:, None])
        weighted = weighted * rescale + tl.sum(
            p * tl.where(keys[None, :] < N, logits, 0.0), 1
        )
        total = total * rescale + tl.sum(p, 1)
        maximum = updated
    lse = maximum + tl.log(total)
    tl.store(LSE + rows * H + h, lse, rows < M)
    tl.store(ENT + (layer * M + rows) * H + h, lse - weighted / total, rows < M)


# Query and chunk lengths vary per request. Reuse the compiled kernel.
@triton.jit(do_not_specialize=["M", "N"])
def _scores(
    Q,
    K,
    LSE,
    OUT,
    M,
    N,
    H: tl.constexpr,
    HK: tl.constexpr,
    D: tl.constexpr,
    BD: tl.constexpr,
    BM: tl.constexpr = 16,
    BN: tl.constexpr = 64,
):
    layer = tl.program_id(2)
    Q += layer * M * H * D
    K += layer * N * HK * D
    LSE += layer * M * H
    h = tl.program_id(0)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    rows = tl.arange(0, BM)
    d = tl.arange(0, BD)
    k = tl.load(
        K + (cols[None, :] * HK + h // (H // HK)) * D + d[:, None],
        (cols[None, :] < N) & (d[:, None] < D),
        0,
    )
    summed = tl.full((BN,), 0.0, tl.float32)
    for start in range(tl.cdiv(M, BM)):
        query_rows = start * BM + rows
        q = tl.load(
            Q + (query_rows[:, None] * H + h) * D + d[None, :],
            (query_rows[:, None] < M) & (d[None, :] < D),
            0,
        )
        logits = tl.dot(q, k, input_precision="ieee") * (D**-0.5)
        lse = tl.load(LSE + query_rows * H + h, query_rows < M, 0.0)
        probabilities = tl.exp(logits - lse[:, None])
        summed += tl.sum(tl.where(query_rows[:, None] < M, probabilities, 0.0), 0)
    tl.store(OUT + (layer * H + h) * N + cols, summed / M, cols < N)


def layer_attention_scores(q, k):
    """Batch independent draft layers on the third Triton grid dimension."""
    layers, m, h, d = q.shape
    n, hk = k.shape[1:3]
    if (
        k.shape != (layers, n, hk, d)
        or min(layers, m, h, n, hk) < 1
        or h % hk
        or d != 64
        or not q.is_cuda
        or q.device != k.device
    ):
        raise ValueError("Expected matching CUDA Qwen2.5 draft projections")
    q, k = q.float().contiguous(), k.float().contiguous()
    lse = q.new_empty((layers, m, h))
    entropy = torch.empty_like(lse)
    partial = q.new_empty((layers, h, n))
    _rows[(h, triton.cdiv(m, 16), layers)](q, k, lse, entropy, m, n, h, hk, d, d)
    _scores[(h, triton.cdiv(n, 64), layers)](q, k, lse, partial, m, n, h, hk, d, d)
    return partial.mean(1), entropy.mean((1, 2))


def paper_attention_scores(q, k, backend="triton"):
    """Score document keys against query vectors using FP32 dot products.

    Q has shape [query, heads, dim] and K has shape [document_tokens, kv_heads, dim].
    The softmax spans all document tokens. Compute entropy per query and head
    before averaging across rows.
    """
    if q.ndim != 3 or k.ndim != 3 or min(q.shape) == 0 or min(k.shape) == 0:
        raise ValueError("Q and K must be nonempty rank-three tensors")
    m, h, d = q.shape
    n, hk, kd = k.shape
    if kd != d or h % hk or q.device != k.device:
        raise ValueError("Incompatible Q/K dimensions or devices")
    q, k = q.float().contiguous(), k.float().contiguous()
    if backend == "torch":
        grouped = q.transpose(0, 1).reshape(hk, h // hk, m, d)
        logits = torch.einsum("hgqd,khd->hgqk", grouped, k) * d**-0.5
        p = logits.softmax(-1)
        return p.mean((0, 1, 2)), -(p * p.clamp_min(1e-20).log()).sum(-1).mean()
    if backend != "triton" or not q.is_cuda:
        raise ValueError("backend must be torch, or triton with CUDA tensors")
    lse = torch.empty((m, h), device=q.device, dtype=torch.float32)
    entropy = torch.empty_like(lse)
    partial = torch.empty((h, n), device=q.device, dtype=torch.float32)
    bd = triton.next_power_of_2(d)
    _rows[(h, triton.cdiv(m, 16))](q, k, lse, entropy, m, n, h, hk, d, bd)
    _scores[(h, triton.cdiv(n, 64))](q, k, lse, partial, m, n, h, hk, d, bd)
    return partial.mean(0), entropy.mean()
