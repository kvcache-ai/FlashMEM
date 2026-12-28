# SPDX-License-Identifier: Apache-2.0
"""Single-sequence BF16 GQA, with original absolute positions after RoPE."""

import torch
import triton
import triton.language as tl


def flash(q, k, v):
    # PyTorch 2.9 CUDA FlashAttention, bottom-right aligned causal rectangle.
    assert 0 < q.shape[0] <= k.shape[0] == v.shape[0]
    return torch.ops.aten._flash_attention_forward(
        q[None], k[None], v[None], None, None, len(q), len(k), 0.0, True, False
    )[0][0]


@triton.jit(do_not_specialize=["nq", "nk"])
def _sparse(
    Q,
    K,
    V,
    P,
    Out,
    nq,
    nk,
    SQ: tl.constexpr,
    SK: tl.constexpr,
    SV: tl.constexpr,
    M: tl.constexpr,
    N: tl.constexpr,
):
    # Softmax scale in base 2 is log2(e) / sqrt(128).
    # Long rows first. Each query tile has many all-valid blocks followed by
    # a smaller interval where the original absolute causal mask is required.
    head = tl.program_id(0)
    first = (tl.num_programs(1) - 1 - tl.program_id(1)) * M
    m = first + tl.arange(0, M)
    n = tl.arange(0, N)
    d = tl.arange(0, 128)
    pos = tl.load(P + m, mask=m < nq, other=0).to(tl.int32)
    lo = tl.load(P + first).to(tl.int32)
    hi = tl.load(P + tl.minimum(first + M, nq) - 1).to(tl.int32) + 1
    q = tl.load(
        Q + head * 128 + m[:, None] * SQ + d[None, :], mask=m[:, None] < nq, other=0.0
    )
    K += (head // 4) * 128
    V += (head // 4) * 128
    acc = tl.full((M, 128), 0.0, tl.float32)
    mx = tl.full((M,), -float("inf"), tl.float32)
    sm = tl.full((M,), 0.0, tl.float32)
    for stage in tl.static_range(2):
        if stage == 0:
            start, stop = 0, (lo // N) * N
        else:
            start, stop = (lo // N) * N, hi
        for i in range(start, stop, N):
            nn = i + n
            if stage == 0:
                k = tl.load(K + nn[None, :] * SK + d[:, None])
                v = tl.load(V + nn[:, None] * SV + d[None, :])
            else:
                k = tl.load(
                    K + nn[None, :] * SK + d[:, None], mask=nn[None, :] < nk, other=0.0
                )
                v = tl.load(
                    V + nn[:, None] * SV + d[None, :], mask=nn[:, None] < nk, other=0.0
                )
            z = tl.dot(q, k)
            if stage == 1:
                z = tl.where(nn[None, :] <= pos[:, None], z, -float("inf"))
            new_mx = tl.maximum(mx, tl.max(z, 1) * 0.12751743082459868)
            probs = tl.math.exp2(z * 0.12751743082459868 - new_mx[:, None])
            rescale = tl.math.exp2(mx - new_mx)
            sm = sm * rescale + tl.sum(probs, 1)
            acc = tl.dot(probs.to(tl.bfloat16), v, acc * rescale[:, None])
            mx = new_mx
    tl.store(
        Out + head * 128 + m[:, None] * 4096 + d[None, :],
        acc / sm[:, None],
        mask=m[:, None] < nq,
    )


def sparse(q, k, v, p):
    m, n = 128, 64
    if (
        q.shape[1:] != (32, 128)
        or k.shape[1:] != (8, 128)
        or k.shape != v.shape
        or p.shape != (len(q),)
        or not p.is_contiguous()
        or any(
            x.dtype != torch.bfloat16 or x.stride()[1:] != (128, 1) for x in (q, k, v)
        )
    ):
        raise ValueError("Expected BF16 Qwen3-8B projections and contiguous positions")
    out = torch.empty((len(q), 32, 128), device=q.device, dtype=q.dtype)
    _sparse[(32, triton.cdiv(len(q), m))](
        q,
        k,
        v,
        p,
        out,
        len(q),
        len(k),
        q.stride(0),
        k.stride(0),
        v.stride(0),
        m,
        n,
        num_warps=8,
        num_stages=3,
    )
    return out


def ordered_kv(batch, plan, layer):
    """Use a view only when physical slots are consecutive in prompt order."""
    ids = batch.fetch_mha_one_shot_kv_indices()
    key, value = batch.token_to_kv_pool.get_kv_buffer(layer)
    if ids.numel() != plan.size:
        raise ValueError("Unexpected KV length for FlashMEM prefill")
    if layer == 0 and torch.equal(ids[1:], ids[:-1] + 1):
        first = int(ids[0].item())
        if 0 <= first <= len(key) - plan.size:
            plan.kv_start = first
    if plan.kv_start is not None:
        return (
            key.narrow(0, plan.kv_start, plan.size),
            value.narrow(0, plan.kv_start, plan.size),
        )
    return key.index_select(0, ids), value.index_select(0, ids)


def prefill(module, batch, q, k, v, positions):
    """Read all causal keys, including keys of documents left in the cache."""
    plan = batch.flashmem_plan
    layer = module.attn.layer_id
    q = q.view(-1, 32, 128)
    k = k.view(-1, 8, 128)
    v = v.view(-1, 8, 128)
    if len(q) != plan.size:
        k, v = ordered_kv(batch, plan, layer)
    if layer == 35 and plan.last_rows:
        return flash(q[-plan.last_rows :], k, v).flatten(1)
    if not plan.split:
        return flash(q, k, v).flatten(1)

    # Only the left part has holes. FA2 aligns the suffix to the end of K/V.
    split = plan.split
    prefix = sparse(q[:split], k, v, positions[:split])
    suffix = flash(q[split:], k, v)
    return torch.cat((prefix, suffix), dim=0).flatten(1)
