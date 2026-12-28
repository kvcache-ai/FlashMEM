# SPDX-License-Identifier: Apache-2.0
"""Exercise the prepared Triton backend on CUDA without reader weights."""

from types import SimpleNamespace

import torch
from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
from sglang.srt.layers.attention.triton_ops.extend_attention import extend_attention_fwd
from sglang.srt.layers.attention.triton_ops.flashmem_score import (
    layer_attention_scores,
    paper_attention_scores,
)
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.models.flashmem_prefill import PrefillPlan, ordered_kv


def check_attention(scattered, tail, shuffled, heads, kv_heads, dim):
    size = 769
    positions = torch.tensor([*scattered, *range(size - tail, size)], device="cuda")
    slots = torch.arange(size, device="cuda") + 7
    if shuffled:
        slots = slots[torch.randperm(size, device="cuda")]
    pool = torch.randn(2, size + 7, kv_heads, dim, dtype=torch.bfloat16, device="cuda")
    plan = PrefillPlan(size, len(scattered), final_layer=5)
    batch = SimpleNamespace(
        flashmem_plan=plan,
        positions=positions,
        token_to_kv_pool=SimpleNamespace(
            get_kv_buffer=lambda _: pool,
            get_key_buffer=lambda _: pool[0],
            get_value_buffer=lambda _: pool[1],
        ),
        fetch_mha_one_shot_kv_indices=lambda: slots,
    )
    qo_indptr = torch.tensor([0, len(positions)], device="cuda", dtype=torch.int32)
    metadata = SimpleNamespace(
        qo_indptr=qo_indptr,
        full_indptr=qo_indptr.new_tensor([0, size]),
        kv_indptr=qo_indptr.new_tensor([0, size - tail]),
        kv_indices=slots[: size - tail],
        custom_mask=None,
        mask_indptr=None,
        max_extend_len=tail,
    )
    backend = SimpleNamespace(
        forward_metadata=metadata, extend_attention_fwd=extend_attention_fwd
    )
    q = torch.randn(len(positions), heads, dim, dtype=pool.dtype, device="cuda")
    k, v = pool[:, slots]
    # FP32 reference for grouped queries at their original absolute positions.
    mask = torch.arange(size, device="cuda")[None, :] <= positions[:, None]
    groups = q.float().reshape(len(positions), kv_heads, -1, dim)
    logits = torch.einsum("mhgd,nhd->hgmn", groups, k.float()) / dim**0.5
    weights = logits.masked_fill(~mask, -torch.inf).softmax(-1)
    expected = torch.einsum("hgmn,nhd->mhgd", weights, v.float()).flatten(1)
    for layer_id, rows in ((0, len(q)), (plan.final_layer, 1)):
        layer = RadixAttention(heads, dim, dim**-0.5, kv_heads, layer_id)
        key, value = ordered_kv(batch, layer_id, k[positions], v[positions])
        actual = TritonAttnBackend.forward_extend(
            backend,
            q.flatten(1),
            key.view_as(k),
            value.view_as(v),
            layer,
            batch,
            save_kv_cache=False,
        )
        assert actual.shape == (rows, heads * dim)
        target = expected[-rows:]
        error = (actual.float() - target).norm() / target.norm()
        assert error < 0.01, (layer_id, error.item())
        assert qo_indptr.tolist() == [0, len(positions)]


def check_scores(heads, kv_heads, dim):
    q = torch.randn(4, 17, heads, dim, device="cuda")
    k = torch.randn(4, 131, kv_heads, dim, device="cuda")
    scores, entropies = layer_attention_scores(q, k)
    for i in range(len(q)):
        expected, entropy = paper_attention_scores(q[i], k[i], "torch")
        torch.testing.assert_close(scores[i], expected, rtol=2e-5, atol=2e-7)
        torch.testing.assert_close(entropies[i], entropy, rtol=2e-5, atol=2e-5)


@torch.inference_mode()
def main():
    torch.manual_seed(123)
    torch.backends.cuda.matmul.allow_tf32 = False
    check_scores(14, 2, 64)
    check_scores(8, 2, 96)
    check_attention([], 769, False, 8, 2, 64)
    for shuffled in (False, True):
        check_attention([], 149, shuffled, 8, 2, 64)
        check_attention([0, 33, 207], 489, shuffled, 32, 8, 128)
        check_attention(list(range(0, 710, 3)), 24, shuffled, 8, 4, 96)
    print("Prefill and batched scoring checks passed")


if __name__ == "__main__":
    main()
