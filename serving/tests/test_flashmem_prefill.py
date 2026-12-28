# SPDX-License-Identifier: Apache-2.0
"""Check the prepared runtime on an SM89 GPU without loading reader weights."""

from types import SimpleNamespace

import torch

from sglang.srt.layers.attention.triton_ops.flashmem_prefill import prefill
from sglang.srt.layers.attention.triton_ops.flashmem_score import (
    layer_attention_scores,
    paper_attention_scores,
)
from sglang.srt.models.flashmem_prefill import make_plan
from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode


def check_attention(prefix, redo, shuffled):
    size = 769
    ix = [*redo, *range(prefix, size)]
    positions = torch.tensor(ix, device="cuda")
    slots = (
        torch.randperm(size, device="cuda")
        if shuffled
        else torch.arange(size, device="cuda")
    ) + 7
    pool = torch.randn(2, size + 7, 8, 128, dtype=torch.bfloat16, device="cuda")
    module = SimpleNamespace(
        num_heads=32,
        num_kv_heads=8,
        head_dim=128,
        tp_size=1,
        attn=SimpleNamespace(layer_id=0),
    )
    model = SimpleNamespace(
        config=SimpleNamespace(intermediate_size=12288),
        start_layer=0,
        end_layer=36,
        layers_to_capture=[],
        layers=[SimpleNamespace(self_attn=module)],
        embed_tokens=SimpleNamespace(weight=pool),
    )
    req = SimpleNamespace(
        fill_ids=range(size),
        all_compute_idx=ix,
        recompute_idx=redo,
        prefix_indices=range(prefix),
        hit_chunk_values=[True],
        prefix_prompt_list=["document"],
        host_hit_length_fusionrag=prefix,
        flashmem_selection=None,
        fusionrag_selection=None,
        use_preprocess_cache=False,
        is_kv_gen=False,
        fusionrag_rope=True,
        return_hidden_states=False,
    )
    batch = SimpleNamespace(
        reqs=[req],
        positions=positions,
        batch_size=1,
        out_cache_loc=slots[positions],
        capture_hidden_mode=CaptureHiddenMode.NULL,
        padded_static_len=-1,
        is_prefill_only=False,
        return_logprob=False,
        spec_info=None,
        token_to_kv_pool=SimpleNamespace(
            dtype=pool.dtype, get_kv_buffer=lambda _: pool
        ),
        fetch_mha_one_shot_kv_indices=lambda: slots,
    )
    plan = batch.flashmem_plan = make_plan(model, batch)
    assert plan is not None
    q = torch.randn(len(ix), 32, 128, dtype=pool.dtype, device="cuda")
    k, v = pool[:, slots]
    # Compare to explicit FP32 GQA using the absolute causal mask.
    mask = torch.arange(size, device="cuda")[None, :] <= positions[:, None]
    groups = q.float().reshape(len(ix), 8, 4, 128)
    logits = torch.einsum("mhgd,nhd->hgmn", groups, k.float()) / (128**0.5)
    weights = logits.masked_fill(~mask, -torch.inf).softmax(-1)
    expected = torch.einsum("hgmn,nhd->mhgd", weights, v.float()).flatten(1)
    for layer in (0, 35):
        module.attn.layer_id = layer
        actual = prefill(module, batch, q, k[positions], v[positions], positions)
        rows = plan.last_rows if layer == 35 and plan.last_rows else len(ix)
        assert actual.shape == (rows, 4096)
        target = expected[-rows:]
        error = torch.linalg.vector_norm(
            actual.float() - target
        ) / torch.linalg.vector_norm(target)
        assert error < 0.01, (layer, error.item())
    if prefix:
        assert plan.kv_start == (None if shuffled else 7)


def check_scores():
    q = torch.randn(4, 17, 14, 64, device="cuda")
    k = torch.randn(4, 131, 2, 64, device="cuda")
    scores, entropies = layer_attention_scores(q, k)
    for i in range(4):
        expected, entropy = paper_attention_scores(q[i], k[i], "torch")
        torch.testing.assert_close(scores[i], expected, rtol=2e-5, atol=2e-7)
        torch.testing.assert_close(entropies[i], entropy, rtol=2e-5, atol=2e-5)


@torch.inference_mode()
def main():
    torch.manual_seed(123)
    torch.backends.cuda.matmul.allow_tf32 = False
    check_scores()
    check_attention(0, [], False)
    for shuffled in (False, True):
        check_attention(745, list(range(620, 745)), shuffled)
        check_attention(745, [0, 33, 207, *range(280, 745)], shuffled)
        check_attention(745, list(range(0, 710, 3)), shuffled)
    print("Prefill and batched scoring checks passed")


if __name__ == "__main__":
    main()
