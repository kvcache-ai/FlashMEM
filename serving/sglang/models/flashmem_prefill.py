# SPDX-License-Identifier: Apache-2.0
"""Plan a single Qwen3 prefill without changing the positions used for decode."""

from dataclasses import dataclass

# On SM89 a single output row changes GEMM reduction order. This tile kept
# the sampled logits identical in the tested Qwen3-8B BF16 configuration.
FINAL_ROWS = 480


@dataclass
class PrefillPlan:
    size: int
    split: int
    last_rows: int = 0
    kv_start: int | None = None
    rope: tuple | None = None


def plan_positions(req, count):
    """Split sorted query positions into scattered rows and a dense suffix."""
    indices = req.all_compute_idx
    redo = req.recompute_idx
    size = len(req.fill_ids)
    prefix = len(req.prefix_indices)
    if (
        req.is_kv_gen
        or req.return_hidden_states
        or req.fusionrag_selection is not None
        or req.flashmem_selection is not None
        or req.use_preprocess_cache
        or not indices
        or size <= prefix
        or len(indices) != count
        or len(redo) + size - prefix != count
        or indices[: len(redo)] != redo
        or indices[len(redo) :] != list(range(prefix, size))
    ):
        return None
    if prefix and (
        not redo
        or not req.fusionrag_rope
        or not req.hit_chunk_values
        or req.host_hit_length_fusionrag != prefix
        or (
            req.prefix_prompt_list
            and len(req.hit_chunk_values) != len(req.prefix_prompt_list)
        )
        or redo[0] < 0
        or redo[-1] >= prefix
        or any(a >= b for a, b in zip(redo, redo[1:]))
    ):
        return None
    split = len(redo)
    while split and indices[split - 1] == size - count + split - 1:
        split -= 1
    rows = FINAL_ROWS if count > FINAL_ROWS and count - split >= FINAL_ROWS else 0
    return PrefillPlan(size, split, rows)


def make_plan(model, batch):
    """Only the pinned single-request, non-quantized SM89 reader is supported."""
    import torch

    if (
        batch.batch_size != 1
        or not batch.reqs
        or len(batch.reqs) != 1
        or batch.is_prefill_only
        or batch.return_logprob
        or batch.capture_hidden_mode is None
        or batch.capture_hidden_mode.need_capture()
        or batch.padded_static_len >= 0
        or batch.spec_info is not None
        or model.layers_to_capture
        or model.start_layer != 0
        or model.end_layer != 36
        or model.config.intermediate_size != 12288
        or getattr(model.config, "sliding_window", None)
        or getattr(model.config, "quantization_config", None)
        or model.embed_tokens.weight.dtype != torch.bfloat16
        or batch.token_to_kv_pool.dtype != torch.bfloat16
        or batch.positions.ndim != 1
        or not batch.positions.is_contiguous()
        or len(batch.out_cache_loc) != len(batch.positions)
        or not batch.positions.is_cuda
        or not torch.__version__.startswith("2.9.")
        or torch.cuda.get_device_capability(batch.positions.device) != (8, 9)
        or not torch.backends.cuda.is_flash_attention_available()
    ):
        return None
    layer = model.layers[0].self_attn
    if (layer.num_heads, layer.num_kv_heads, layer.head_dim, layer.tp_size) != (
        32,
        8,
        128,
        1,
    ):
        return None
    return plan_positions(batch.reqs[0], len(batch.positions))
