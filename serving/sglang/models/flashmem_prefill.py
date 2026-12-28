# SPDX-License-Identifier: Apache-2.0
"""Split a generation prefill into scattered queries and a contiguous suffix."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor


@dataclass
class PrefillPlan:
    size: int
    split: int
    final_layer: int
    rope: tuple[Tensor, Tensor, Tensor] | None = None
    kv_index: slice | Tensor | None = None
    prefix_indptr: Tensor | None = None

    def scattered_indptr(self, qo_indptr):
        # Bound the query rows without shortening the keys or changing decode.
        if self.prefix_indptr is None:
            self.prefix_indptr = qo_indptr.clamp_max(self.split)
        return self.prefix_indptr


def make_plan(reader, batch):
    """Only ordinary single-request generation consumes just the last output."""
    if (
        batch.batch_size != 1
        or not batch.reqs
        or batch.is_prefill_only
        or batch.return_logprob
        or batch.capture_hidden_mode is None
        or batch.capture_hidden_mode.need_capture()
        or batch.padded_static_len >= 0
        or batch.spec_info is not None
        or reader.capture_aux_hidden_states
        or reader.model.layers_to_capture
        or reader.pp_group.world_size != 1
        or reader.quant_config is not None
        or len(batch.out_cache_loc) != len(batch.positions)
    ):
        return None
    req = batch.reqs[0]
    if (
        req.is_kv_gen
        or req.return_hidden_states
        or req.fusionrag_selection is not None
        or req.flashmem_selection is not None
        or req.use_preprocess_cache
    ):
        return None

    prefix = len(req.prefix_indices)
    if prefix and (
        not req.fusionrag_rope
        or not req.hit_chunk_values
        or req.host_hit_length_fusionrag != prefix
        or len(req.hit_chunk_values) != len(req.prefix_prompt_list or [])
    ):
        return None

    # The scheduler sorts the queries, but the KV write slots follow the
    # caller's recompute order. Both must agree before we can use a suffix.
    indices = req.all_compute_idx
    size = len(req.fill_ids)
    count = len(batch.positions)
    redo = req.recompute_idx
    if (
        size <= prefix
        or len(indices) != count
        or count != len(redo) + size - prefix
        or indices[: len(redo)] != redo
        or indices[-1] != size - 1
        or (redo and redo[0] < 0)
    ):
        return None
    split = len(redo)
    while split and indices[split - 1] == indices[split] - 1:
        split -= 1
    return PrefillPlan(size, split, reader.model.end_layer - 1)


def ordered_kv(batch, layer, k, v):
    """Reuse fresh dense projections or read cached slots in prompt order."""
    import torch

    plan = batch.flashmem_plan
    if plan is not None and len(k) == plan.size:
        return k, v

    key, value = batch.token_to_kv_pool.get_kv_buffer(layer)
    index = batch.fetch_mha_one_shot_kv_indices()
    if plan is not None:
        if plan.kv_index is None:
            if index.numel() != plan.size:
                raise ValueError("KV slots must cover the full prompt")
            if torch.equal(index[1:], index[:-1] + 1):
                start = int(index[0])
                index = slice(start, start + plan.size)
            plan.kv_index = index
        index = plan.kv_index
    return key[index].flatten(1), value[index].flatten(1)
