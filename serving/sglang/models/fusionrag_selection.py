# SPDX-License-Identifier: Apache-2.0
# Adapted for FlashMEM. See serving/NOTICE.
"""Score cached FusionRAG documents during a query-only forward pass."""

import torch
from sglang.srt.models.flashmem_selection import selected_layers


class FusionRAGTiming:
    def __init__(self):
        self.kv_load = []
        self.rope_start = None
        self.rope_end = None
        self.query_end = None
        self.score_steps = []
        self.score_reduce = None

    @staticmethod
    def event():
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        return event

    def as_ms(self):
        score_ms = sum(start.elapsed_time(end) for start, end in self.score_steps)
        return {
            "kv_load": (
                self.kv_load[0].elapsed_time(self.kv_load[1])
                if self.kv_load and self.kv_load[1].query()
                else None
                if self.kv_load
                else 0.0
            ),
            "rope_fix": self.rope_start.elapsed_time(self.rope_end),
            "query_forward": max(
                0.0, self.rope_end.elapsed_time(self.query_end) - score_ms
            ),
            "qk_score": score_ms
            + self.score_reduce[0].elapsed_time(self.score_reduce[1]),
        }


def mark_rope_timing(batch, *, start):
    if not batch.forward_mode.is_extend() or not batch.reqs:
        return
    timing = getattr(batch.reqs[0], "fusionrag_timing", None)
    if timing is not None:
        if start:
            timing.rope_start = timing.event()
        else:
            timing.rope_end = timing.event()


def add_response_timing(req):
    timing = getattr(req, "fusionrag_timing", None)
    if timing is None:
        return
    result = (req.customized_info or {}).get("fusionrag_selection", [])
    if result and "scores" in result[0]:
        result[0]["timing_ms"] = timing.as_ms()
        result[0]["timing_tp_rank"] = 0
    req.fusionrag_timing = None


def fusionrag_layers(count, mode):
    if mode in ("last", "last_half", "all"):
        return selected_layers(count, mode)
    if isinstance(mode, str) and mode.startswith("-") and mode[1:].isdecimal():
        mode = int(mode)
    if type(mode) is not int or not -count <= mode <= -1:
        raise ValueError(
            f"FusionRAG layers must be last, last_half, all, or an index from {-count} to -1"
        )
    return [count + mode]


def validate_request(obj, args, model_config):
    model_type = model_config.model_type
    params = obj.fusionrag_params
    p = params.get("fusionrag_selection")
    if not isinstance(p, dict):
        raise ValueError("fusionrag_selection must be an object")
    if model_type not in ("qwen2", "qwen3", "glm4_moe"):
        raise ValueError("FusionRAG scoring supports Qwen2, Qwen3 and GLM-4.5")
    if model_type != "glm4_moe" and args.tp_size != 1:
        raise ValueError("Qwen FusionRAG scoring currently requires TP=1")
    if (
        args.pp_size != 1
        or args.dp_size != 1
        or args.enable_dp_attention
        or args.max_running_requests != 1
        or not args.disable_overlap_schedule
        or args.chunked_prefill_size != -1
        or not args.enable_hierarchical_cache
        or args.page_size != 1
        or args.attention_backend != "triton"
    ):
        raise ValueError(
            "FusionRAG scoring requires single-request PP=DP=1, HiCache, standard Triton, no overlap/chunked prefill"
        )
    if obj.stream or obj.sampling_params.get("max_new_tokens") != 1:
        raise ValueError("FusionRAG scoring requires nonstreaming max_new_tokens=1")
    if params.get("save_cache") or params.get("flashmem_selection"):
        raise ValueError(
            "FusionRAG scoring cannot prepare caches or run FlashMEM selection"
        )
    if params.get("recompute_idx") != [] or not params.get("rope", True):
        raise ValueError(
            "Use recompute_idx=[] and rope=true for query-only FusionRAG scoring"
        )
    parts = params.get("prompt_list", [])
    if len(parts) < 3 or params.get("prefix_prompt_list") != parts[:-1]:
        raise ValueError(
            "Provide [system, docs..., query] and matching prefix_prompt_list"
        )
    if params.get("prefix_prompt") != "".join(parts[:-1]):
        raise ValueError("prefix_prompt must equal system + all documents")
    fusionrag_layers(model_config.num_hidden_layers, p.get("layers", "last"))


def begin(model, batch):
    if not batch.forward_mode.is_extend() or not batch.reqs:
        return
    for req in batch.reqs:
        p = getattr(req, "fusionrag_selection", None)
        if p is None:
            continue
        req.fr_score_error = None
        req.fr_original_keys = {}
        req.fr_scores = []
        req.fr_layers = fusionrag_layers(
            model.config.num_hidden_layers, p.get("layers", "last")
        )
        lengths = [len(ids) for ids in req.prompt_ids_list]
        end = sum(lengths[:-1])
        req.fr_lengths = lengths[1:-1]
        req.fr_query_start = end
        if (
            batch.batch_size != 1
            or not req.fr_lengths
            or any(n == 0 for n in req.fr_lengths)
            or req.all_compute_idx != list(range(end, len(req.origin_input_ids)))
            or len(req.prefix_indices) != end
        ):
            req.fr_score_error = "Scoring requires fully cached system/docs and a complete query-only extend"
            continue
        # A radix prefix can use different positions from those in the chunk cache.
        covered = set()
        for hit in req.hit_chunk_values:
            covered.update(hit.current_position.tolist())
        if not set(range(lengths[0], end)).issubset(covered):
            req.fr_score_error = "Every scored document must be loaded from chunk cache"
            continue
        start = lengths[0]
        # Snapshot post-RoPE keys before fix_rope changes their positions in place.
        for layer in req.fr_layers:
            pool = batch.token_to_kv_pool.get_key_buffer(layer)
            req.fr_original_keys[layer] = pool[req.prefix_indices[start:end]]


def capture(module, q, batch):
    if not batch.forward_mode.is_extend() or not batch.reqs:
        return
    for req in batch.reqs:
        if getattr(req, "fusionrag_selection", None) is None or req.fr_score_error:
            continue
        layer = module.attn.layer_id
        if layer not in req.fr_layers:
            continue
        from sglang.srt.layers.attention.triton_ops.flashmem_score import (
            paper_attention_scores,
        )

        q = q.view(-1, module.num_heads, module.head_dim)
        raw = req.fr_original_keys[layer]
        # FusionRAG normalizes each document independently. Query vectors
        # already carry the rotary embeddings for their final positions.
        timing = getattr(req, "fusionrag_timing", None)
        score_start = timing.event() if timing is not None else None
        scores, start = [], 0
        for length in req.fr_lengths:
            score, _ = paper_attention_scores(q, raw[start : start + length], "triton")
            scores.append(score)
            start += length
        req.fr_scores.append(torch.cat(scores))
        if timing is not None:
            timing.score_steps.append((score_start, timing.event()))
        del req.fr_original_keys[layer]


def finish(model, batch):
    if not batch.forward_mode.is_extend() or not batch.reqs:
        return
    for req in batch.reqs:
        if getattr(req, "fusionrag_selection", None) is None:
            continue
        timing = getattr(req, "fusionrag_timing", None)
        if timing is not None:
            timing.query_end = timing.event()
        result = {"backend": "triton", "normalization": "per_chunk"}
        error = req.fr_score_error
        if not error and len(req.fr_scores) != len(req.fr_layers):
            error = "Not every selected layer was scored"

        from sglang.srt.distributed import get_tp_group

        tp = get_tp_group()
        if tp.world_size > 1:
            # Agree on errors before reducing scores so no rank skips the collective.
            device = batch.input_ids.device
            failed = torch.tensor([int(bool(error))], device=device, dtype=torch.int32)
            if tp.all_reduce(failed).item():
                error = error or "FusionRAG scoring failed on another TP rank"
        if error:
            result["error"] = error
        else:
            reduce_start = timing.event() if timing is not None else None
            scores = torch.stack(req.fr_scores).mean(0)
            if tp.world_size > 1:
                # Each TP rank has the same number of query heads.
                scores = tp.all_reduce(scores) / tp.world_size
            if timing is not None:
                timing.score_reduce = (reduce_start, timing.event())
            result.update(
                scores=scores.cpu().tolist(),
                chunk_lengths=req.fr_lengths,
                layers=req.fr_layers,
                index_scope="concatenated document tokens; excludes system/query",
            )
        req.customized_info = dict(
            req.customized_info or {}, fusionrag_selection=[result]
        )
        req.fr_original_keys = {}
        req.fr_scores = []
