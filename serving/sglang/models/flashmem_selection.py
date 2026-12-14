# SPDX-License-Identifier: Apache-2.0
# Adapted for FlashMEM. See serving/NOTICE.
"""FlashMEM token selection during SGLang prefill.

Each worker maintains a byte-limited GPU cache of pre-RoPE keys. Entries become
visible after a complete prefill and stay immutable across queries. SGLang
manages the temporary KV tensors used by the forward pass.
"""

import collections
import hashlib
import json
import math
import os
import uuid


class FlashMemKeyCache:
    def __init__(self, max_bytes=None):
        if max_bytes is None:
            size_gb = os.environ.get("SGLANG_FLASHMEM_CACHE_SIZE_GB")
            if size_gb is None:
                max_bytes = int(
                    os.environ.get("SGLANG_FLASHMEM_CACHE_MAX_BYTES", 10**9)
                )
            else:
                try:
                    size_bytes = float(size_gb) * 10**9
                except ValueError as exc:
                    raise ValueError(
                        "SGLANG_FLASHMEM_CACHE_SIZE_GB must be a positive number"
                    ) from exc
                if not math.isfinite(size_bytes) or size_bytes < 1:
                    raise ValueError(
                        "SGLANG_FLASHMEM_CACHE_SIZE_GB must represent at least one byte"
                    )
                max_bytes = int(size_bytes)
        if max_bytes <= 0:
            raise ValueError("FlashMEM cache size must be positive")
        self.max_bytes = max_bytes
        self.namespace = uuid.uuid4().hex
        self.entries = collections.OrderedDict()
        self.bytes = 0

    def key(self, tokens, layers):
        value = json.dumps([self.namespace, tokens, layers], separators=(",", ":"))
        return hashlib.sha256(value.encode()).hexdigest()

    def get(self, key):
        entry = self.entries[key]
        self.entries.move_to_end(key)
        return entry

    def put(self, key, tokens, keys):
        size = sum(v.numel() * v.element_size() for v in keys.values())
        if size > self.max_bytes:
            raise ValueError("Chunk exceeds selector K cache byte limit")
        if key in self.entries:
            return False
        while self.bytes + size > self.max_bytes:
            _, evicted = self.entries.popitem(last=False)
            self.bytes -= evicted["bytes"]
        self.entries[key] = dict(tokens=list(tokens), keys=keys, bytes=size)
        self.bytes += size
        return True

    @property
    def device(self):
        if not self.entries:
            return None
        entry = next(iter(self.entries.values()))
        return str(next(iter(entry["keys"].values())).device)

    def clear(self):
        self.entries.clear()
        self.bytes = 0


def selected_layers(count, mode):
    if mode == "last_half":
        return list(range(count // 2, count))
    if mode == "last":
        return [count - 1]
    if mode in ("all", "top_entropy"):
        return list(range(count))
    raise ValueError("layers must be last_half, last, all, or top_entropy")


def stable_positions(scores, rate, mandatory=()):
    forced = set(mandatory)
    if not 0 <= rate <= 1 or not forced.issubset(range(len(scores))):
        raise ValueError("Invalid rate or mandatory positions")
    eligible = [i for i in range(len(scores)) if i not in forced]
    chosen = sorted(eligible, key=lambda i: (-float(scores[i]), i))[
        : math.floor(len(eligible) * rate)
    ]
    return sorted(forced | set(chosen))


def validate_request(obj, server_args):
    params = getattr(obj, "fusionrag_params", None) or {}
    if "flashmem_selection" not in params:
        return
    p = params["flashmem_selection"]
    if not isinstance(p, dict) or p.get("op") not in ("prepare", "score", "clear"):
        raise ValueError("flashmem_selection.op must be prepare, score, or clear")
    if set(obj.fusionrag_params) != {"flashmem_selection"}:
        raise ValueError(
            "flashmem_selection cannot be combined with target FusionRAG parameters"
        )
    a = server_args
    if (
        a.tp_size != 1
        or a.pp_size != 1
        or a.dp_size != 1
        or a.max_running_requests != 1
        or not a.disable_overlap_schedule
        or a.chunked_prefill_size != -1
        or not a.enable_hierarchical_cache
        or a.page_size != 1
        or a.attention_backend != "triton"
        or a.enable_torch_compile
        or a.enable_piecewise_cuda_graph
        or a.enable_deterministic_inference
    ):
        raise ValueError(
            "FlashMEM selection requires TP=PP=DP=1, max-running-requests=1, "
            "disable-overlap-schedule, chunked-prefill-size=-1, "
            "enable-hierarchical-cache, page-size=1, standard Triton, no torch compile"
        )
    if (
        a.skip_tokenizer_init
        or obj.input_embeds is not None
        or obj.lora_id is not None
        or obj.session_params is not None
    ):
        raise ValueError(
            "FlashMEM selection does not support skipped tokenizer, embeddings, LoRA, or sessions"
        )
    if (
        obj.stream
        or not isinstance(obj.sampling_params, dict)
        or obj.sampling_params.get("max_new_tokens") != 1
    ):
        raise ValueError(
            "FlashMEM selection requires stream=false and sampling_params.max_new_tokens=1"
        )
    selected_layers(2, p.get("layers", "last_half"))
    if p.get("backend", "triton") not in ("torch", "triton"):
        raise ValueError("flashmem_selection.backend must be torch or triton")
    if p.get("op") == "score":
        chunks = p.get("chunks")
        if (
            not isinstance(chunks, list)
            or not chunks
            or any(not isinstance(v, str) for v in chunks)
        ):
            raise ValueError("score requires a nonempty list of chunk IDs")
        k = p.get("entropy_top_k", 10)
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError("entropy_top_k must be a positive integer")
        rate = p.get("rate")
        if "rate" in p and (
            isinstance(rate, bool)
            or not isinstance(rate, (int, float))
            or not math.isfinite(rate)
            or not 0 <= rate <= 1
        ):
            raise ValueError("rate must be between zero and one")
        mandatory = p.get("mandatory_positions", [])
        if not isinstance(mandatory, list) or any(
            isinstance(i, bool) or not isinstance(i, int) or i < 0 for i in mandatory
        ):
            raise ValueError(
                "mandatory_positions must be a list of nonnegative integers"
            )
    if p.get("op") == "prepare" and p.get("layers", "last_half") == "top_entropy":
        raise ValueError("Prepare all layers before scoring with top_entropy")


def _set_result(req, store, result):
    result.update(
        cache_bytes=store.bytes,
        cache_entries=len(store.entries),
        cache_device=store.device,
    )
    req.customized_info = dict(req.customized_info or {}, flashmem_selection=[result])


def prepare_cache_hit(model, req):
    store = getattr(model, "flashmem_key_cache", None)
    if (
        store is None
        or req.return_logprob
        or req.return_hidden_states
        or req.return_routed_experts
    ):
        return False

    params = req.flashmem_selection
    layers = selected_layers(
        model.config.num_hidden_layers, params.get("layers", "last_half")
    )
    key = store.key(req.origin_input_ids, layers)
    try:
        entry = store.get(key)
    except KeyError:
        return False

    _set_result(
        req,
        store,
        dict(
            op="prepare",
            backend=params.get("backend", "triton"),
            chunk_id=key,
            cache_hit=True,
            token_ids=entry["tokens"],
            layers=layers,
        ),
    )
    return True


def begin(model, batch):
    if batch.reqs is None or not batch.forward_mode.is_extend():
        return
    if not any(getattr(r, "flashmem_selection", None) for r in batch.reqs):
        return
    if not hasattr(model, "flashmem_key_cache"):
        model.flashmem_key_cache = FlashMemKeyCache()
    for req in batch.reqs:
        p = req.flashmem_selection
        if p is None:
            continue
        req.paper_error = None
        req.paper_keys = {}
        req.flashmem_scores = []
        req.paper_entries = []
        req.paper_layers = selected_layers(
            model.config.num_hidden_layers, p.get("layers", "last_half")
        )
        if (
            batch.batch_size != 1
            or any(batch.extend_prefix_lens_cpu)
            or batch.extend_seq_lens_cpu[0] != len(req.origin_input_ids)
        ):
            req.paper_error = "FlashMEM selection requires complete, independent single-request prefill"
            continue
        if p["op"] == "score":
            try:
                req.paper_entries = [
                    model.flashmem_key_cache.get(key) for key in p["chunks"]
                ]
                if any(
                    not set(req.paper_layers).issubset(e["keys"])
                    for e in req.paper_entries
                ):
                    raise ValueError(
                        "Requested layers missing; prepare with layers=all"
                    )
                total = sum(len(e["tokens"]) for e in req.paper_entries)
                if (
                    total + len(req.origin_input_ids)
                    > model.config.max_position_embeddings
                ):
                    raise ValueError(
                        "Assembled scoring positions exceed model position limit"
                    )
                if not set(p.get("mandatory_positions", [])).issubset(range(total)):
                    raise ValueError("mandatory_positions out of range")
            except KeyError:
                req.paper_error = "Chunk cache missing or evicted; prepare chunks again on this worker"
            except ValueError as exc:
                req.paper_error = str(exc)


def rotate(values, rotary, start):
    """Rotate selector keys or queries at their positions in the assembled prompt."""
    if not rotary.is_neox_style or rotary.rotary_dim != values.shape[-1]:
        raise ValueError(
            "FlashMEM scoring requires full-dimension NeoX RoPE"
        )
    from sglang.srt.layers.rotary_embedding.triton_kernels import paper_rope_neox

    return paper_rope_neox(values, rotary.cos_sin_cache, start)


def capture(module, q, k, batch):
    """Called after optional Q/K norm, before the model applies in-place RoPE."""
    if batch.reqs is None or not batch.forward_mode.is_extend():
        return
    for req in batch.reqs:
        p = getattr(req, "flashmem_selection", None)
        if p is None or req.paper_error or module.attn.layer_id not in req.paper_layers:
            continue
        layer = module.attn.layer_id
        if p["op"] == "prepare":
            req.paper_keys[layer] = (
                k.view(-1, module.num_kv_heads, module.head_dim).detach().clone()
            )
        elif p["op"] == "score":
            from sglang.srt.layers.attention.triton_ops.flashmem_score import (
                paper_attention_scores,
            )

            try:
                q = q.view(-1, module.num_heads, module.head_dim)
                # Rotate a temporary copy so the same keys can be retrieved in any order.
                import torch

                keys = torch.cat([entry["keys"][layer] for entry in req.paper_entries])
                rotated_k = rotate(keys, module.rotary_emb, 0)
                rotated_q = rotate(q, module.rotary_emb, keys.shape[0])
                scores, entropy = paper_attention_scores(
                    rotated_q, rotated_k, p.get("backend", "triton")
                )
                req.flashmem_scores.append(
                    (float(entropy.item()), layer, scores.detach())
                )
            except ValueError as exc:
                req.paper_error = str(exc)


def finish(model, batch):
    if batch.reqs is None or not batch.forward_mode.is_extend():
        return
    for req in batch.reqs:
        p = getattr(req, "flashmem_selection", None)
        if p is None:
            continue
        store = model.flashmem_key_cache
        result = dict(op=p["op"], backend=p.get("backend", "triton"))
        try:
            if req.paper_error:
                raise ValueError(req.paper_error)
            if p["op"] == "prepare":
                if set(req.paper_keys) != set(req.paper_layers):
                    raise ValueError("Not every requested layer was captured")
                key = store.key(req.origin_input_ids, req.paper_layers)
                inserted = store.put(key, req.origin_input_ids, req.paper_keys)
                result.update(
                    chunk_id=key,
                    cache_hit=not inserted,
                    token_ids=req.origin_input_ids,
                    layers=req.paper_layers,
                )
            elif p["op"] == "score":
                if len(req.flashmem_scores) != len(req.paper_layers):
                    raise ValueError("Not every requested layer was scored")
                selected = req.flashmem_scores
                if p.get("layers") == "top_entropy":
                    selected = sorted(selected, key=lambda x: (-x[0], x[1]))[
                        : p.get("entropy_top_k", 10)
                    ]
                import torch

                scores = torch.stack([s[2] for s in selected]).mean(0).cpu().tolist()
                lengths = [len(e["tokens"]) for e in req.paper_entries]
                result.update(
                    scores=scores,
                    chunk_lengths=lengths,
                    layers=[s[1] for s in selected],
                    layer_entropies={str(s[1]): s[0] for s in req.flashmem_scores},
                )
                if p.get("return_token_ids", True):
                    result.update(
                        chunk_token_ids=[e["tokens"] for e in req.paper_entries],
                        query_token_ids=req.origin_input_ids,
                    )
                if "rate" in p:
                    result["positions"] = stable_positions(
                        scores, p["rate"], p.get("mandatory_positions", [])
                    )
            else:
                store.clear()
                result["cleared"] = True
        except ValueError as exc:
            result["error"] = str(exc)
        _set_result(req, store, result)
        req.paper_keys = {}
        req.flashmem_scores = []
        req.paper_entries = []
