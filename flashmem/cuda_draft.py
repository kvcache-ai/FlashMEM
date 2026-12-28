"""Single-request Qwen2.5 draft with a layer-major bank of document keys."""

from __future__ import annotations

import hashlib
from contextlib import ExitStack
from threading import Lock

import torch
from transformers import AutoConfig, AutoModel, AutoTokenizer

from .cpu_draft import _rotate


class CUDADraft:
    """Score on the current GPU. One client owns one set of graph buffers."""

    def __init__(self, model: str):
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise ValueError("The CUDA draft needs a BF16-capable NVIDIA GPU")
        from sglang.srt.layers.attention.triton_ops.flashmem_score import (
            layer_attention_scores,
        )

        config = AutoConfig.from_pretrained(model)
        if (
            config.model_type != "qwen2"
            or config.num_hidden_layers != 24
            or config.num_attention_heads != 14
            or config.num_key_value_heads != 2
            or config.hidden_size != 896
        ):
            raise ValueError("Use a Qwen2.5-0.5B checkpoint for the CUDA draft")
        self._score_layers = layer_attention_scores
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        self.model = (
            AutoModel.from_pretrained(model, config=config, dtype=torch.bfloat16)
            .cuda()
            .eval()
        )
        self.layers = list(range(12, 24))
        self._ranges: dict[str, range] = {}
        self._bank = None
        self._pending = []
        self._tokens = 0
        self._graphs = {}
        self._lock = Lock()

    def encode(self, text):
        ids = self.tokenizer.encode(text, add_special_tokens=True)
        if not ids or len(ids) > self.model.config.max_position_embeddings:
            raise ValueError("Input must be nonempty and fit the draft context window")
        return ids

    def _capture(self, ids, kind):
        # Qwen2.5 projects Q and K before applying RoPE. Collect only one
        # projection, in layer order, without keeping hidden states alive.
        outputs = []

        def save(_module, _args, output):
            outputs.append(output.reshape(ids.shape[1], -1, 64).clone())

        with ExitStack() as hooks:
            for index in self.layers:
                attn = self.model.layers[index].self_attn
                hooks.enter_context(getattr(attn, kind).register_forward_hook(save))
            self.model(
                input_ids=ids, attention_mask={"full_attention": None}, use_cache=False
            )
        return torch.stack(outputs)

    @torch.inference_mode()
    def prepare(self, chunk):
        key = hashlib.sha256(chunk.encode("utf-8")).hexdigest()
        with self._lock:
            if key not in self._ranges:
                ids = torch.tensor([self.encode(chunk)], device=self.model.device)
                self._pending.append(self._capture(ids, "k_proj"))
                self._ranges[key] = range(self._tokens, self._tokens + ids.shape[1])
                self._tokens += ids.shape[1]
        return key

    def _query(self, ids):
        length = len(ids)
        tokens = torch.tensor([ids], device=self.model.device)
        if not 4 <= length <= 48:
            return self._capture(tokens, "q_proj")
        # Capture on first use of each length. Reuse only the graph, never the
        # previous question's values. No padding is needed.
        if length not in self._graphs:
            stream = torch.cuda.Stream(device=tokens.device)
            current = torch.cuda.current_stream(tokens.device)
            stream.wait_stream(current)
            with torch.cuda.stream(stream):
                static = torch.zeros_like(tokens)
                self._capture(static, "q_proj")
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    output = self._capture(static, "q_proj")
            current.wait_stream(stream)
            self._graphs[length] = graph, static, output
        graph, static, output = self._graphs[length]
        static.copy_(tokens)
        graph.replay()
        return output

    @torch.inference_mode()
    def score(self, chunk_ids, query, rate):
        if not chunk_ids or not 0 <= rate <= 1:
            raise ValueError("Provide saved chunks and a rate in [0, 1]")
        with self._lock:
            docs = [self._ranges[key] for key in chunk_ids]
            total = sum(map(len, docs))
            ids = self.encode(query)
            if total + len(ids) > self.model.config.max_position_embeddings:
                raise ValueError("Documents and query exceed the draft context window")
            # Pack once per corpus update, not once per document or request.
            if self._pending:
                banks = [] if self._bank is None else [self._bank]
                self._bank = torch.cat(banks + self._pending, dim=1)
                self._pending.clear()

            q = self._query(ids).float()
            index = torch.tensor([i for doc in docs for i in doc], device=q.device)
            positions = torch.arange(total + len(ids), device=q.device)[None, :]
            cos, sin = self.model.rotary_emb(q, positions)
            cos, sin = cos[0, :, None, :], sin[0, :, None, :]
            q = _rotate(q, cos[total:], sin[total:])
            scores, entropies = [], []
            for start in range(0, len(self.layers), 4):
                keys = self._bank[start : start + 4].index_select(1, index).float()
                k = _rotate(keys, cos[:total], sin[:total])
                values, entropy = self._score_layers(q[start : start + 4], k)
                scores.append(values)
                entropies.append(entropy)
            scores = torch.cat(scores).mean(0)
            ranked = scores.argsort(descending=True, stable=True)
            return {
                "op": "score",
                "backend": "triton",
                "cache_device": "cuda",
                "cache_entries": len(self._ranges),
                "cache_bytes": self._bank.numel() * self._bank.element_size(),
                "chunk_lengths": list(map(len, docs)),
                "layers": self.layers,
                "layer_entropies": dict(
                    zip(map(str, self.layers), torch.cat(entropies).tolist())
                ),
                "scores": scores.tolist(),
                "positions": ranked[: int(rate * total)].sort().values.tolist(),
            }
