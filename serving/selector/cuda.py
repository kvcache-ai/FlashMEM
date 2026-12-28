"""Batch selector layers on CUDA and reuse query graphs by sequence length."""

import torch

from .model import SelectorModel


class CUDASelector(SelectorModel):
    backend = "triton"
    layer_batch_size = 4

    def __init__(self, model: str):
        from sglang.srt.layers.attention.triton_ops.flashmem_score import (
            layer_attention_scores,
        )

        super().__init__(model, device="cuda", dtype=torch.bfloat16)
        self._score_layers = layer_attention_scores
        self._graphs = {}

    def _query(self, tokens):
        length = tokens.size(1)
        if not 4 <= length <= 48:
            return super()._query(tokens)
        # Capture on first use of each length. Reuse only the graph, never the
        # previous question's values. No padding is needed.
        if length not in self._graphs:
            stream = torch.cuda.Stream(device=tokens.device)
            current = torch.cuda.current_stream(tokens.device)
            stream.wait_stream(current)
            with torch.cuda.stream(stream):
                static = torch.zeros_like(tokens)
                self._capture(static, "q")
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    output = self._capture(static, "q")
            current.wait_stream(stream)
            self._graphs[length] = graph, static, output
        graph, static, output = self._graphs[length]
        static.copy_(tokens)
        graph.replay()
        return output
