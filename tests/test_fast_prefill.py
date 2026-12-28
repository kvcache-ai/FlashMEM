"""CPU checks for prefill layout, fallbacks and the CUDA client's wire format."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from flashmem import FlashMEM, FlashMEMConfig
from serving.sglang.models.flashmem_prefill import make_plan, plan_positions


def request(size=1000, prefix=990, redo=()):
    return SimpleNamespace(
        all_compute_idx=[*redo, *range(prefix, size)],
        recompute_idx=list(redo),
        fill_ids=range(size),
        prefix_indices=range(prefix),
        fusionrag_rope=True,
        hit_chunk_values=[True],
        prefix_prompt_list=["one"],
        host_hit_length_fusionrag=prefix,
        is_kv_gen=False,
        return_hidden_states=False,
        use_preprocess_cache=False,
        fusionrag_selection=None,
        flashmem_selection=None,
    )


def plan(req):
    return plan_positions(req, len(req.all_compute_idx))


class LayoutTests(unittest.TestCase):
    def test_exact_suffix_boundary(self):
        for start in (519, 520, 521):
            req = request(redo=[0, 50, *range(start, 990)])
            p = plan(req)
            self.assertEqual((p.size, p.split), (1000, 2))
            self.assertEqual(p.last_rows, 480 if start <= 520 else 0)
        self.assertEqual(plan(request(redo=[0, 160])).split, 2)

    def test_dense_and_suffix_only(self):
        self.assertEqual(plan(request(prefix=0)).last_rows, 480)
        self.assertEqual(plan(request(size=480, prefix=0)).last_rows, 0)
        self.assertEqual(plan(request(redo=range(900, 990))).split, 0)
        self.assertEqual(plan(request(redo=range(990))).split, 0)

    def test_dispatch_is_limited_to_single_request_bf16_generation(self):
        req = request(redo=[0, 77])
        torch = Mock(__version__="2.9.1")
        torch.cuda.get_device_capability.return_value = (8, 9)
        torch.backends.cuda.is_flash_attention_available.return_value = True
        layer = SimpleNamespace(num_heads=32, num_kv_heads=8, head_dim=128, tp_size=1)
        model = SimpleNamespace(
            start_layer=0,
            end_layer=36,
            layers_to_capture=[],
            config=SimpleNamespace(intermediate_size=12288),
            layers=[SimpleNamespace(self_attn=layer)],
            embed_tokens=SimpleNamespace(weight=SimpleNamespace(dtype=torch.bfloat16)),
        )
        positions = Mock(ndim=1, is_cuda=True)
        positions.__len__ = Mock(return_value=len(req.all_compute_idx))
        batch = SimpleNamespace(
            batch_size=1,
            reqs=[req],
            is_prefill_only=False,
            return_logprob=False,
            capture_hidden_mode=SimpleNamespace(need_capture=lambda: False),
            padded_static_len=-1,
            spec_info=None,
            positions=positions,
            out_cache_loc=req.all_compute_idx,
            token_to_kv_pool=SimpleNamespace(dtype=torch.bfloat16),
        )
        with patch.dict("sys.modules", torch=torch):
            self.assertEqual(make_plan(model, batch), plan(req))
            for obj, field, value in (
                (batch, "return_logprob", True),
                (batch, "batch_size", 2),
                (batch, "is_prefill_only", True),
                (batch, "padded_static_len", 1000),
                (batch, "spec_info", object()),
                (model, "layers_to_capture", [2]),
                (layer, "tp_size", 2),
                (layer, "head_dim", 64),
                (model, "end_layer", 35),
                (batch.token_to_kv_pool, "dtype", torch.float16),
            ):
                with self.subTest(field=field), patch.object(obj, field, value):
                    self.assertIsNone(make_plan(model, batch))
            torch.cuda.get_device_capability.return_value = (9, 0)
            self.assertIsNone(make_plan(model, batch))

    def test_invalid_or_unsupported_requests(self):
        for field, value in (
            ("fusionrag_rope", False),
            ("hit_chunk_values", []),
            ("host_hit_length_fusionrag", 989),
            ("prefix_prompt_list", ["one", "missing"]),
            ("is_kv_gen", True),
            ("return_hidden_states", True),
            ("flashmem_selection", {}),
            ("fusionrag_selection", {}),
            ("use_preprocess_cache", True),
        ):
            with self.subTest(field=field):
                req = request(redo=[3, 20])
                setattr(req, field, value)
                self.assertIsNone(plan(req))
        for redo in ([], [-1], [7, 3], [1, 1], [990]):
            self.assertIsNone(plan(request(redo=redo)))
        req = request(redo=[10])
        self.assertIsNone(plan_positions(req, len(req.all_compute_idx) + 1))
        req.all_compute_idx[-2] -= 1
        self.assertIsNone(plan(req))


class CUDADraftClientTests(unittest.TestCase):
    def test_local_draft_is_lazy_and_checks_settings(self):
        rag = FlashMEM({"A": "alpha"}, config=FlashMEMConfig(draft_device="cuda"))
        self.assertEqual(list(rag.retrieve("alpha", 1)), ["A"])
        with self.assertRaisesRegex(ValueError, "Triton"):
            FlashMEMConfig(draft_device="cuda", backend="torch")

    def test_verified_ids_follow_retrieval_order(self):
        rag = FlashMEM(
            {"A": "alpha", "B": "beta"},
            config=FlashMEMConfig(draft_device="cuda", recompute_rate=0.4),
        )
        client = rag.client
        draft = client._draft = Mock()
        draft.prepare.side_effect = ["a", "b"]
        draft.encode.side_effect = [[1, 2], [3, 4, 5]]
        draft.score.return_value = {"chunk_lengths": [3, 2], "positions": [1, 4]}
        client._post = Mock(
            side_effect=[
                {"tokens": [1, 2]},
                {},
                {"tokens": [3, 4, 5]},
                {},
                {"tokens": [6, 7]},
                {
                    "text": "ok",
                    "meta_info": {"cached_tokens": 5, "recomputation_rate": 0.4},
                },
            ]
        )
        rag.save_kv()
        self.assertEqual(rag.query("test", doc_ids=["B", "A"]).reused_tokens, 3)
        draft.score.assert_called_once_with(["b", "a"], "test", 0.4)
        tokenize, generate = client._post.call_args_list[-2:]
        self.assertEqual(tokenize.args[1]["prompt"], "Question: test\nAnswer:")
        payload = generate.args[1]
        self.assertNotIn("text", payload)
        self.assertEqual(payload["input_ids"], [3, 4, 5, 1, 2, 6, 7])
        self.assertEqual(payload["fusionrag_params"]["recompute_idx"], [1, 4])

    def test_reader_mismatch_stops_before_saving(self):
        rag = FlashMEM({"A": "alpha"}, config=FlashMEMConfig(draft_device="cuda"))
        rag.client._draft = Mock()
        rag.client._draft.encode.return_value = [1]
        rag.client._post = Mock(return_value={"tokens": [2]})
        with self.assertRaisesRegex(ValueError, "token IDs differ"):
            rag.save_kv()
        self.assertEqual(rag.client._post.call_count, 1)
        self.assertFalse(rag.client._reader_ids)
