"""Prefill layout, causal attention and the local selector client's wire format."""

import unittest
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import Mock, patch

from flashmem import FlashMEM, FlashMEMConfig
from serving.sglang.models.flashmem_prefill import (
    PrefillPlan,
    make_plan,
    ordered_kv,
)


def generation(size=13, prefix=10, redo=(0, 2, 8, 9), layers=7):
    query = sorted(set(redo).union(range(prefix, size)))
    req = SimpleNamespace(
        all_compute_idx=query,
        recompute_idx=list(redo),
        fill_ids=range(size),
        prefix_indices=range(prefix),
        fusionrag_rope=True,
        hit_chunk_values=[True],
        prefix_prompt_list=["document"],
        host_hit_length_fusionrag=prefix,
        is_kv_gen=False,
        return_hidden_states=False,
        use_preprocess_cache=False,
        fusionrag_selection=None,
        flashmem_selection=None,
    )
    batch = SimpleNamespace(
        reqs=[req],
        batch_size=1,
        is_prefill_only=False,
        return_logprob=False,
        capture_hidden_mode=SimpleNamespace(need_capture=lambda: False),
        padded_static_len=-1,
        spec_info=None,
        positions=query,
        out_cache_loc=query,
    )
    reader = SimpleNamespace(
        model=SimpleNamespace(end_layer=layers, layers_to_capture=[]),
        pp_group=SimpleNamespace(world_size=1),
        quant_config=None,
        capture_aux_hidden_states=False,
    )
    return reader, batch


class LayoutTests(unittest.TestCase):
    def test_contiguous_tail_includes_adjacent_recomputed_tokens(self):
        self.assertEqual(make_plan(*generation()), PrefillPlan(13, 2, 6))
        self.assertEqual(make_plan(*generation(redo=(0, 2))).split, 2)
        self.assertEqual(make_plan(*generation(redo=(8, 9))).split, 0)
        self.assertEqual(make_plan(*generation(redo=())).split, 0)
        self.assertEqual(make_plan(*generation(1, 0, (), 2)), PrefillPlan(1, 0, 1))

    def test_keep_all_rows_when_other_outputs_are_needed(self):
        reader, batch = generation()
        req = batch.reqs[0]
        for obj, field, value in (
            (batch, "batch_size", 2),
            (batch, "return_logprob", True),
            (batch, "is_prefill_only", True),
            (batch, "spec_info", object()),
            (batch, "padded_static_len", 128),
            (reader.model, "layers_to_capture", [1]),
            (req, "return_hidden_states", True),
            (req, "is_kv_gen", True),
            (req, "fusionrag_selection", {}),
            (req, "flashmem_selection", {}),
            (req, "use_preprocess_cache", True),
            (req, "prefix_prompt_list", ["document", "missing"]),
            (req, "host_hit_length_fusionrag", 8),
            (req, "fusionrag_rope", False),
        ):
            with self.subTest(field=field), patch.object(obj, field, value):
                self.assertIsNone(make_plan(reader, batch))
        for redo in ((3, 1), (1, 1), (-1,), (10,)):
            self.assertIsNone(make_plan(*generation(redo=redo)))


@unittest.skipUnless(find_spec("torch"), "Install .[cpu] for tensor checks")
class AttentionTests(unittest.TestCase):
    def test_cache_views_and_gathers_in_prompt_order(self):
        import torch

        pool = torch.arange(2 * 6 * 2 * 8).view(2, 6, 2, 8)
        for slots in ([1, 2, 3], [4, 1, 5]):
            batch = SimpleNamespace(
                flashmem_plan=PrefillPlan(3, 1, 4),
                token_to_kv_pool=SimpleNamespace(get_kv_buffer=lambda _: pool),
                fetch_mha_one_shot_kv_indices=lambda slots=slots: torch.tensor(slots),
            )
            k, v = ordered_kv(batch, 0, pool[0, :2], pool[1, :2])
            torch.testing.assert_close(k, pool[0, slots].flatten(1))
            torch.testing.assert_close(v, pool[1, slots].flatten(1))
            self.assertEqual(k.data_ptr() == pool[0, 1].data_ptr(), slots[0] == 1)
            indptr = torch.tensor([0, 2])
            self.assertEqual(
                batch.flashmem_plan.scattered_indptr(indptr).tolist(), [0, 1]
            )
            self.assertEqual(indptr.tolist(), [0, 2])

    def test_rectangular_suffix_and_last_row_against_absolute_mask(self):
        import torch

        from serving.sglang.layers.attention.triton_ops import flashmem_prefill

        plan = make_plan(*generation())
        for heads, kv_heads, dim in ((4, 2, 16), (3, 3, 8)):
            q = torch.randn(7, heads, dim)
            k, v = torch.randn(2, plan.size, kv_heads, dim)
            layer = SimpleNamespace(tp_q_head_num=heads, qk_head_dim=dim, scaling=0.17)
            for layer.layer_id, rows in ((0, 5), (plan.final_layer, 1)):
                keys = k.repeat_interleave(heads // kv_heads, dim=1)
                values = v.repeat_interleave(heads // kv_heads, dim=1)
                logits = torch.einsum("mhd,nhd->hmn", q[-rows:], keys) * layer.scaling
                mask = torch.ones(rows, plan.size).tril(plan.size - rows).bool()
                weights = logits.masked_fill(~mask, -torch.inf).softmax(-1)
                reference = torch.einsum("hmn,nhd->mhd", weights, values)
                with patch.object(
                    flashmem_prefill, "can_use_flash_attention", return_value=True
                ):
                    actual = flashmem_prefill.flash_suffix(
                        plan, layer, q.flatten(1), k, v
                    )
                torch.testing.assert_close(actual, reference.flatten(1))
                self.assertIsNone(
                    flashmem_prefill.flash_suffix(plan, layer, q.flatten(1), k, v)
                )


class CUDASelectorClientTests(unittest.TestCase):
    def test_local_selector_is_lazy_and_checks_settings(self):
        rag = FlashMEM({"A": "alpha"}, config=FlashMEMConfig(selector_device="cuda"))
        self.assertEqual(list(rag.retrieve("alpha", 1)), ["A"])
        with self.assertRaisesRegex(ValueError, "Triton"):
            FlashMEMConfig(selector_device="cuda", backend="torch")

    @unittest.skipUnless(
        find_spec("torch") and find_spec("transformers"),
        "Install .[cpu] to import the CUDA selector",
    )
    def test_cuda_selector_loaded_once_on_first_use(self):
        rag = FlashMEM(
            {"A": "alpha"},
            config=FlashMEMConfig(selector_device="cuda", selector_model="local-qwen"),
        )
        with patch("serving.selector.cuda.CUDASelector") as factory:
            rag.retrieve("alpha")
            factory.assert_not_called()
            rag.select("alpha")
            rag.select("again")
            factory.assert_called_once_with("local-qwen")
            self.assertEqual(factory.return_value.score.call_count, 2)

    def test_verified_ids_follow_retrieval_order(self):
        rag = FlashMEM(
            {"A": "alpha", "B": "beta"},
            config=FlashMEMConfig(selector_device="cuda", recompute_rate=0.4),
        )
        client = rag.client
        selector = client._local_selector = Mock()
        selector.prepare.side_effect = ["a", "b"]
        selector.encode.side_effect = [[1, 2], [3, 4, 5]]
        selector.score.return_value = {"chunk_lengths": [3, 2], "positions": [1, 4]}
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
        selector.score.assert_called_once_with(["b", "a"], "test", 0.4)
        tokenize, generate = client._post.call_args_list[-2:]
        self.assertEqual(tokenize.args[1]["prompt"], "Question: test\nAnswer:")
        payload = generate.args[1]
        self.assertNotIn("text", payload)
        self.assertEqual(payload["input_ids"], [3, 4, 5, 1, 2, 6, 7])
        self.assertEqual(payload["fusionrag_params"]["recompute_idx"], [1, 4])

    def test_reader_mismatch_stops_before_saving(self):
        rag = FlashMEM({"A": "alpha"}, config=FlashMEMConfig(selector_device="cuda"))
        rag.client._local_selector = Mock()
        rag.client._local_selector.encode.return_value = [1]
        rag.client._post = Mock(return_value={"tokens": [2]})
        with self.assertRaisesRegex(ValueError, "token IDs differ"):
            rag.save_kv()
        self.assertEqual(rag.client._post.call_count, 1)
        self.assertFalse(rag.client._reader_ids)
