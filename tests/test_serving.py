import io
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from serving import Client, Reader
from serving.sglang.models.flashmem_selection import (
    FlashMemKeyCache,
    begin,
    finish,
    selected_layers,
    stable_positions,
)


class SelectorTests(unittest.TestCase):
    def test_budget_and_ties(self):
        self.assertEqual(selected_layers(24, "last_half"), list(range(12, 24)))
        self.assertEqual(stable_positions([1, 1, 1, 1], 0.5, [3]), [0, 3])
        self.assertEqual(stable_positions([0.2, 0.5, 0.3], 0.7), [1, 2])
        self.assertEqual(stable_positions([0, 1], 0), [])
        self.assertEqual(stable_positions([0, 1], 1), [0, 1])
        with self.assertRaises(ValueError):
            stable_positions([0], 0.5, [1])

    def test_worker_local_cache(self):
        store = FlashMemKeyCache(max_bytes=8)
        other = FlashMemKeyCache(max_bytes=8)
        self.assertNotEqual(store.key([1], [2]), other.key([1], [2]))
        tensor = SimpleNamespace(numel=lambda: 2, element_size=lambda: 2, device="cpu")
        for key in "ab":
            self.assertTrue(store.put(key, [1], {0: tensor}))
        store.get("a")
        self.assertFalse(store.put("a", [1], {0: tensor}))
        store.put("c", [1], {0: tensor})
        self.assertEqual(list(store.entries), ["a", "c"])
        self.assertEqual(store.bytes, 8)
        with self.assertRaises(ValueError):
            store.put("d", [1], dict.fromkeys(range(3), tensor))
        self.assertEqual(list(store.entries), ["a", "c"])
        store.clear()
        self.assertEqual(store.bytes, 0)

    def test_missing_document_is_reported_in_metadata(self):
        model = SimpleNamespace(config=SimpleNamespace(num_hidden_layers=2))
        req = SimpleNamespace(
            flashmem_selection={"op": "score", "chunks": ["expired"]},
            origin_input_ids=[1],
            customized_info=None,
        )
        batch = SimpleNamespace(
            reqs=[req],
            forward_mode=SimpleNamespace(is_extend=lambda: True),
            batch_size=1,
            extend_prefix_lens_cpu=[0],
            extend_seq_lens_cpu=[1],
        )
        begin(model, batch)
        finish(model, batch)
        self.assertIn("evicted", req.customized_info["flashmem_selection"][0]["error"])


class ReaderTests(unittest.TestCase):
    @patch("serving.reader.Client")
    def test_read_uses_external_order_without_retrieval(self, client_cls):
        client = client_cls.return_value
        client.prepare.side_effect = ["key-a", "key-b"]
        client.score.return_value = {"chunk_lengths": [3, 1], "positions": [2]}
        client.read.return_value = {
            "text": "ok",
            "meta_info": {"cached_tokens": 4, "recomputation_rate": 0.25},
        }
        reader = Reader({"A": "alpha", "B": "beta"})
        reader.save_kv()
        answer = reader.read("alpha", ["B", "A"])
        self.assertEqual(answer.sources, ("B", "A"))
        self.assertEqual(client.score.call_args.args[0], ["key-b", "key-a"])
        self.assertEqual(client.read.call_args.args[0], ["B\nbeta\n\n", "A\nalpha\n\n"])
        self.assertEqual(answer.reused_tokens, 3)


class ClientTests(unittest.TestCase):
    @patch("serving.client.urlopen")
    def test_selection_and_reuse_requests(self, urlopen):
        def result(data):
            return io.BytesIO(
                json.dumps({"meta_info": {"flashmem_selection": [data]}}).encode()
            )

        urlopen.side_effect = [
            result({"chunk_id": "x"}),
            result({"chunk_id": "y"}),
            result({"positions": [1, 3]}),
            io.BytesIO(b"{}"),
            io.BytesIO(b"{}"),
            io.BytesIO(b'{"text":"Thursday"}'),
        ]
        client = Client("http://localhost:30014/")
        docs = ["a\n", "b\n"]
        selected = client.select(docs, "query")
        self.assertEqual(
            client.reuse(docs, "query", selected["positions"])["text"], "Thursday"
        )
        requests = [call.args[0] for call in urlopen.call_args_list]
        self.assertTrue(
            all(req.full_url == "http://localhost:30014/generate" for req in requests)
        )
        data = [json.loads(req.data) for req in requests]
        self.assertEqual(
            [item["text"] for item in data], [*docs, "query", *docs, "a\nb\nquery"]
        )
        self.assertEqual(
            data[2]["fusionrag_params"]["flashmem_selection"]["chunks"], ["x", "y"]
        )
        self.assertTrue(data[3]["fusionrag_params"]["save_cache"])
        self.assertEqual(data[4]["sampling_params"]["max_new_tokens"], 0)
        self.assertEqual(data[5]["fusionrag_params"]["recompute_idx"], [1, 3])
        self.assertEqual(data[5]["fusionrag_params"]["prefix_prompt_list"], docs)

    @patch("serving.client.urlopen")
    def test_protocol_errors(self, urlopen):
        client = Client("http://localhost:30014")
        urlopen.return_value = io.BytesIO(
            b'{"meta_info":{"flashmem_selection":[{"error":"cache miss"}]}}'
        )
        with self.assertRaisesRegex(ValueError, "cache miss"):
            client.select(["a"], "query")
        urlopen.return_value = io.BytesIO(b'{"text":"ordinary generation"}')
        with self.assertRaisesRegex(ValueError, "selector metadata"):
            client.select(["a"], "query")
