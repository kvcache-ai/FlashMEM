"""Offline CPU selector checks. Tiny local checkpoints keep tests independent of the Hub."""

import io
import json
import tempfile
import unittest
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

from flashmem import FlashMEM, FlashMEMConfig
from serving.sglang.models.flashmem_selection import stable_positions


@unittest.skipUnless(
    find_spec("torch") and find_spec("transformers"),
    "Install .[cpu] to test CPU selectors",
)
class CPUSelectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import (
            AutoConfig,
            AutoModelForCausalLM,
            PreTrainedTokenizerFast,
        )

        temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        cls.root = Path(temporary.name)
        vocab = {"?": 0, "A": 1, "B": 2, "alpha": 3, "beta": 4, "gamma": 5}
        tokenizer = Tokenizer(WordLevel(vocab, unk_token="?"))
        tokenizer.pre_tokenizer = Whitespace()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(123)
            for kind in ("qwen2", "qwen3"):
                folder = cls.root / kind
                config = AutoConfig.for_model(
                    kind,
                    vocab_size=len(vocab),
                    hidden_size=32,
                    intermediate_size=48,
                    num_hidden_layers=4,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    head_dim=8,
                    max_position_embeddings=32,
                )
                AutoModelForCausalLM.from_config(config).save_pretrained(folder)
                PreTrainedTokenizerFast(tokenizer_object=tokenizer).save_pretrained(
                    folder
                )

    def rag(self, kind="qwen2"):
        config = FlashMEMConfig(
            selector_device="cpu",
            selector_model=str(self.root / kind),
            recompute_rate=0.4,
        )
        return FlashMEM({"A": "alpha gamma", "B": "beta"}, config=config)

    def reference(self, selector, passages, question):
        """Obtain post-RoPE Q/K from ordinary HF forwards at final position offsets."""
        import torch

        model = selector.model
        module = import_module(type(model).__module__)
        rotate = module.apply_rotary_pos_emb
        rotated = []

        def observe(*args, **kwargs):
            q, k = rotate(*args, **kwargs)
            rotated.append((q[0], k[0]))
            return q, k

        parts = []
        offset = 0
        with (
            torch.inference_mode(),
            patch.object(module, "apply_rotary_pos_emb", observe),
        ):
            for text in [*passages, question]:
                ids = selector.encode(text)
                positions = torch.arange(offset, offset + len(ids))[None, :]
                model(
                    input_ids=torch.tensor([ids]),
                    position_ids=positions,
                    use_cache=False,
                )
                parts.append(rotated[:])
                rotated.clear()
                offset += len(ids)
            scores = []
            for idx in (2, 3):
                q = parts[-1][idx][0]
                k = torch.cat([piece[idx][1] for piece in parts[:-1]], dim=1)
                k = k.repeat_interleave(2, dim=0)
                logits = q @ k.transpose(1, 2) / q.size(-1) ** 0.5
                scores.append(logits.softmax(-1).mean((0, 1)))
            return torch.stack(scores).mean(0)

    @patch("serving.client.urlopen", side_effect=AssertionError("unexpected network"))
    def test_cpu_only_selection_and_reordered_cache(self, _urlopen):
        import torch

        for kind in ("qwen2", "qwen3"):
            with self.subTest(kind=kind):
                rag = self.rag(kind)
                selector = rag.client._local_selector
                self.assertTrue(
                    all(p.device.type == "cpu" for p in selector.model.parameters())
                )
                with patch.object(
                    selector, "_capture", wraps=selector._capture
                ) as capture:
                    first = rag.select("alpha")
                    question = "beta " * 19  # More than one query block.
                    second = rag.select(question)
                    again = rag.select("alpha")
                self.assertEqual(
                    [c.args[1] for c in capture.call_args_list],
                    ["k", "k", "q", "q", "q"],
                )
                self.assertEqual(first, again)
                self.assertEqual(first["chunk_lengths"], [3, 2])
                self.assertEqual(second["chunk_lengths"], [2, 3])
                self.assertEqual(second["cache_entries"], 2)
                self.assertEqual(second["cache_device"], "cpu")
                self.assertEqual(second["backend"], "torch")
                self.assertEqual(second["layers"], [2, 3])
                reference = self.reference(
                    selector, rag.retrieve(question).values(), question
                )
                torch.testing.assert_close(torch.tensor(second["scores"]), reference)
                self.assertEqual(
                    second["positions"], stable_positions(reference.tolist(), 0.4)
                )
                self.assertAlmostEqual(sum(second["scores"]), 1, places=6)
                json.dumps(second, allow_nan=False)

    def test_budget_and_context_limit(self):
        client = self.rag().client
        self.assertEqual(client.select(["A B"], "alpha", 0)["positions"], [])
        self.assertEqual(client.select(["A B"], "alpha", 1)["positions"], [0, 1])
        with self.assertRaisesRegex(ValueError, "context window"):
            client.select(["A B"], "alpha " * 31)

    @patch("serving.client.urlopen")
    def test_token_mismatch_stops_before_reader_prefill(self, urlopen):
        urlopen.return_value = io.BytesIO(b'{"tokens":[1,3,4]}')
        with self.assertRaisesRegex(ValueError, "token IDs differ"):
            self.rag().save_kv()
        urlopen.assert_called_once()
        self.assertTrue(urlopen.call_args.args[0].full_url.endswith("/v1/tokenize"))

    @patch("serving.client.urlopen")
    def test_only_reader_uses_sglang(self, urlopen):
        urlopen.side_effect = [
            io.BytesIO(b'{"tokens":[1,3,5]}'),
            io.BytesIO(b"{}"),
            io.BytesIO(b'{"tokens":[2,4]}'),
            io.BytesIO(b"{}"),
            io.BytesIO(b'{"tokens":[0,4,0]}'),
            io.BytesIO(
                b'{"text":"answer","meta_info":{"cached_tokens":5,"recomputation_rate":0.4}}'
            ),
        ]
        rag = self.rag()
        rag.save_kv()
        expected = rag.select("beta")
        answer = rag.query("beta")
        self.assertEqual(answer.reused_tokens, 3)
        reqs = [call.args[0] for call in urlopen.call_args_list]
        self.assertEqual(
            [req.full_url.removeprefix(rag.config.server_url) for req in reqs],
            ["/v1/tokenize", "/generate"] * 3,
        )
        payloads = [json.loads(req.data) for req in reqs]
        self.assertTrue(
            all(
                "flashmem_selection" not in data.get("fusionrag_params", {})
                for data in payloads
            )
        )
        self.assertEqual(payloads[0]["prompt"], payloads[1]["text"])
        self.assertEqual(payloads[-2]["prompt"], "Question: beta\nAnswer:")
        self.assertEqual(payloads[-1]["input_ids"], [2, 4, 1, 3, 5, 0, 4, 0])
        self.assertEqual(
            payloads[-1]["fusionrag_params"]["recompute_idx"], expected["positions"]
        )

    @unittest.skipUnless(find_spec("openai"), "Install .[openai] to test the SDK")
    def test_cpu_selector_with_openai_sdk(self):
        import httpx
        from openai import OpenAI

        paths = []

        def respond(request):
            paths.append(request.url.path)
            body = json.loads(request.content)
            if request.url.path == "/v1/tokenize":
                self.assertEqual(
                    body,
                    {
                        "model": "flashmem",
                        "prompt": "A\nalpha gamma\n\n",
                        "add_special_tokens": True,
                    },
                )
                return httpx.Response(200, json={"tokens": [1, 3, 5]})
            params = body["fusionrag_params"]
            self.assertNotIn("flashmem_selection", params)
            if not params["save_cache"]:
                self.assertEqual(len(params["recompute_idx"]), 1)
            return httpx.Response(
                200,
                json={
                    "id": "response",
                    "object": "text_completion",
                    "created": 0,
                    "model": "flashmem",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "text": "ok",
                            "metadata": {
                                "cached_tokens": 3,
                                "recomputation_rate": 1 / 3,
                            },
                        }
                    ],
                },
            )

        with OpenAI(
            base_url="http://test.invalid/v1",
            api_key="EMPTY",
            http_client=httpx.Client(transport=httpx.MockTransport(respond)),
        ) as sdk:
            rag = self.rag()
            rag.client.openai = sdk
            rag.save_kv(["A"])
            self.assertEqual(rag.query("alpha", top_k=1).reused_tokens, 2)
        self.assertEqual(paths, ["/v1/tokenize", "/v1/completions", "/v1/completions"])
