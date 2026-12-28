import io
import json
import unittest
from contextlib import redirect_stdout
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import Mock, patch

from examples.rag import CORPUS, QUESTIONS_FILE, run
from flashmem import FlashMEM, FlashMEMConfig


class RetrievalTests(unittest.TestCase):
    def test_locomo_retrieves_annotated_turns_in_opposite_orders(self):
        documents = json.loads(CORPUS.read_text(encoding="utf-8"))
        questions = json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))
        self.assertEqual(len(documents), 6)
        self.assertEqual(sum(len(t.splitlines()) for t in documents.values()), 22)
        rag = FlashMEM(documents)
        first, second = (rag.retrieve(q["question"]) for q in questions)
        self.assertEqual(list(first), ["D5:1-D5:4", "D5:5-D5:8"])
        self.assertEqual(list(second), list(reversed(first)))
        self.assertEqual(first, second)
        for q, passages in zip(questions, (first, second)):
            name = next(iter(passages))
            start = int(name.split("-")[0].split(":")[1])
            turn = int(q["evidence"][0].split(":")[1])
            self.assertGreaterEqual(turn, start)
            self.assertIn(q["answer"], documents[name].splitlines()[turn - start])

    def test_reference_answers_stay_out_of_the_prompt(self):
        args = SimpleNamespace(
            corpus=CORPUS,
            question=None,
            mode="chat",
            url="",
            model="test",
            rate=0.3,
            backend="triton",
            selector_device="server",
            selector_model=FlashMEMConfig.selector_model,
            top_k=2,
        )
        sdk = Mock()
        create = sdk.chat.completions.create
        create.return_value.choices = [Mock(message=Mock(content="model response"))]
        example = [
            {
                "question": "What dog does Andrew want?",
                "answer": "REFERENCE_ONLY",
                "evidence": ["EVIDENCE_ONLY"],
            }
        ]
        output = io.StringIO()
        with patch("examples.rag.QUESTIONS_FILE") as questions, redirect_stdout(output):
            questions.read_text.return_value = json.dumps(example)
            run(args, sdk)
        prompt = create.call_args.kwargs["messages"][0]["content"]
        self.assertIn(example[0]["question"], prompt)
        self.assertIn("Andrew:", prompt)
        for marker in ("REFERENCE_ONLY", "EVIDENCE_ONLY"):
            self.assertNotIn(marker, prompt)
            self.assertIn(marker, output.getvalue())

    def test_input_errors_before_network_access(self):
        with self.assertRaises(ValueError):
            FlashMEM({})
        with self.assertRaises(ValueError):
            FlashMEMConfig(recompute_rate=1.1)
        with self.assertRaisesRegex(ValueError, "selector_device"):
            FlashMEMConfig(selector_device="unknown")
        with self.assertRaisesRegex(ValueError, "model ID"):
            FlashMEMConfig(selector_device="cpu", selector_model="")
        rag = FlashMEM({"A": "text"})
        with self.assertRaises(ValueError):
            rag.retrieve("question", top_k=0)
        with self.assertRaisesRegex(ValueError, "save_kv"):
            rag.query("question")


class ReuseTests(unittest.TestCase):
    def setUp(self):
        self.rag = FlashMEM({"A": "alpha", "B": "beta"})
        self.client = self.rag.client = Mock()
        self.client.prepare.side_effect = lambda chunk: "id-" + chunk[0]
        self.client.score.return_value = {
            "positions": [0, 2, 6],
            "chunk_lengths": [5, 5],
        }
        self.client.read.return_value = {
            "text": "answer",
            "meta_info": {"cached_tokens": 10, "recomputation_rate": 0.3},
        }

    def test_reorder_without_new_prefill(self):
        self.rag.save_kv()
        self.rag.save_kv()
        a = self.rag.query("alpha")
        b = self.rag.query("beta")
        self.assertEqual(self.client.prepare.call_count, 2)
        self.assertEqual(self.client.save_kv.call_count, 2)
        self.assertEqual(a.sources, ("A", "B"))
        self.assertEqual(b.sources, ("B", "A"))
        self.assertEqual(b.reused_tokens, 7)
        self.assertEqual(self.client.score.call_args.args[0], ["id-B", "id-A"])
        saved = [call.args[0] for call in self.client.save_kv.call_args_list]
        self.assertEqual(self.client.read.call_args.args[0], saved[::-1])
        self.assertEqual(self.client.read.call_args.args[2], [0, 2, 6])

    def test_partial_hit_and_refresh(self):
        self.rag.save_kv()
        self.client.read.return_value["meta_info"]["cached_tokens"] = 5
        with self.assertRaisesRegex(ValueError, "matched 5 of 10"):
            self.rag.query("question")
        self.rag.save_kv(doc_ids=["B"], refresh=True)
        self.assertEqual(self.client.save_kv.call_count, 3)

    def test_partial_save_can_be_retried(self):
        self.client.save_kv.side_effect = [None, ValueError("worker busy"), None]
        with self.assertRaisesRegex(ValueError, "worker busy"):
            self.rag.save_kv()
        with self.assertRaisesRegex(ValueError, "save_kv"):
            self.rag.query("question")
        self.rag.save_kv()
        self.assertEqual(self.client.save_kv.call_count, 3)

    def test_invalid_positions_do_not_reach_reader(self):
        self.rag.save_kv()
        self.client.score.return_value["positions"] = [10]
        with self.assertRaisesRegex(ValueError, "positions"):
            self.rag.query("question")
        self.client.read.assert_not_called()


@unittest.skipUnless(find_spec("openai"), "Install .[openai] to test the SDK transport")
class OpenAITests(unittest.TestCase):
    def test_completions_round_trip(self):
        import httpx
        from openai import OpenAI

        requests = []
        metadata = [
            {"flashmem_selection": [{"chunk_id": "worker-1"}]},
            {},
            {"flashmem_selection": [{"positions": [1], "chunk_lengths": [4]}]},
            {"cached_tokens": 4, "recomputation_rate": 0.25},
        ]

        def respond(request):
            self.assertEqual(request.url.path, "/v1/completions")
            requests.append(json.loads(request.content))
            choice = {
                "index": 0,
                "text": "sample",
                "finish_reason": "stop",
                "metadata": metadata.pop(0),
            }
            return httpx.Response(
                200,
                json={
                    "id": "request",
                    "object": "text_completion",
                    "created": 0,
                    "model": "local",
                    "choices": [choice],
                },
            )

        with OpenAI(
            base_url="http://test.invalid/v1",
            api_key="EMPTY",
            http_client=httpx.Client(transport=httpx.MockTransport(respond)),
        ) as sdk:
            config = FlashMEMConfig(model="local", recompute_rate=0.25)
            rag = FlashMEM({"A": "text"}, config=config, openai_client=sdk)
            rag.save_kv()
            answer = rag.query("question")
        self.assertEqual(answer.reused_tokens, 3)
        self.assertTrue(
            all(req["model"] == "local" and not req["stream"] for req in requests)
        )
        self.assertEqual(
            [req["max_tokens"] for req in requests], [1, 0, 1, config.max_tokens]
        )
        prepare, save, score, read = (req["fusionrag_params"] for req in requests)
        self.assertEqual(prepare["flashmem_selection"]["op"], "prepare")
        self.assertTrue(save["save_cache"])
        self.assertEqual(score["flashmem_selection"]["chunks"], ["worker-1"])
        self.assertEqual(read["recompute_idx"], [1])
        self.assertEqual(read["prefix_prompt_list"], save["prompt_list"])
        self.assertEqual(requests[-1]["prompt"], "".join(read["prompt_list"]))
