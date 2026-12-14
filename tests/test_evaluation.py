import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from evaluation import evaluate, token_f1
from evaluation.__main__ import TABLE, score
from evaluation.export import export, load_verdicts
from evaluation.metrics import read_jsonl

EXAMPLE = TABLE.parents[1] / "examples" / "qa.jsonl"


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.rows = list(read_jsonl(EXAMPLE))

    def test_normalization_and_repetitions(self):
        self.assertEqual(token_f1(" **Final Answer**: The U.S.A.", "USA"), 1)
        self.assertEqual(token_f1("a red, red bike", "red car"), 0.4)
        self.assertEqual(token_f1("An", ""), 1)
        self.assertEqual(token_f1("", "Friday"), 0)
        self.assertEqual(token_f1("中文", "中文"), 1)

    def test_question_average_and_groups(self):
        metrics = score(EXAMPLE, compare=False)[EXAMPLE.name]
        self.assertEqual(metrics["questions"], 3)
        self.assertAlmostEqual(metrics["token_f1"], 5 / 6)
        self.assertAlmostEqual(metrics["accuracy"], 2 / 3)
        self.assertEqual(metrics["by_type"]["time"]["token_f1"], 0.5)
        self.assertEqual(metrics["by_type"]["fact"]["questions"], 2)

    def test_f1_only(self):
        for row in self.rows:
            del row["correct"]
        metrics = evaluate(self.rows)
        self.assertNotIn("accuracy", metrics)
        self.assertNotIn("accuracy", metrics["by_type"]["time"])

    def test_invalid_inputs(self):
        for invalid in (
            [],
            self.rows * 2,
            [dict(self.rows[0], prediction=None)],
            [dict(self.rows[0], correct="false")],
            [dict(self.rows[0], question_id="")],
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                evaluate(invalid)
        del self.rows[0]["correct"]
        with self.assertRaisesRegex(ValueError, "incomplete judgments"):
            evaluate(self.rows)

    def test_catalog_coverage(self):
        with TABLE.open(encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        counts = {"locomo": 1540, "longmemeval-s": 500, "halumem-medium": 3467}
        names = {
            f"{model}/{benchmark}/{variant}.jsonl"
            for model in ("qwen3-8b", "glm-4.5-air", "kimi-k2.6")
            for benchmark in counts
            for variant in ("flashmem", "flashmem-dagger", "flashmem-double-dagger")
        }
        self.assertEqual(len(rows), len(names))
        self.assertEqual({row["file"] for row in rows}, names)
        for row in rows:
            self.assertEqual(int(row["questions"]), counts[row["file"].split("/")[1]])

    def test_compare_counts_and_identity(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "qwen3-8b/longmemeval-s/flashmem.jsonl"
            path.parent.mkdir(parents=True)
            path.write_text(EXAMPLE.read_text(encoding="utf-8"), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "expected 500"):
                score(path, compare=True)
            rows = [dict(self.rows[0], question_id=str(i)) for i in range(500)]
            path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
            report = score(path, compare=True)[path.name]
            self.assertEqual(
                report["delta_vs_table2_pp"], {"token_f1": 55.59, "accuracy": 38.6}
            )
            rows[0]["reference"] = "a different label"
            path.with_name("flashmem-dagger.jsonl").write_text(
                "\n".join(map(json.dumps, rows)), encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "references differ"):
                score(Path(root), compare=True)


class ExportTests(unittest.TestCase):
    def setUp(self):
        self.row = {
            "episode_id": "c",
            "question_id": "1",
            "question_type": 2,
            "question": "Où ?",
            "reference": "Paris",
            "language": "fr",
            "methods": {
                "a": {"prediction": "Paris", "prompt": "Où ?", "f1": 1},
                "b": {"prediction": "Lyon"},
            },
        }

    def test_export_fields_and_content_key(self):
        data = '{"prediction":"Paris","question":"Où ?","question_type":2,"reference":"Paris"}'
        key = hashlib.sha256(data.encode()).hexdigest()
        rows = export([self.row], "a", {key: True})
        self.assertEqual(
            rows,
            [
                {
                    "episode_id": "c",
                    "question_id": "1",
                    "question_type": 2,
                    "reference": "Paris",
                    "prediction": "Paris",
                    "correct": True,
                }
            ],
        )
        self.assertEqual(evaluate(rows)["token_f1"], 1)
        self.assertNotIn("correct", export([self.row], "a")[0])
        with self.assertRaisesRegex(ValueError, "no matching judgment"):
            export([self.row], "b", {key: True})
        with self.assertRaisesRegex(ValueError, "invalid evaluation record"):
            export([self.row], "missing")

    def test_reject_duplicate_verdicts(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "judgments.jsonl"
            path.write_text('{"judge_key":"k","correct":false}\n' * 2, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate judge_key"):
                load_verdicts(path)
