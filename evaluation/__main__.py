"""Evaluate a single prediction file or a directory of FlashMEM runs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from .metrics import evaluate, read_jsonl

TABLE = Path(__file__).resolve().parents[1] / "results" / "table2.csv"


def compare_table(path: Path, metrics: dict) -> dict:
    name = "/".join(path.parts[-3:])
    with TABLE.open(encoding="utf-8", newline="") as stream:
        runs = {row["file"]: row for row in csv.DictReader(stream)}
    if name not in runs:
        raise ValueError(
            f"{path}: expected a model/benchmark/variant.jsonl path from Table 2"
        )
    run = runs[name]
    if metrics["questions"] != int(run["questions"]):
        raise ValueError(
            f"{path}: expected {run['questions']} questions, got {metrics['questions']}"
        )
    # Published scores have two decimal places. Keep measured scores at full precision.
    return {
        key: round(100 * metrics[key] - float(run[key]), 6)
        for key in ("token_f1", "accuracy")
        if key in metrics
    }


def score(path: Path, compare: bool) -> dict:
    files = sorted(path.rglob("*.jsonl")) if path.is_dir() else [path]
    if not files:
        raise ValueError(f"no .jsonl predictions under {path}")
    results = {}
    references = {}
    for file in files:
        rows = list(read_jsonl(file))
        metrics = evaluate(rows)
        if compare:
            metrics["delta_vs_table2_pp"] = compare_table(file, metrics)
            labels = {(r["episode_id"], r["question_id"]): r["reference"] for r in rows}
            if references.setdefault(file.parent.name, labels) != labels:
                raise ValueError(
                    f"{file}: question IDs or references differ across runs"
                )
        key = file.relative_to(path).as_posix() if path.is_dir() else file.name
        results[key] = metrics
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument(
        "--compare",
        action="store_true",
        help="check sample counts and report differences from Table 2",
    )
    parser.add_argument(
        "--output", type=Path, help="save the JSON report to a new file"
    )
    args = parser.parse_args()
    try:
        report = json.dumps(
            score(args.path, args.compare), indent=2, ensure_ascii=False
        )
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x", encoding="utf-8") as stream:
                print(report, file=stream)
        print(report)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
