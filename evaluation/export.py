"""Export one method from evaluation-rows.json to a portable prediction file."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from .metrics import read_jsonl, validate


def judge_key(row: dict, prediction: str) -> str:
    """Match the content key used in judgments.jsonl, including the original type."""
    payload = {
        "question": row["question"],
        "reference": row["reference"],
        "prediction": prediction,
        "question_type": row["question_type"],
    }
    data = json.dumps(
        payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    )
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def load_verdicts(path: Path) -> dict[str, bool]:
    verdicts = {}
    for row in read_jsonl(path):
        key = row.get("judge_key")
        if not isinstance(key, str) or not key or key in verdicts:
            raise ValueError("missing or duplicate judge_key")
        if not isinstance(row.get("correct"), bool):
            raise ValueError("correct must be a JSON boolean")
        verdicts[key] = row["correct"]
    return verdicts


def export(rows: list[dict], method: str, verdicts: dict | None = None) -> list[dict]:
    """Convert one method's predictions and optional verdicts to evaluation records."""
    output = []
    for i, row in enumerate(rows, 1):
        try:
            prediction = row["methods"][method]["prediction"]
            record = {
                "episode_id": row["episode_id"],
                "question_id": row["question_id"],
                "reference": row["reference"],
                "prediction": prediction,
            }
            if "question_type" in row:
                record["question_type"] = row["question_type"]
            if verdicts is not None:
                key = judge_key(row, prediction)
                if key not in verdicts:
                    raise ValueError(f"row {i}: no matching judgment")
                record["correct"] = verdicts[key]
        except (KeyError, TypeError) as error:
            raise ValueError(
                f"row {i}: invalid evaluation record for {method!r}: {error}"
            ) from error
        output.append(record)
    validate(output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--method", required=True, help="key under rows[].methods")
    parser.add_argument(
        "--judgments", type=Path, help="optional judgments.jsonl from the same run"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        payload = json.loads(args.source.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or not isinstance(payload.get("rows"), list):
            raise ValueError("expected a JSON object with a rows array")
        verdicts = load_verdicts(args.judgments) if args.judgments else None
        rows = export(payload["rows"], args.method, verdicts)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            for row in rows:
                print(json.dumps(row, ensure_ascii=False), file=stream)
        print(f"Wrote {len(rows)} questions to {args.output}")
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
