"""Normalized token F1 and accuracy from saved semantic judgments."""

from __future__ import annotations

import json
import re
import string
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

_PREFIX = re.compile(r"^\s*(?:\*\*)?(?:final\s+)?answer(?:\*\*)?\s*:\s*", re.IGNORECASE)
_ARTICLES = re.compile(r"\b(a|an|the)\b", re.IGNORECASE)
_PUNCTUATION = str.maketrans("", "", string.punctuation)


def _tokens(text: str) -> list[str]:
    text = _PREFIX.sub("", text, count=1).lower().translate(_PUNCTUATION)
    return _ARTICLES.sub(" ", text).split()


def token_f1(prediction: str, reference: str) -> float:
    predicted, expected = _tokens(prediction), _tokens(reference)
    if not predicted or not expected:
        return float(predicted == expected)
    overlap = sum((Counter(predicted) & Counter(expected)).values())
    return 2 * overlap / (len(predicted) + len(expected))


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError as error:
                raise ValueError(f"{path}:{line_no}: {error}") from error
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_no}: expected a JSON object")
            yield row


def validate(rows: list[dict]) -> None:
    if not rows:
        raise ValueError("empty result set")
    seen = set()
    for index, row in enumerate(rows, 1):
        for field in ("episode_id", "question_id", "reference", "prediction"):
            if not isinstance(row.get(field), str):
                raise ValueError(f"row {index}: expected a string for {field}")
        key = row["episode_id"], row["question_id"]
        if not all(part.strip() for part in key) or key in seen:
            raise ValueError(f"row {index}: empty or duplicate question ID {key}")
        seen.add(key)
        if "correct" in row and not isinstance(row["correct"], bool):
            raise ValueError(f"row {index}: correct must be a JSON boolean")
        if ("correct" in row) != ("correct" in rows[0]):
            raise ValueError(
                "incomplete judgments: provide correct on all rows or none"
            )
        if "question_type" in row and type(row["question_type"]) not in (str, int):
            raise ValueError(f"row {index}: expected a string or integer question_type")


def evaluate(rows: list[dict]) -> dict:
    """Score each question once and pool over questions, including empty predictions."""
    validate(rows)
    groups = defaultdict(list)
    for row in rows:
        groups[str(row.get("question_type", "unknown"))].append(row)

    def summarize(group):
        result = {
            "questions": len(group),
            "token_f1": mean(token_f1(r["prediction"], r["reference"]) for r in group),
        }
        if "correct" in group[0]:
            result["accuracy"] = mean(r["correct"] for r in group)
        return result

    return {
        **summarize(rows),
        "by_type": {key: summarize(group) for key, group in sorted(groups.items())},
    }
