# Evaluating saved answers

The evaluator runs offline with Python 3.10+ and the standard library. Run all commands from the repository root.

```bash
python -m evaluation examples/qa.jsonl
```

## Record format

Each JSONL record describes one question. The following record is from the synthetic example in `examples/qa.jsonl`.

```json
{"episode_id":"bike","question_id":"2","question_type":"time","reference":"Friday afternoon","prediction":"Friday morning","correct":false}
```

| Field | Type | Meaning |
| --- | --- | --- |
| `episode_id` | string | Identifies a conversation or evaluation history |
| `question_id` | string | Identifies a question within the episode |
| `question_type` | string or integer, optional | Grouping for per-type metrics |
| `reference` | string | Benchmark answer |
| `prediction` | string | Model answer, including an empty string if the model gave no answer |
| `correct` | boolean, optional | Saved semantic verdict for this answer |

The pair `(episode_id, question_id)` must be unique within a file. For an F1-only run, omit `correct` on every row. The evaluator rejects partial verdict coverage so that a missing judgment cannot change the denominator.

## Metrics

**Token F1** measures overlap between the prediction and the reference. Each side loses a leading `Answer:` or `Final Answer:` label, then undergoes lowercasing, ASCII punctuation removal, English article removal and whitespace splitting. Repeated tokens count up to their frequency in the other answer. For a prediction with *p* tokens, a reference with *r* tokens and *m* shared tokens, the score is `2m / (p + r)`. Two empty normalized answers score 1.

**Semantic accuracy** is the fraction of `true` verdicts. The paper used a method-blind GLM-5.3 judge with the question, reference and prediction as inputs. The offline command aggregates saved verdicts. Appendix A.4 of `FlashMEM.pdf` describes the judging protocol.

The report gives scores on a 0–1 scale, both overall and by question type. Each question has equal weight. To compare against the paper results, keep the model, benchmark and filename from `results/table2.csv`.

```bash
python -m evaluation results/ --compare --output outputs/scores.json
```

`--compare` checks the number of unique questions per supplied run and verifies that runs for the same benchmark have matching IDs and references. `delta_vs_table2_pp` is the measured percentage minus the published percentage. The CSV stores the printed values to two decimal places. The report retains full precision for measured scores.

## Export a run

For a source file with a `rows` array and predictions under `methods[method].prediction`, select one method by its exact key. Set `METHOD` to the key in your input.

```bash
python -m evaluation.export data/evaluation-rows.json \
    --method "$METHOD" \
    --judgments data/judgments.jsonl \
    --output outputs/predictions.jsonl
python -m evaluation outputs/predictions.jsonl
```

Each judgment contains a `judge_key` and a boolean `correct`. The key function in `evaluation/export.py` hashes the original question, reference, prediction and question type using SHA-256 over sorted, compact UTF-8 JSON. This joins verdicts by content even when the judge finishes questions out of order. Omit `--judgments` to export predictions for F1 alone.

The exporter creates a JSONL file in the record format above and rejects an existing output path.
