# FlashMEM results

Table 2 reports answer quality and token use on three benchmarks. The `table2.csv` index lists all 27 FlashMEM runs, their prediction paths and the paper's aggregate measurements. Each cell below shows **token F1 / GLM-5.3 accuracy (%)**.

| Variant | KV reuse during construction | KV reuse during answering | Prediction file |
| --- | :---: | :---: | --- |
| FlashMEM | No | No | `flashmem.jsonl` |
| FlashMEM† | No | Yes | `flashmem-dagger.jsonl` |
| FlashMEM‡ | Yes | Yes | `flashmem-double-dagger.jsonl` |

## Qwen3-8B

| Benchmark | FlashMEM | FlashMEM† | FlashMEM‡ |
| --- | ---: | ---: | ---: |
| LoCoMo | 47.46 / 62.92 | 45.88 / 60.39 | 43.79 / 54.28 |
| LongMemEval-S | 44.41 / 61.40 | 40.97 / 60.40 | 41.90 / 59.60 |
| HaluMem-Medium | 38.75 / 74.94 | 40.29 / 73.59 | 36.90 / 73.69 |

## GLM-4.5-Air

| Benchmark | FlashMEM | FlashMEM† | FlashMEM‡ |
| --- | ---: | ---: | ---: |
| LoCoMo | 51.67 / 71.82 | 50.15 / 66.56 | 48.78 / 63.12 |
| LongMemEval-S | 48.45 / 75.20 | 47.03 / 74.60 | 47.24 / 73.60 |
| HaluMem-Medium | 39.33 / 80.58 | 39.03 / 81.77 | 38.06 / 80.53 |

## Kimi-K2.6

| Benchmark | FlashMEM | FlashMEM† | FlashMEM‡ |
| --- | ---: | ---: | ---: |
| LoCoMo | 51.62 / 76.23 | 46.68 / 74.48 | 46.09 / 73.31 |
| LongMemEval-S | 50.49 / 83.20 | 50.15 / 84.60 | 48.37 / 81.20 |
| HaluMem-Medium | 38.80 / 81.88 | 36.61 / 80.64 | 35.66 / 80.73 |

## Benchmarks

| Directory | Questions | Evaluation protocol |
| --- | ---: | --- |
| `locomo` | 1,540 | Non-adversarial questions from ten conversations |
| `longmemeval-s` | 500 | Each question uses its designated LongMemEval-S history |
| `halumem-medium` | 3,467 | Each of the 20 users has a separate history. Questions use only the history visible at query time. |

The `construction_in` and `inference_in` columns count executed prefill tokens, including recomputed positions and excluding cache hits. The `_out` columns count generated tokens. Inference includes retrieval and answering. Values are the means printed in the paper, with `k` denoting thousands.

## Prediction files

Use one UTF-8 JSONL file per run. The `file` column of `table2.csv` is relative to the result directory. For example, the three Qwen3-8B runs on LoCoMo follow this layout.

```text
results/
└── qwen3-8b/
    └── locomo/
        ├── flashmem.jsonl
        ├── flashmem-dagger.jsonl
        └── flashmem-double-dagger.jsonl
```

From the repository root, pass the evaluator a prediction file or a directory of runs.

```bash
python -m evaluation results/qwen3-8b/locomo/ --compare
```

The report shows measured scores and the difference from each published score. See `evaluation/README.md` for the record format and `examples/qa.jsonl` for a runnable example.
