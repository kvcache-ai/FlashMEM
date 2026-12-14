# Agent memory

Each [`MemoryStore`](__init__.py) manages one conversation. It builds memories from chronological turns and retrieves evidence for subsequent questions. The [data types](types.py) are independent of the model and benchmark.

| Method | Input | Output |
| --- | --- | --- |
| [`build(new_sources)`](construction/README.md) | A batch of `Source` records | New `Memory` entries with links to the original turns |
| [`retrieve(question)`](retrieval/README.md) | A question about this history | `Evidence` with memory entries and verbatim excerpts |
| `answer(question, question_time=…)` | A question and an optional time | A string for the QA evaluator |

To connect a memory backend, subclass `MemoryStore` and implement all three methods. The base methods raise `NotImplementedError`. The [offline evaluator](../evaluation/README.md) accepts saved answers from any backend.

## Evidence format

```python
from agent import Evidence, Excerpt, Memory, Source

turn = Source("turn-7", "The show starts at noon.", speaker="Ari")
entry = Memory("Show at noon", source_ids=(turn.source_id,))
span = Excerpt(turn.source_id, 19, 23, "noon")
evidence = Evidence(memories=(entry,), excerpts=(span,))
assert turn.text[span.start : span.end] == span.text
```

Keep independent histories in separate stores. For a time-dependent benchmark, add each new batch when it becomes visible and answer the questions for that point in time.
