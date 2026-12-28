# Memory retrieval

`MemoryRetriever.retrieve(question)` returns [`Evidence`](../types.py) from the current history. The `memories` field contains selected entries. The `excerpts` field contains passages from sources linked to those entries.

An excerpt records its parent source ID, text and the half-open character interval `[start, end)` in the source. The interval uses Python string indices. A query can return an empty tuple for either field.

[Retrieval interface](__init__.py) · [Evidence example](../README.md#evidence-format)
