# Memory construction

`MemoryBuilder.build(new_sources)` accepts a chronological sequence of [`Source`](../types.py) records and returns the [`Memory`](../types.py) entries added by this call.

Each source has an ID that stays stable within the history. Entries carry one or more source IDs so a later query can recover the original wording. Appending a batch preserves the IDs and links in earlier batches.

[Construction interface](__init__.py) · [Memory store](../README.md)
