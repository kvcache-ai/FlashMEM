import unittest

from flashmem import Evidence, Excerpt, Memory, MemoryStore, Source


class InterfaceTests(unittest.TestCase):
    def test_source_links(self):
        source = Source("s1", "The show starts at noon.")
        memory = Memory("Show at noon", (source.source_id,))
        excerpt = Excerpt("s1", 19, 23, "noon")
        evidence = Evidence((memory,), (excerpt,))
        self.assertIn(excerpt.source_id, evidence.memories[0].source_ids)
        self.assertEqual(excerpt.text, source.text[excerpt.start : excerpt.end])

    def test_unconfigured_store(self):
        store = MemoryStore()
        with self.assertRaises(NotImplementedError):
            store.build([Source("s1", "Test")])
        with self.assertRaises(NotImplementedError):
            store.retrieve("When?")
        with self.assertRaises(NotImplementedError):
            store.answer("When?", question_time="2026-01-02")
