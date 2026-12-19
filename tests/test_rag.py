"""Run with:  python -m unittest tests.test_rag -v

No API calls: tests use a fake embedder (bag of words, like a CountVectorizer),
so they are free, fast and deterministic.
"""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from vaani.rag import (
    MAX_WORDS, build_index, chunk_markdown, cosine, knowledge_answer, load_index, normalize, search,
)
from vaani.settings import ROOT, settings

DIMS = 64


def fake_embed_one(text: str) -> list[float]:
    """Each word adds 1 to a fixed slot: texts sharing words point the same way."""
    v = [0.0] * DIMS
    for w in text.lower().split():
        v[int(hashlib.md5(w.encode()).hexdigest(), 16) % DIMS] += 1.0
    return v


class FakeEmbedder:
    def __init__(self):
        self.calls: list[list[str]] = []

    def __call__(self, texts):
        self.calls.append(list(texts))
        return [fake_embed_one(t) for t in texts]


KB = """Notes for the author, ignored by the chunker.

## Delivery and transport
Goods dispatch from Samplepur via Indore transport.

## Payment
Payment is in advance.

## Empty section

## Quality
Quality is very good, order a free sample.
"""


class Cosine(unittest.TestCase):
    def test_same_direction(self):
        self.assertAlmostEqual(cosine([1, 0], [1, 0]), 1.0)

    def test_right_angle(self):
        self.assertAlmostEqual(cosine([1, 0], [0, 1]), 0.0)

    def test_opposite(self):
        self.assertAlmostEqual(cosine([1, 0], [-1, 0]), -1.0)

    def test_length_does_not_matter(self):
        self.assertAlmostEqual(cosine([1, 2, 3], [2, 4, 6]), 1.0)

    def test_partial_overlap(self):
        self.assertAlmostEqual(cosine([3, 4], [4, 3]), 0.96)

    def test_zero_vector(self):
        self.assertEqual(cosine([0, 0], [1, 2]), 0.0)

    def test_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            cosine([1, 2], [1, 2, 3])

    def test_normalize_gives_length_one(self):
        self.assertAlmostEqual(cosine(normalize([3, 4]), [3, 4]), 1.0)
        self.assertAlmostEqual(sum(x * x for x in normalize([3, 4])), 1.0)


class Chunking(unittest.TestCase):
    def test_sections_become_chunks_and_preamble_is_ignored(self):
        chunks = chunk_markdown(KB)
        self.assertEqual([c.id for c in chunks], ["delivery-and-transport", "payment", "quality"])
        self.assertEqual(chunks[1].text, "Payment is in advance.")

    def test_empty_section_is_skipped(self):
        self.assertNotIn("empty-section", [c.id for c in chunk_markdown(KB)])

    def test_duplicate_heading_raises(self):
        with self.assertRaises(ValueError):
            chunk_markdown("## Payment\nA\n## Payment\nB\n")

    def test_long_section_is_split_and_keeps_title(self):
        para = " ".join(["word"] * 200)
        chunks = chunk_markdown(f"## Long topic\n{para}\n\n{para}\n")
        self.assertEqual([c.id for c in chunks], ["long-topic-1", "long-topic-2"])
        self.assertTrue(all(c.title == "Long topic" for c in chunks))
        self.assertTrue(all(len(c.text.split()) <= MAX_WORDS for c in chunks))

    def test_hash_changes_only_when_content_changes(self):
        a = chunk_markdown("## Payment\nPayment is in advance.\n")[0]
        b = chunk_markdown("## Payment\nPayment is in advance.\n")[0]
        c = chunk_markdown("## Payment\nPayment is on delivery.\n")[0]
        self.assertEqual(a.hash, b.hash)
        self.assertNotEqual(a.hash, c.hash)

    def test_embed_text_includes_title(self):
        c = chunk_markdown(KB)[0]
        self.assertTrue(c.embed_text.startswith("Delivery and transport\n"))


class IndexBuild(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "data" / "t1").mkdir(parents=True)
        self.kb = self.root / "data" / "t1" / "knowledge.md"
        self.kb.write_text(KB, encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def test_first_build_embeds_everything(self):
        emb = FakeEmbedder()
        stats = build_index("t1", embed_fn=emb, root=self.root)
        self.assertEqual(stats, {"chunks": 3, "embedded": 3, "reused": 0, "removed": 0})
        index = load_index("t1", root=self.root)
        self.assertEqual(index["dims"], DIMS)
        self.assertEqual(len(index["chunks"]), 3)

    def test_rebuild_without_changes_calls_no_api(self):
        build_index("t1", embed_fn=FakeEmbedder(), root=self.root)
        emb = FakeEmbedder()
        stats = build_index("t1", embed_fn=emb, root=self.root)
        self.assertEqual(stats["embedded"], 0)
        self.assertEqual(emb.calls, [])

    def test_only_edited_section_is_re_embedded(self):
        build_index("t1", embed_fn=FakeEmbedder(), root=self.root)
        self.kb.write_text(KB.replace("in advance", "on delivery"), encoding="utf-8")
        emb = FakeEmbedder()
        stats = build_index("t1", embed_fn=emb, root=self.root)
        self.assertEqual(stats["embedded"], 1)
        self.assertIn("Payment is on delivery.", emb.calls[0][0])

    def test_deleted_section_is_removed(self):
        build_index("t1", embed_fn=FakeEmbedder(), root=self.root)
        self.kb.write_text(KB.replace("## Quality\nQuality is very good, order a free sample.\n", ""), encoding="utf-8")
        stats = build_index("t1", embed_fn=FakeEmbedder(), root=self.root)
        self.assertEqual(stats["removed"], 1)
        ids = [c["id"] for c in load_index("t1", root=self.root)["chunks"]]
        self.assertNotIn("quality", ids)

    def test_no_temp_files_left_behind(self):
        build_index("t1", embed_fn=FakeEmbedder(), root=self.root)
        leftovers = [p.name for p in (self.root / "data" / "t1").iterdir() if p.suffix == ".tmp"]
        self.assertEqual(leftovers, [])


class Search(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        (root / "data" / "t1").mkdir(parents=True)
        (root / "data" / "t1" / "knowledge.md").write_text(KB, encoding="utf-8")
        build_index("t1", embed_fn=FakeEmbedder(), root=root)
        self.index = load_index("t1", root=root)

    def tearDown(self):
        self.tmp.cleanup()

    def test_best_match_comes_first(self):
        hits = search(self.index, fake_embed_one("indore transport delivery"), k=3, min_score=0.0)
        self.assertEqual(hits[0]["id"], "delivery-and-transport")
        self.assertEqual(len(hits), 3)
        self.assertGreaterEqual(hits[0]["score"], hits[1]["score"])

    def test_threshold_gives_not_found(self):
        res = knowledge_answer(self.index, fake_embed_one("zzz qqq xxx"), min_score=0.3)
        self.assertEqual(res, {"status": "not_found"})

    def test_answer_is_capped_in_size(self):
        res = knowledge_answer(self.index, fake_embed_one("payment advance"), min_score=0.0, max_chars=30)
        self.assertEqual(res["status"], "found")
        self.assertEqual(len(res["results"]), 1)


@unittest.skipUnless((ROOT / "data" / settings.default_tenant / "knowledge.md").exists(), "private knowledge not present")
class RealKnowledgeFile(unittest.TestCase):
    def test_real_file_chunks_cleanly(self):
        text = (ROOT / "data" / settings.default_tenant / "knowledge.md").read_text(encoding="utf-8")
        chunks = chunk_markdown(text)
        self.assertGreaterEqual(len(chunks), 10)
        self.assertEqual(len({c.id for c in chunks}), len(chunks))
        for c in chunks:
            self.assertNotIn("₹", c.text)


if __name__ == "__main__":
    unittest.main()
