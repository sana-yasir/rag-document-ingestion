"""Chunking and incremental ingestion tests.

    python -m unittest discover -s tests
"""

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

from chunking import chunk_document, split_sections  # noqa: E402
from embeddings import HashingEmbedder  # noqa: E402
from ingest import ingest_directory  # noqa: E402
from store import VectorStore  # noqa: E402

RETURNS = (ROOT / "sample_data" / "docs" / "returns.md").read_text()


class TestChunking(unittest.TestCase):
    def test_heading_trail_keeps_the_hierarchy(self):
        trails = [h for h, _ in split_sections(RETURNS)]
        self.assertIn(["Returns", "Exceptions", "Damaged on arrival"], trails)
        self.assertIn(["Returns", "International orders"], trails)

    def test_chunk_carries_its_topic_into_the_embedding(self):
        chunks = chunk_document("returns", RETURNS)
        damaged = [c for c in chunks if "Damaged on arrival" in c.headings][0]
        self.assertTrue(damaged.text_for_embedding().startswith("Returns > Exceptions"))

    def test_sections_never_bleed_into_each_other(self):
        for chunk in chunk_document("returns", RETURNS, max_chars=4000):
            self.assertFalse("final sale" in chunk.text.lower() and "customs" in chunk.text.lower())

    def test_inserting_a_paragraph_doesnt_change_the_other_chunks(self):
        before = {c.content_hash for c in chunk_document("returns", RETURNS)}
        edited = RETURNS.replace("## International orders",
                                 "## Gift returns\n\nGifts can be returned for store credit.\n\n## International orders")
        after = {c.content_hash for c in chunk_document("returns", edited)}
        self.assertTrue(before.issubset(after))
        self.assertEqual(len(after - before), 1)

    def test_long_paragraph_splits_on_sentences(self):
        text = "# T\n\n" + " ".join(f"This is sentence number {i} about shipping." for i in range(60))
        chunks = chunk_document("t", text, max_chars=300, overlap_chars=0)
        self.assertGreater(len(chunks), 3)
        for chunk in chunks:
            self.assertTrue(chunk.text.rstrip().endswith("."))


class TestIngestion(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.docs = Path(self.tmp.name) / "docs"
        self.docs.mkdir()
        (self.docs / "returns.md").write_text(RETURNS)
        self.store = VectorStore(Path(self.tmp.name) / "v.db")
        self.embedder = HashingEmbedder()

    def tearDown(self):
        self.tmp.cleanup()

    def test_second_run_embeds_nothing(self):
        first = ingest_directory(self.docs, self.store, self.embedder)
        second = ingest_directory(self.docs, self.store, self.embedder)
        self.assertGreater(first["embedded"], 0)
        self.assertEqual(second["embedded"], 0)
        self.assertEqual(second["unchanged"], first["chunks"])

    def test_removed_section_leaves_the_index(self):
        ingest_directory(self.docs, self.store, self.embedder)
        trimmed = RETURNS.split("## International orders")[0]
        (self.docs / "returns.md").write_text(trimmed)
        stats = ingest_directory(self.docs, self.store, self.embedder)
        self.assertEqual(stats["embedded"], 0)   # nothing new, only a deletion
        self.assertGreaterEqual(stats["deleted"], 1)
        hits = self.store.search(self.embedder.embed(["customs duties taxes"])[0], top_k=10)
        self.assertFalse(any("customs" in h["text"] for h in hits))

    def test_deleted_document_leaves_the_index(self):
        ingest_directory(self.docs, self.store, self.embedder)
        (self.docs / "returns.md").unlink()
        ingest_directory(self.docs, self.store, self.embedder)
        self.assertEqual(self.store.count(), 0)

    def test_a_new_embedding_model_re_embeds_everything(self):
        first = ingest_directory(self.docs, self.store, self.embedder)

        class OtherModel(HashingEmbedder):
            name = "some-other-model"

        again = ingest_directory(self.docs, self.store, OtherModel())
        self.assertEqual(again["embedded"], first["chunks"])

    def test_search_finds_the_right_section(self):
        ingest_directory(self.docs, self.store, self.embedder)
        hits = self.store.search(self.embedder.embed(["damaged arrival photo replace"])[0], top_k=2)
        self.assertIn("Damaged on arrival", hits[0]["headings"])


if __name__ == "__main__":
    unittest.main()
