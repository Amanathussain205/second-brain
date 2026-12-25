import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import chromadb
from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings

from src.config import settings
from src.ingestion.loader import load_file
from src.ingestion.splitter import split_documents
from src.ingestion.store import index_chunks, index_name, upgrade_index


class FakeEmbeddings(Embeddings):
    def __init__(self, size, fail_on=None):
        self.size, self.fail_on = size, fail_on

    def embed_documents(self, texts):
        if self.fail_on and any(self.fail_on in t for t in texts):
            raise ConnectionError("Ollama stopped")
        return [[1.0] * self.size for _ in texts]

    def embed_query(self, text):
        return [1.0] * self.size


class UpgradeTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        self.raw = Path(folder.name) / "raw"
        self.raw.mkdir()
        patcher = patch.dict(settings.__dict__, raw_data_dir=self.raw)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.client = chromadb.EphemeralClient()
        for collection in self.client.list_collections():
            self.client.delete_collection(collection.name)
        self.files = [self.raw / "a.md", self.raw / "b.md"]
        for file in self.files:
            file.write_text(f"text of {file.name}", encoding="utf-8")
        self.old = self.open(settings.collection_name, FakeEmbeddings(3))
        for file in self.files:
            index_chunks(self.old, split_documents(load_file(file)))

    def open(self, name, embeddings):
        return Chroma(collection_name=name, embedding_function=embeddings, client=self.client)

    def names(self):
        return {c.name for c in self.client.list_collections()}

    def test_moves_every_file_and_deletes_the_old_index(self):
        store = self.open(index_name(), FakeEmbeddings(5))
        self.assertEqual(upgrade_index(store), 2)
        self.assertEqual(len(store.get()["ids"]), 2)
        self.assertEqual(self.names(), {index_name()})
        self.assertEqual(upgrade_index(store), 0)

    def test_interruption_keeps_the_old_index_and_continues(self):
        broken = self.open(index_name(), FakeEmbeddings(5, fail_on="b.md"))
        with self.assertRaises(ConnectionError):
            upgrade_index(broken)
        self.assertIn(settings.collection_name, self.names())
        self.assertEqual(upgrade_index(self.open(index_name(), FakeEmbeddings(5))), 1)  # only b.md was left

    def test_a_deleted_file_does_not_block_the_upgrade(self):
        self.files[0].unlink()
        store = self.open(index_name(), FakeEmbeddings(5))
        upgrade_index(store)
        self.assertEqual(len(store.get()["ids"]), 1)

    def test_name_depends_on_model_and_is_valid(self):
        with patch.dict(settings.__dict__, embedding_model="qwen3-embedding:0.6b"):
            name = index_name()
        self.assertEqual(name, "second_brain-qwen3-embedding-0-6b")
        self.assertLessEqual(len(name), 63)
        self.assertNotEqual(name, index_name() if settings.embedding_model != "qwen3-embedding:0.6b" else "")


if __name__ == "__main__":
    unittest.main()
