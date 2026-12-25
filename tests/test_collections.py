import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from langchain_chroma import Chroma
from langchain_core.embeddings import DeterministicFakeEmbedding

from src.config import settings
from src.generation.llm import Reply
from src.generation import rag
from src.generation.memory import messages_in_collection
from src.ingestion import documents
from src.ingestion.documents import add_document, clean_collection_name, list_documents, move_document, remove_document
from src.ingestion.errors import DocumentError
from src.ingestion.loader import load_documents
from src.ingestion.splitter import split_documents
from src.ingestion.store import make_chunk_id
from src.retrieval.hybrid import BM25Index, HybridRetriever
from src.retrieval.retriever import limit_to_sources


class CollectionsTest(unittest.TestCase):
    def setUp(self):
        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        for name, value in {"raw_data_dir": root / "raw", "notes_cache_file": root / "notes.json"}.items():
            self.addCleanup(setattr, settings, name, getattr(settings, name))
            setattr(settings, name, value)
        self.raw = root / "raw"
        self.store = Chroma(
            collection_name=f"test_{root.name.lower().strip('_')}_x",
            embedding_function=DeterministicFakeEmbedding(size=8),
        )
        self.addCleanup(self.store.delete_collection)

    def add(self, name, text, collection=""):
        return add_document(self.store, name, text.encode(), collection=collection)

    def retriever(self):
        return HybridRetriever(store=self.store, keyword_index=BM25Index(self.store), k=50, candidates=50, rrf_k=60)

    def test_documents_are_listed_by_collection(self):
        self.add("a.md", "one")
        self.add("b.md", "two", "Work")
        self.assertEqual(list(list_documents(self.store)), ["Work/b.md", "a.md"])
        self.assertEqual(list(list_documents(self.store, "Work")), ["Work/b.md"])
        self.assertEqual(list(list_documents(self.store, "")), ["a.md"])

    def test_search_stays_inside_the_collection(self):
        for i in range(12):
            self.add(f"other{i}.md", f"budget budget budget number {i}")
        self.add("mine.md", "one line that mentions the budget and nothing else of use", "Work")
        inside = str(self.raw / "Work" / "mine.md")
        whole = self.retriever()
        limited = limit_to_sources(whole.model_copy(update={"candidates": 3, "k": 3}), [inside])
        self.assertEqual([d.metadata["source"] for d in limited.invoke("budget")], [inside])  # found despite k=3
        self.assertEqual([d.metadata["source"] for d in limited.keyword_index.search("budget", 3, [inside])], [inside])
        self.assertGreater(len(whole.invoke("budget")), 10)  # the original is unchanged
        with self.assertRaises(ValueError):
            limit_to_sources(whole, [])

    def test_answer_gets_nothing_from_other_collections(self):
        self.add("a.md", "The secret code is alpha", "Private")
        self.add("b.md", "The secret code is beta", "Work")
        private_id = self.store.get(where={"source": str(self.raw / "Private" / "a.md")})["ids"][0]
        messages = [
            {"role": "user", "content": "What is the secret code?", "collection": None},
            {"role": "assistant", "content": "It is alpha [1].", "sources": [{"id": private_id, "file_name": "a.md"}], "collection": None},
        ]
        seen = {}
        with patch.object(rag, "get_vector_store", lambda: self.store), \
             patch.object(rag, "write_answer", lambda values, **_: seen.update(values) or Reply("beta [1]", True)):
            result = rag.answer_question("What is the secret code?", self.retriever(), messages, collection="Work")
            self.assertNotIn("alpha", str(seen))
            self.assertEqual([s["file_name"] for s in result["sources"]], ["b.md"])
            rag.answer_question("What is the secret code?", self.retriever(), messages)
            self.assertIn("alpha", str(seen["context"]))
            with self.assertRaises(DocumentError):
                rag.answer_question("Hi", self.retriever(), [], collection="Empty")

    def test_summary_of_everything_means_the_collection(self):
        self.add("a.md", "one", "Private")
        self.add("b.md", "two", "Work")
        with patch.object(rag, "get_vector_store", lambda: self.store), patch.object(rag, "summarize") as summarize:
            rag.answer_question("Summarize all my notes", self.retriever(), [], collection="Work")
        self.assertEqual(summarize.call_args.args[1], ["Work/b.md"])

    def test_chat_from_elsewhere_is_left_out(self):
        chat = [{"content": "old"}, {"content": "w", "collection": "Work"}, {"content": "l", "collection": ""}]
        self.assertEqual(messages_in_collection(chat, None), chat)
        self.assertEqual([m["content"] for m in messages_in_collection(chat, "Work")], ["w"])
        self.assertEqual([m["content"] for m in messages_in_collection(chat, "")], ["l"])

    def test_move_keeps_everything_and_embeds_nothing(self):
        self.add("a.md", "# T\n" + "word " * 900)
        before = self.store.get(include=["documents", "embeddings"])
        with patch.object(DeterministicFakeEmbedding, "embed_documents", side_effect=AssertionError):
            self.assertEqual(move_document(self.store, "a.md", "Work"), "Work/a.md")
        after = self.store.get(include=["documents", "embeddings"])
        self.assertEqual(sorted(after["documents"]), sorted(before["documents"]))
        self.assertEqual(len(after["embeddings"]), len(before["embeddings"]))
        self.assertTrue((self.raw / "Work" / "a.md").exists())
        # Rebuilding the index from the files gives exactly the same ids.
        self.assertEqual(sorted(after["ids"]), sorted(make_chunk_id(c) for c in split_documents(load_documents())))
        self.assertEqual(move_document(self.store, "Work/a.md", ""), "a.md")
        self.assertFalse((self.raw / "Work").exists())

    def test_failed_move_changes_nothing(self):
        self.add("a.md", "text")
        before = self.store.get()
        with patch.object(documents.os, "replace", side_effect=PermissionError), self.assertRaises(DocumentError):
            move_document(self.store, "a.md", "Work")
        self.assertEqual(self.store.get(), before)
        self.assertFalse((self.raw / "Work").exists())
        with self.assertRaises(DocumentError):
            move_document(self.store, "../a.md", "Work")

    def test_one_file_name_in_all_collections(self):
        self.add("a.md", "one", "Work")
        with self.assertRaisesRegex(DocumentError, "Replace"):
            self.add("A.md", "two")
        add_document(self.store, "a.md", b"new", replace=True)
        self.assertEqual(list(list_documents(self.store)), ["Work/a.md"])
        self.assertEqual(self.store.get()["documents"], ["new"])

    def test_removing_the_last_document_ends_the_collection(self):
        self.add("a.md", "one", "Work")
        remove_document(self.store, "Work/a.md")
        self.assertFalse((self.raw / "Work").exists())

    def test_without_notes_the_message_says_what_to_do(self):
        with self.assertRaisesRegex(RuntimeError, "Add a file"):
            BM25Index(self.store)

    def test_collection_names(self):
        self.add("a.md", "one", "Work")
        self.assertEqual(clean_collection_name("  work "), "Work")
        self.assertEqual(clean_collection_name("Year  2 – یونیورسٹی"), "Year 2 – یونیورسٹی")
        for bad in ("../x", "a/b", "a\\b", "con", ".hidden", "x" * 51, ".."):
            with self.subTest(bad), self.assertRaises(DocumentError):
                clean_collection_name(bad)


if __name__ == "__main__":
    unittest.main()
