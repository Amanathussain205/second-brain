import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import groq
import httpx
from langchain_core.documents import Document
from langchain_core.messages import AIMessage

from src.generation.events import Listener
from src.config import settings
from src.generation import llm, summary
from src.generation.summary import WHICH_NOTE, find_documents, full_request, group_units, shorten_units, summarize

NAMES = ["01_RAG_Fundamentals.md", "thesis.docx", "result_card.pdf"]


class FindDocumentsTest(unittest.TestCase):
    def test_normal_questions_and_topics_use_search(self):
        for question in (
            "What is hybrid search?",
            "Summarize hybrid search",
            "Summarize that in two sentences",
            "What does my thesis say about cost?",
            "What are the key points of BM25?",
            "What do my notes say about chunking?",
            "Summarize what my notes say about BM25",
            "What is my current CGPA?",
        ):
            with self.subTest(question):
                self.assertIsNone(find_documents(question, NAMES, []))

    def test_named_documents(self):
        cases = {
            "Summarize thesis.docx": ["thesis.docx"],
            "Give me an overview of my thesis": ["thesis.docx"],
            "summarise the rag fundamentals note in 5 bullets": ["01_RAG_Fundamentals.md"],
            "What is my result card about?": ["result_card.pdf"],
        }
        for question, expected in cases.items():
            with self.subTest(question):
                self.assertEqual(find_documents(question, NAMES, []), expected)

    def test_all_documents(self):
        for question in ("Summarize all my notes", "Give me an overview of everything I uploaded", "Summarize my documents"):
            with self.subTest(question):
                self.assertEqual(find_documents(question, NAMES, []), NAMES)

    def test_this_document_is_the_one_just_discussed(self):
        messages = [{"role": "assistant", "content": "a", "sources": [{"file_name": "thesis.docx"}]}]
        self.assertEqual(find_documents("Summarize this whole book", NAMES, messages), ["thesis.docx"])
        self.assertEqual(find_documents("Summarize this whole book", NAMES, []), [])
        self.assertEqual(find_documents("Summarize this whole book", ["only.pdf"], []), ["only.pdf"])

    def test_reply_to_which_one(self):
        messages = [{"role": "assistant", "content": "Which one?", "sources": [], "kind": WHICH_NOTE}]
        self.assertEqual(find_documents("2", NAMES, messages), ["thesis.docx"])
        self.assertEqual(find_documents("the thesis", NAMES, messages), ["thesis.docx"])
        self.assertEqual(find_documents("all", NAMES, messages), NAMES)
        self.assertIsNone(find_documents("What is BM25?", NAMES, messages))
        messages.insert(0, {"role": "user", "content": "Summarize this book in 3 bullets"})
        self.assertEqual(full_request("2", messages), "Summarize this book in 3 bullets (2)")
        self.assertEqual(full_request("Hi", []), "Hi")


class ReadingTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        for name, value in {
            "raw_data_dir": self.root,
            "notes_cache_file": self.root / "cache" / "notes.json",
            "summary_part_tokens": 50,
            "summary_max_parts": 4,
        }.items():
            self.addCleanup(setattr, settings, name, getattr(settings, name))
            setattr(settings, name, value)
        self.asked = []

    def run_summary(self, reply="Point [1]. Wrong [99].", fail_after=None, complete=True):
        def fake(prompt, models):
            if fail_after is not None and len(self.asked) >= fail_after:
                raise ConnectionError
            self.asked.append((prompt.to_string(), models))
            return reply, complete
        with patch.object(summary, "ask_patiently", fake):
            return summarize("Summarize it", ["a.md"], lambda doc: doc.metadata.get("h2", ""), Listener())

    def write(self, sections, size=100):
        text = "\n\n".join(f"## S{i}\n" + f"w{i} " * (size // 3) for i in range(1, sections + 1))
        (self.root / "a.md").write_text(text, encoding="utf-8")

    def test_short_document_takes_one_request(self):
        self.write(1)
        result = self.run_summary()
        self.assertEqual(len(self.asked), 1)
        self.assertEqual(result["answer"], "Point [1]. Wrong.")
        self.assertEqual([s["section"] for s in result["sources"]], ["S1"])

    def test_long_document_is_read_completely_and_only_once(self):
        self.write(6)
        self.run_summary()
        everything = "".join(text for text, _ in self.asked[:-1])
        self.assertTrue(all(f"w{i} " in everything for i in range(1, 7)))
        self.assertEqual(self.asked[0][1][0], settings.llm_fallback_model)
        self.assertEqual(self.asked[-1][1][0], settings.llm_model)
        self.asked.clear()
        self.run_summary()
        self.assertEqual(len(self.asked), 1)  # notes were saved

    def test_interrupted_run_continues(self):
        self.write(6)
        with self.assertRaises(ConnectionError):
            self.run_summary(fail_after=2)
        self.run_summary()
        prompts = [text for text, _ in self.asked]
        self.assertEqual(len(prompts), len(set(prompts)))

    def test_cut_off_notes_are_reported_and_not_saved(self):
        self.write(6)
        result = self.run_summary(complete=False)
        self.assertIn("stops early", result["answer"])
        self.assertIn("some points may be missing", result["answer"])
        self.assertFalse(settings.notes_cache_file.exists())

    def test_too_long_document_says_how_much_was_read(self):
        self.write(6, size=600)
        result = self.run_summary()
        self.assertIn("I read about", result["answer"])
        self.assertLessEqual(len(self.asked), settings.summary_max_parts + 3)
        everything = "".join(text for text, _ in self.asked)
        self.assertTrue(all(f"w{i} " in everything for i in range(1, 7)))

    def test_grouping_keeps_every_unit_in_order(self):
        units = [Document("x" * n) for n in (10, 500, 30, 30, 200)]
        numbers = [number for part in group_units(units, 50) for number, _ in part]
        self.assertEqual(numbers, [1, 2, 3, 4, 5])
        self.assertEqual(shorten_units(units, 10_000), (units, 100))


class AskPatientlyTest(unittest.TestCase):
    def ask(self, replies):
        """replies: one (text, finish_reason) or exception per request."""
        replies = iter(replies)

        def invoke(prompt):
            reply = next(replies)
            if isinstance(reply, Exception):
                raise reply
            return AIMessage(reply[0], response_metadata={"finish_reason": reply[1]})

        with patch.object(llm, "create_llm") as create, patch.object(llm.time, "sleep") as sleep:
            create.return_value.invoke = invoke
            result = llm.ask_patiently("prompt", ["a", "b"])
        return result, sleep.call_count

    @staticmethod
    def limit(seconds):
        response = httpx.Response(429, headers={"retry-after": seconds}, request=httpx.Request("POST", "http://x"))
        return groq.RateLimitError("limit", response=response, body=None)

    def test_empty_or_cut_off_reply_goes_to_the_other_model(self):
        self.assertEqual(self.ask([("", "length"), ("Full", "stop")]), (("Full", True), 0))
        self.assertEqual(self.ask([("Half", "length"), ("Full", "stop")]), (("Full", True), 0))

    def test_cut_off_everywhere_returns_the_longest_text(self):
        self.assertEqual(self.ask([("Half", "length"), ("Hal", "length")]), (("Half", False), 0))
        with self.assertRaisesRegex(RuntimeError, "empty"):
            self.ask([("", "length"), ("", "length")])

    def test_waits_for_the_minute_limit_but_not_the_daily_one(self):
        self.assertEqual(self.ask([self.limit("5"), self.limit("9"), ("Full", "stop")]), (("Full", True), 1))
        with self.assertRaises(groq.RateLimitError):
            self.ask([self.limit("4000"), self.limit("5000")])


if __name__ == "__main__":
    unittest.main()
