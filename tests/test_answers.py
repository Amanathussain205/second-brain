import unittest
from unittest.mock import patch

import groq
import httpx
from langchain_core.documents import Document

from src.config import settings
from src.generation import rag
from src.generation.events import Listener
from src.generation.llm import Reply

VALUES = {"context": "c", "history": [], "question": "q"}


class WriteAnswerTest(unittest.TestCase):
    def ask(self, *replies):
        prompts, efforts = [], []
        self.shown = []

        def fake(prompt, on_text, reasoning_effort=None, calculator=False):
            prompts.append(prompt.to_string())
            efforts.append(reasoning_effort)
            text, reason = replies[len(prompts) - 1]
            for end in range(1, len(text) + 1):
                on_text(text[:end])
            return Reply(text, reason == "stop")

        listener = Listener()
        listener.text = self.shown.append
        with patch.object(rag, "stream_reply", fake):
            return rag.write_answer(VALUES, 1, listener).text, prompts, efforts

    def test_live_text_hides_a_refusal_and_bad_citations(self):
        self.ask((rag.NOT_FOUND, "stop"), ("Yes [1], no [7].", "stop"))
        self.assertTrue(self.shown[0].startswith("Y"))
        self.assertNotIn("[7]", self.shown[-1])

    def test_evidence_is_hidden_and_a_cut_inside_it_is_no_problem(self):
        answer, prompts, _ = self.ask(("Yes [1].\n```evidence\n[1] It is so", "length"))
        self.assertEqual((answer, len(prompts)), ("Yes [1].", 1))
        self.assertNotIn("evidence", "".join(self.shown))

    def test_without_calculator_when_the_model_misuses_it(self):
        used = []

        def fake(prompt, on_text, calculator=False, **_):
            used.append(calculator)
            if calculator:
                raise groq.BadRequestError("bad tool call", response=httpx.Response(400, request=httpx.Request("POST", "https://example.test")), body=None)
            return Reply("Yes [1].", True)

        with patch.object(rag, "stream_reply", fake), patch.dict(settings.__dict__, code_calculator=True):
            self.assertEqual(rag.write_answer(VALUES, 1).text, "Yes [1].")
        self.assertEqual(used, [True, False])

    def test_good_answer_takes_one_request(self):
        answer, prompts, _ = self.ask(("Yes [1].", "stop"))
        self.assertEqual((answer, len(prompts)), ("Yes [1].", 1))

    def test_refusal_gets_a_second_look(self):
        answer, prompts, _ = self.ask((rag.NOT_FOUND, "stop"), ("3.88 [1]", "stop"))
        self.assertEqual(answer, "3.88 [1]")
        self.assertNotIn("Look again", prompts[0])
        self.assertIn("Look again", prompts[1])

    def test_real_refusal_stays(self):
        answer, prompts, _ = self.ask((rag.NOT_FOUND, "stop"), (rag.NOT_FOUND, "stop"))
        self.assertEqual((answer, len(prompts)), (rag.NOT_FOUND, 2))

    def test_cut_off_answer_is_asked_again_with_less_reasoning(self):
        answer, _, efforts = self.ask(("Half", "length"), ("Full", "stop"))
        self.assertEqual((answer, efforts), ("Full", [None, "low"]))

    def test_answer_that_stays_cut_off_says_so(self):
        answer, _, _ = self.ask(("Half", "length"), ("Hal", "length"))
        self.assertTrue(answer.startswith("Half"))
        self.assertIn("stops early", answer)
        with self.assertRaisesRegex(RuntimeError, "empty"):
            self.ask(("", "length"), ("", "length"))


class SmallFileTest(unittest.TestCase):
    def complete(self, picked, sizes):
        """picked: (file, chunk_index) found by search. sizes: chunks per file."""
        def doc(file, i):
            return Document(id=f"{file}{i}", page_content=f"{file}{i}", metadata={"source": file, "chunk_index": i})

        class Store:
            def get(self, where, limit):
                docs = [doc(where["source"], i) for i in reversed(range(sizes[where["source"]]))][:limit]
                return {"ids": [d.id for d in docs], "documents": [d.page_content for d in docs], "metadatas": [d.metadata for d in docs]}

        with patch.object(rag, "get_vector_store", Store):
            return [d.id for d in rag.add_rest_of_small_file([doc(*p) for p in picked])]

    def test_short_file_is_completed_in_order(self):
        self.assertEqual(self.complete([("card", 2), ("book", 9), ("card", 0)], {"card": 4, "book": 50}), ["card0", "card1", "card2", "card3", "book9"])

    def test_long_file_and_mixed_results_are_left_alone(self):
        self.assertEqual(self.complete([("book", 9), ("book", 3)], {"book": 50}), ["book9", "book3"])
        self.assertEqual(self.complete([("a", 1), ("b", 2), ("c", 0)], {"a": 3, "b": 3, "c": 3}), ["a1", "b2", "c0"])
        self.assertEqual(self.complete([], {}), [])


if __name__ == "__main__":
    unittest.main()
