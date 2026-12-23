import unittest
from unittest.mock import patch

from langchain_core.documents import Document
from langchain_core.messages import AIMessage

from src.generation import rag

VALUES = {"context": "c", "history": [], "question": "q"}


class WriteAnswerTest(unittest.TestCase):
    def ask(self, *replies):
        prompts, efforts = [], []

        class FakeLLM:
            def invoke(self, prompt):
                prompts.append(prompt.to_string())
                text, reason = replies[len(prompts) - 1]
                return AIMessage(text, response_metadata={"finish_reason": reason})

        def fake(reasoning_effort=None):
            efforts.append(reasoning_effort)
            return FakeLLM()

        with patch.object(rag, "get_llm", fake):
            return rag.write_answer(VALUES), prompts, efforts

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
