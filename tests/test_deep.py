import unittest
from unittest.mock import patch

from langchain_core.documents import Document

from src.generation import deep
from src.generation.events import Listener


def doc(name, size=10):
    return Document(id=name, page_content=name * size, metadata={"file_name": "a.md"})


class DeepSearchTest(unittest.TestCase):
    def search(self, replies, found, messages=()):
        self.queries, self.prompts = [], []
        replies = iter(replies)

        class Retriever:
            def invoke(_, query):
                self.queries.append(query)
                return found.get(query, [])

        def fake(prompt, models):
            self.prompts.append(prompt.to_string())
            reply = next(replies)
            if isinstance(reply, Exception):
                raise reply
            return reply, True

        with patch.object(deep, "ask_patiently", fake):
            return deep.deep_search("Q", list(messages), ["a.md"], Retriever(), Listener())

    def test_searches_each_part_and_then_the_gap(self):
        docs, trace = self.search(
            ['{"searches": ["one", "two"]}', '{"searches": ["gap", "one"]}'],
            {"Q": [doc("q")], "one": [doc("1"), doc("q")], "two": [doc("2")], "gap": [doc("g")]},
        )
        self.assertEqual(self.queries, ["Q", "one", "two", "gap"])
        self.assertEqual([d.id for d in docs], ["q", "g", "1", "2"])
        self.assertEqual(trace, {"planned": ["one", "two"], "extra": ["gap"]})

    def test_unreadable_plan_still_searches_the_question(self):
        docs, _ = self.search(["sorry", "{broken"], {"Q": [doc("q")]})
        self.assertEqual((self.queries, [d.id for d in docs]), (["Q"], ["q"]))

    def test_failed_gap_check_keeps_what_was_found(self):
        docs, trace = self.search(['{"searches": ["one"]}', RuntimeError("empty")], {"one": [doc("1")]})
        self.assertEqual(([d.id for d in docs], trace["extra"]), (["1"], []))

    def test_plan_sees_the_conversation(self):
        self.search(['{"searches": ["x"]}', "{}"], {}, [{"role": "user", "content": "I like Falcon"}, {"role": "assistant", "content": "Noted"}])
        self.assertIn("I like Falcon", self.prompts[0])
        self.assertNotIn("a.md", self.prompts[0])

    def test_parse_searches(self):
        self.assertEqual(deep.parse_searches('ok {"searches": ["a", "a", 3, " ", "b", "c"]}', 2), ["a", "b"])
        for bad in ("", "[]", '{"searches": "text"}', '{"other": []}'):
            self.assertEqual(deep.parse_searches(bad, 3), [])

    def test_token_budget_keeps_the_best(self):
        docs = [doc("a", 400), doc("b", 400), doc("c", 400)]
        self.assertEqual([d.id for d in deep.fit_tokens(docs, 260)], ["a", "b"])
        self.assertEqual([d.id for d in deep.fit_tokens(docs, 1)], ["a"])


if __name__ == "__main__":
    unittest.main()
