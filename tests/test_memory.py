import tempfile
import unittest
from pathlib import Path

from src.generation.chat_store import delete_chat, load_chat, save_chat
from src.generation.memory import last_question, recent_history, recent_source_ids
from src.generation.rag import PROMPT


def turn(question, answer, ids=(), **extra):
    sources = [{"id": i} for i in ids]
    return [
        {"role": "user", "content": question},
        {"role": "assistant", "content": answer, "sources": sources, **extra},
    ]


class MemoryTest(unittest.TestCase):
    def test_history_keeps_the_newest_turns_in_order(self):
        messages = turn("old", "x" * 50) + turn("q1", "a1 [2]") + turn("q2", "a2")
        self.assertEqual(
            recent_history(messages, max_chars=20),
            [("human", "q1"), ("ai", "a1"), ("human", "q2"), ("ai", "a2")],
        )

    def test_a_long_last_turn_is_shortened_not_forgotten(self):
        self.assertEqual(recent_history(turn("q", "x" * 99), 10), [("human", "q"), ("ai", "x" * 10)])

    def test_failed_answers_are_ignored(self):
        messages = turn("good", "fine", ["a"]) + turn("bad", "No internet", error=True)
        self.assertEqual(last_question(messages), "good")
        self.assertEqual(len(recent_history(messages, 100)), 2)

    def test_sources_come_from_the_latest_answer_that_has_some(self):
        messages = turn("q1", "a", ["one"]) + turn("q2", "b", ["two", "three"]) + turn("q3", "c")
        self.assertEqual(recent_source_ids(messages, limit=5), ["two", "three"])
        self.assertEqual(recent_source_ids(messages, limit=1), ["two"])

    def test_old_sources_are_dropped_after_a_few_turns(self):
        messages = turn("q", "a", ["one"]) + turn("x", "y") * 3
        self.assertEqual(recent_source_ids(messages, limit=5), [])

    def test_empty_chat(self):
        self.assertEqual((recent_history([], 10), recent_source_ids([], 5), last_question([])), ([], [], None))

    def test_braces_in_the_chat_do_not_break_the_prompt(self):
        messages = PROMPT.format_messages(context="", history=[("human", "{x}"), ("ai", "{y}")], question="q")
        self.assertEqual([m.content for m in messages[1:3]], ["{x}", "{y}"])
        self.assertTrue(messages[3].content.startswith("q\n"))


class ChatStoreTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "chat.json"

    def test_save_load_delete(self):
        messages = turn("سوال", "جواب", ["a"])
        save_chat(self.path, messages)
        self.assertEqual(load_chat(self.path), messages)
        delete_chat(self.path)
        self.assertEqual(load_chat(self.path), [])

    def test_damaged_file_is_set_aside(self):
        for content in ("{not json", '[{"role": "user"}]', "5"):
            with self.subTest(content):
                self.path.write_text(content, encoding="utf-8")
                self.assertEqual(load_chat(self.path), [])
                self.assertTrue(self.path.with_suffix(".damaged.json").exists())


if __name__ == "__main__":
    unittest.main()
