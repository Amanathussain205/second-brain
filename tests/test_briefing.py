import json
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

import numpy as np
from langchain_core.documents import Document

from src.briefing import briefing as briefing_module
from src.briefing import compare
from src.briefing.briefing import Briefing
from src.briefing.changes import compare_versions, find_outdated_answers, split_sentences
from src.briefing.compare import are_different_years, find_pairs, get_upcoming, has_proof, is_confirmed, next_date
from src.briefing.facts import check_fact, drop_repeats, get_numbers, group_passages, parse_json_list, read_facts
from src.generation.chat_store import get_chat_path, save_chat


def passage(text, name="a.md", index=0, **metadata):
    return Document(text, metadata={"file_name": name, "source": name, "chunk_index": index, "chunk_id": f"{name}::{index}", **metadata})


def fact(file="a.md", quote="The fee is 5 dollars.", about="fee", value="5 dollars", **more):
    return {"file": file, "about": about, "scope": "", "value": value, "kind": "fact", "date": "", "section": "",
            "quote": {"text": quote, "start": 0}, "context": quote, "chunk": 0, **more}


class FactsTest(unittest.TestCase):
    TEXT = "The fee is 41,000 rupees. Pay it by 14 September 2026.\n\nMy model fails on new data. I don't know how to fix this."

    def check(self, **item):
        return check_fact({"id": 1, "about": "x", "value": "", "kind": "fact", "quote": "", **item}, [passage(self.TEXT)])

    def test_only_facts_that_are_really_in_the_text_are_kept(self):
        self.assertEqual(self.check(value="41 000 rupees", quote="fee is 41,000 rupees")["quote"]["text"], "The fee is 41,000 rupees.")
        self.assertIsNone(self.check(value="46,000 rupees", quote="The fee is 41,000 rupees."))
        self.assertIsNone(self.check(value="free", quote="The fee is waived."))
        self.assertIsNone(self.check(id=2, quote="The fee is 41,000 rupees."))
        self.assertIsNone(self.check(id=0, quote="The fee is 41,000 rupees."))

    def test_dates_are_checked(self):
        found = self.check(value="2026-09-14", kind="deadline", date="2026-09-14", quote="Pay it by 14 September 2026.")
        self.assertEqual((found["kind"], found["date"]), ("deadline", "2026-09-14"))
        for wrong in ("2026-09-15", "2026-02-30", "soon"):
            found = self.check(value="", kind="deadline", date=wrong, quote="Pay it by 14 September 2026.")
            self.assertEqual((found["kind"], found["date"]), ("fact", ""))

    def test_a_problem_keeps_the_sentence_that_explains_it(self):
        found = self.check(kind="problem", quote="I don't know how to fix this.")
        self.assertEqual(found["quote"]["text"], "My model fails on new data. I don't know how to fix this.")
        self.assertEqual(self.TEXT[found["quote"]["start"] :], found["quote"]["text"])

    def test_broken_json_keeps_the_complete_entries(self):
        self.assertEqual(parse_json_list('{"facts": [{"id": 1}, {"id": 2}, {"id"', "facts"), [{"id": 1}, {"id": 2}])
        self.assertEqual(parse_json_list("sorry", "facts"), [])
        self.assertEqual(parse_json_list('{"facts": null}', "facts"), [])

    def read(self, texts, replies):
        """replies: for each request, the ids that get a fact, and whether the reply is complete."""
        asked, replies = [], list(replies)

        def ask(prompt, models, *_):
            shown = [t for t in texts if t in prompt.to_messages()[1].content]
            asked.append(shown)
            ids, complete = replies.pop(0)
            return json.dumps({"facts": [{"id": i, "about": "x", "value": "", "quote": shown[i - 1]} for i in ids]}), complete

        with patch("src.briefing.facts.ask_patiently", ask):
            facts = read_facts([passage(text, index=n) for n, text in enumerate(texts)])
        return drop_repeats(facts), asked

    def test_skipped_passages_are_read_again(self):
        texts = ["Ann is 1.", "Bob is 2.", "Cat is 3."]
        facts, asked = self.read(texts, [([1], True), ([1, 2], True)])
        self.assertEqual(([f["quote"]["text"] for f in facts], asked[1:]), (texts, [texts[1:]]))
        facts, asked = self.read(texts, [([1], True), ([], True)])  # nothing there, so it stops asking
        self.assertEqual((len(facts), len(asked)), (1, 2))

    def test_a_reply_that_is_cut_off_continues_at_the_unfinished_passage(self):
        texts = ["Ann is 1.", "Bob is 2.", "Cat is 3."]
        facts, asked = self.read(texts, [([1, 2], False), ([1, 2], True)])
        self.assertEqual(([f["quote"]["text"] for f in facts], asked[1:]), (texts, [texts[1:]]))
        self.assertEqual(len(self.read(texts[:2], [([], False), ([1], True), ([1], True)])[0]), 2)

    def test_numbers(self):
        self.assertEqual(get_numbers("41,000 and 41 000 and 2.3 in 2026"), {"41000", "2.3", "2026"})


class CompareTest(unittest.TestCase):
    def test_same_value_is_still_compared_but_the_same_sentence_is_not(self):
        facts = [fact("a.md", "Take 10 mg once a day.", value="10 mg"), fact("b.md", "Take 10 mg twice a day.", value="10 mg"),
                 fact("c.md", "Take 10 mg once a day.", value="10 mg")]
        self.assertEqual(sorted(find_pairs(facts, np.ones((3, 2)) / 2**0.5)), [(0, 1), (1, 2)])

    def test_plans_on_the_same_day_are_compared(self):
        facts = [fact("a.md", "Exam", kind="event", date="2026-07-01"), fact("b.md", "Trip", kind="event", date="2026-07-01")]
        self.assertEqual(find_pairs(facts, np.eye(2)), [(0, 1)])

    def test_different_years_are_no_conflict(self):
        now, then = fact(quote="The fee is 5.", section="Handbook 2026"), fact(quote="In 2023 the fee was 4.")
        self.assertTrue(are_different_years(now, then))
        self.assertFalse(are_different_years(now, fact(quote="The fee is 6.", section="Notices 2025")))  # only headings differ
        self.assertTrue(are_different_years(fact(quote="It was 128."), fact(quote="In 2024 it was 141.")))  # history
        self.assertFalse(are_different_years(fact(quote="It is 128."), fact(quote="From 2090 it is 141.")))

    def test_an_excuse_needs_words_from_both_texts(self):
        a, b = fact(quote="Members pay 29."), fact(quote="Members under 18 pay 19.")
        self.assertTrue(has_proof({"proof_a": "Members pay", "proof_b": "under 18"}, a, b))
        self.assertFalse(has_proof({"proof_a": "maybe another year", "proof_b": "under 18"}, a, b))
        self.assertFalse(has_proof({"proof_a": "", "proof_b": "under 18"}, a, b))

    def test_an_explanation_about_another_sentence_is_dropped(self):
        a, b = fact(quote="The fee is 41,000."), fact(quote="Laundry costs 60.")
        self.assertFalse(is_confirmed("conflict", {"relation": "contradiction", "why": "41,000 or 46,000?"}, a, b))
        self.assertTrue(is_confirmed("conflict", {"relation": "contradiction", "why": "41 000 or 60?"}, a, b))

    def run_compare(self, sort, check, facts, known, alike=0.5):
        replies = [*([json.dumps({"pairs": [{"pair": 1, "verdict": sort}]})] if sort else []), *[json.dumps({"alerts": [{"alert": 1, **c}]}) for c in check]]
        prompts = []

        def ask(prompt, models, *_):
            prompts.append(prompt.to_string())
            return replies.pop(0), True

        with patch.object(compare, "ask_patiently", ask):
            return compare.compare_facts(facts, known, vectors=(np.ones((len(facts), 1)), np.full((len(facts), 1), alike))), prompts

    def test_unproven_excuse_is_asked_again_and_results_are_remembered(self):
        facts = [fact("a.md", "The fee is 5."), fact("b.md", "The fee is 6.")]
        known = {}
        excuse = {"relation": "different_case", "proof_a": "last year", "proof_b": "", "why": ""}
        real = {"relation": "contradiction", "title": "Fee", "why": "Document A says 5, document B says 6."}
        found, prompts = self.run_compare("conflict", [excuse, real], facts, known)
        self.assertEqual((found[0]["title"], found[0]["why"], len(prompts)), ("Fee", "a.md says 5, b.md says 6.", 3))
        self.assertEqual(self.run_compare("none", [], facts, known)[1], [])  # nothing is asked twice

    def test_the_same_subject_skips_the_sorting(self):
        real = {"relation": "contradiction", "title": "Fee", "why": "5 or 6?"}
        facts = [fact("a.md", "The fee is 5."), fact("b.md", "The fee is 6.")]
        found, prompts = self.run_compare(None, [real], facts, {}, alike=1)
        self.assertEqual((len(found), len(prompts)), (1, 1))

    def test_a_problem_and_its_explanation_are_a_link(self):
        facts = [fact("a.md", "Black spots, I don't know why.", kind="problem"), fact("b.md", "Black spots come from drought.")]
        solves = {"relation": "solves", "title": "Spots", "why": "Water it."}
        self.assertEqual(self.run_compare(None, [solves], facts, {}, alike=1)[0][0]["verdict"], "link")

    def test_one_date_in_two_notes_does_not_prove_another_conflict(self):
        a, b = (fact(f, "Launch: 3 May 2027.", kind="event", date="2027-05-03") for f in ("a.md", "b.md"))
        self.assertFalse(is_confirmed("conflict", {"relation": "contradiction", "why": "Priya or Tomas?"}, a, b))

    def test_a_clash_needs_two_events_on_one_day(self):
        exam, trip = (fact(f, q, kind="event", date="2026-07-01") for f, q in (("a.md", "Exam"), ("b.md", "Trip")))
        clash = {"relation": "clash", "title": "1 July", "why": "Exam and trip on one day."}
        self.assertEqual(len(self.run_compare(None, [clash], [exam, trip], {})[0]), 1)  # goes straight to the check
        self.assertFalse(is_confirmed("conflict", clash, exam, {**trip, "date": "2026-07-02"}))
        self.assertFalse(is_confirmed("conflict", clash, exam, {**trip, "kind": "deadline"}))

    def test_upcoming_dates(self):
        today = date(2026, 9, 1)
        facts = [fact(quote=q, date=d, kind="event") for q, d in (("late", "2026-12-24"), ("soon", "--09-03"), ("past", "2026-08-31"), ("today", "2026-09-01"))]
        self.assertEqual([(f["quote"]["text"], f["days"]) for f in get_upcoming(facts, today, 60)], [("today", 0), ("soon", 2)])
        self.assertEqual(next_date("--08-31", today), date(2027, 8, 31))
        self.assertEqual(next_date("--02-29", today), date(2028, 2, 29))


class ChangesTest(unittest.TestCase):
    def test_changed_added_and_removed_sentences(self):
        result = compare_versions("The fee is 41 rupees. The gate closes at 11 pm.\n\nCats are fine.",
                                  "The gate closes at\n11 pm.\n\nThe fee is 46 rupees.\n\nBring a towel to the pool.")
        self.assertEqual(result, {"changed": [{"old": "The fee is 41 rupees.", "new": "The fee is 46 rupees."}],
                                  "added": ["Bring a towel to the pool."], "removed": ["Cats are fine."]})
        self.assertEqual(split_sentences("..."), [])
        self.assertEqual(len(compare_versions("The fee is 4.", "The fee is 4.5.")["changed"]), 1)

    def test_answers_that_used_the_old_words_are_found(self):
        with tempfile.TemporaryDirectory() as folder:
            source = {"file_name": "a.md", "quotes": [{"text": "The fee is 41.", "start": 0}]}
            chat = [{"role": "user", "content": "Fee?"}, {"role": "assistant", "content": "41", "sources": [source]}]
            save_chat(get_chat_path(Path(folder), "20260101-100000-aaaaaa"), chat)
            self.assertEqual(find_outdated_answers("a.md", "The fee is 46.", Path(folder))[0]["question"], "Fee?")
            self.assertEqual(find_outdated_answers("a.md", "Now: the fee is 41.", Path(folder)), [])
            self.assertEqual(find_outdated_answers("b.md", "", Path(folder)), [])


class BriefingTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "briefing.json"
        self.passages = {"a.md": [passage("The fee is 5.")], "b.md": [passage("The fee is 6.", "b.md")]}

    def read(self, briefing, fail_after=None, tokens=1):
        read = []

        def facts(passages):
            if len(read) == fail_after:
                raise RuntimeError("limit")
            read.extend(p.metadata["file_name"] for p in passages)
            return [fact(p.metadata["file_name"], p.page_content) for p in passages]

        def compared(facts, known, progress, save):
            known["pair"] = {"verdict": "conflict", "files": ["a.md", "b.md"], "a": facts[0], "b": facts[1]}

        with patch.object(briefing_module, "read_facts", facts), patch.object(briefing_module, "compare_facts", compared), \
                patch.object(briefing_module, "group_passages", lambda p: group_passages(p, tokens)):
            briefing.read(self.passages, lambda share, text: None)
        return read

    def test_each_note_is_read_once_and_again_after_a_change(self):
        self.assertEqual(self.read(Briefing(self.path)), ["a.md", "b.md"])
        again = Briefing(self.path)
        self.assertEqual(again.sync(self.passages), [])
        self.assertEqual(len(again.get_findings("conflict", {"a.md", "b.md"})), 1)
        self.assertEqual(again.get_findings("conflict", {"a.md"}), [])  # one side is in another collection

        self.passages["b.md"] = [passage("The fee is 7.", "b.md")]
        self.assertEqual(again.sync(self.passages), ["b.md"])
        self.assertEqual(again.pairs, {})
        self.assertEqual(self.read(again), ["b.md"])

    def test_a_removed_note_leaves_nothing_behind(self):
        briefing = Briefing(self.path)
        self.read(briefing)
        briefing.add_change({"file": "b.md", "changed": [], "added": ["x"], "removed": [], "outdated": []})
        del self.passages["b.md"]
        briefing.sync(self.passages)
        self.assertNotIn("b.md", self.path.read_text(encoding="utf-8"))

    def test_an_interrupted_run_continues(self):
        briefing = Briefing(self.path)
        with self.assertRaises(RuntimeError):
            self.read(briefing, fail_after=1)
        again = Briefing(self.path)
        self.assertFalse(again.compared)
        self.assertEqual(self.read(again), ["b.md"])
        self.assertTrue(Briefing(self.path).compared)

    def test_small_notes_share_a_request_and_a_long_one_continues_in_the_middle(self):
        self.assertEqual(len(group_passages([p for pages in self.passages.values() for p in pages])), 1)
        self.passages = {"a.md": [passage(f"The fee is {n}.", index=n) for n in range(4)]}
        briefing = Briefing(self.path)
        with self.assertRaises(RuntimeError):
            self.read(briefing, fail_after=3)
        again = Briefing(self.path)
        self.assertEqual(again.sync(self.passages), ["a.md"])
        self.assertEqual(len(self.read(again)), 1)
        self.assertEqual((again.sync(self.passages), again.count_facts()), ([], 4))

    def test_dismissed_and_damaged(self):
        briefing = Briefing(self.path)
        self.read(briefing)
        briefing.dismiss("pair")
        self.assertEqual(Briefing(self.path).get_findings("conflict", {"a.md", "b.md"}), [])
        self.path.write_text("{broken", encoding="utf-8")
        self.assertEqual(Briefing(self.path).files, {})


if __name__ == "__main__":
    unittest.main()
