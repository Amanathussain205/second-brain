"""Run from the project root: python -m unittest discover -s tests -t ."""

import unittest

from langchain_core.documents import Document

from src.generation.citations import clean_citations
from src.generation.rag import PROMPT, format_context


class CleanCitationsTest(unittest.TestCase):
    def test_valid_citations_are_kept(self):
        self.assertEqual(clean_citations("A [1]. B [3].", 4), ("A [1]. B [3].", {1, 3}, set()))

    def test_citation_to_missing_source_is_removed(self):
        answer, valid, invalid = clean_citations("Split it up [1]. Then merge [12].", 4)
        self.assertEqual(answer, "Split it up [1]. Then merge.")
        self.assertEqual((valid, invalid), ({1}, {12}))

    def test_grouped_and_alternative_brackets(self):
        self.assertEqual(clean_citations("A [1, 9]. B 【2】.", 4), ("A [1]. B [2].", {1, 2}, {9}))

    def test_zero_is_not_a_source(self):
        self.assertEqual(clean_citations("A [0].", 4), ("A.", set(), {0}))

    def test_code_is_left_alone(self):
        text = "Use `items[9]` [1].\n```\nx = a[7]\n```"
        self.assertEqual(clean_citations(text, 4), (text, {1}, set()))


class PromptTest(unittest.TestCase):
    def test_section_number_is_not_in_the_label(self):
        doc = Document("text", metadata={"file_name": "a.md", "h2": "12. Choosing techniques"})
        self.assertIn('<source id="1" file="a.md" section="Choosing techniques">', format_context([doc]))

    def test_section_number_is_not_in_the_text(self):
        doc = Document("## 12. Choosing\n1. First step", metadata={"file_name": "a.md"})
        self.assertIn("## Choosing\n1. First step", format_context([doc]))

    def test_notes_with_braces_do_not_break_the_prompt(self):
        messages = PROMPT.format_messages(context="{not_a_variable}", question="q")
        self.assertIn("{not_a_variable}", messages[0].content)


class CitationRangeTest(unittest.TestCase):
    def test_ranges_become_single_citations(self):
        self.assertEqual(clean_citations("A [2-4]. B [1, 3\u20114].", 4), ("A [2][3][4]. B [1][3][4].", {1, 2, 3, 4}, set()))
        self.assertEqual(clean_citations("A [3-5].", 4)[1:], ({3, 4}, {5}))


if __name__ == "__main__":
    unittest.main()
