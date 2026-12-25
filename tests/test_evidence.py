import unittest

from src.generation.evidence import find_evidence, hide_evidence, split_evidence
from src.textmatch import find_all, whole_sentence

PROSE = (
    "The garden opened in 1998 and was paid for by the city council after\n"
    "a long debate. It has 42 trees, which volunteers water every morning in\n"
    "Summer months. Entry is free."
)
TABLE = "Term GPA Credits\nT1 2.91 16\nT2 3.27 18\nTotal 3.10 34"


def widen(text, quote):
    start, end = find_all(text, quote)[0]
    return text[start:end] and text[slice(*whole_sentence(text, start, end))]


class WholeSentenceTest(unittest.TestCase):
    def test_a_part_becomes_the_complete_sentence_and_no_more(self):
        self.assertEqual(widen(PROSE, "paid for by the city"), PROSE[: PROSE.index(" It has")])
        self.assertEqual(widen(PROSE, "42 trees"), PROSE[PROSE.index("It has") : PROSE.index(" Entry")])
        self.assertEqual(widen(PROSE, "Entry is free"), "Entry is free.")

    def test_a_table_cell_becomes_its_row(self):
        self.assertEqual(widen(TABLE, "3.27"), "T2 3.27 18")
        self.assertEqual(widen("| a | 5 |\n| b | 7 |", "b | 7"), "| b | 7 |")

    def test_decimals_and_windows_line_breaks(self):
        self.assertEqual(widen("It is 9.5 kg. Next.", "is 9.5"), "It is 9.5 kg.")
        self.assertEqual(widen("Title\r\nIt is red.\r\nEnd", "red"), "It is red.")

    def test_numbers_are_not_found_inside_other_numbers(self):
        self.assertEqual(find_all(TABLE, "27"), [])
        self.assertEqual(find_all("1,149 dollars", "149"), [])
        self.assertEqual(find_all("a cat", "at"), [])

    def test_urdu(self):
        self.assertEqual(widen("یہ کتاب ہے۔ قیمت 500 روپے ہے۔", "500"), "قیمت 500 روپے ہے۔")


class EvidenceTest(unittest.TestCase):
    def test_block_is_split_off(self):
        answer, quotes = split_evidence('Free [1].\n\n```evidence\n[1] "Entry is free."\n[2] T2 3.27 18\n[2] T1 2.91 16\n```')
        self.assertEqual(answer, "Free [1].")
        self.assertEqual(quotes, {1: ["Entry is free."], 2: ["T2 3.27 18", "T1 2.91 16"]})

    def test_nothing_of_the_block_flashes_while_typing(self):
        full = "Free [1].\n\n```evidence\n[1] Entry is free.\n```"
        for end in range(9, len(full) + 1):
            self.assertEqual(hide_evidence(full[:end]).strip(), "Free [1].")
        self.assertIn("```python", hide_evidence("Code:\n```python\nx"))

    def test_invented_quote_is_replaced_by_the_best_line(self):
        self.assertEqual(find_evidence(TABLE, "Term 2 had 3.27 [1].", 1, ["The GPA was great"]), [{"text": "T2 3.27 18", "start": TABLE.index("T2")}])
        self.assertEqual(find_evidence(TABLE, "Bananas [1].", 1, []), [])

    def test_quote_in_other_spacing_is_kept_in_the_sources_words(self):
        self.assertEqual(find_evidence(PROSE, "", 1, ["entry is  free"])[0]["text"], "Entry is free.")

    def test_repeated_words_are_taken_from_the_right_section(self):
        card = "Term 1\nMaths A\nGPA: 3.26\nTerm 2\nArt B\nGPA: 3.26"
        for term, place in (("1", card.index("GPA")), ("2", card.rindex("GPA"))):
            self.assertEqual(find_evidence(card, f"In term {term} it was 3.26 [1].", 1, ["GPA: 3.26"])[0]["start"], place)


if __name__ == "__main__":
    unittest.main()
