import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.config import settings
from src.ingestion.errors import DocumentError
from src.ingestion.pdf_view import draw_page, find_pdf, place_quotes
from tests.make_pdf import make_pdf

PAGE = [(60, 780, 18, "Garden report"), (60, 740, 11, "Tomatoes need six hours of sun."),
        (60, 720, 11, "Water them early in the morning."), (60, 300, 11, "Basil likes warm soil.")]


def yellow_rows(image):
    """Rows of the picture that have marked pixels, as a share of its height."""
    small = image.resize((image.width // 4, image.height // 4))
    pixels = small.load()
    rows = [y for y in range(small.height) if any(pixels[x, y][2] < 170 and pixels[x, y][0] > 220 for x in range(small.width))]
    return [r / small.height for r in rows]


def quotes(*texts):
    return [{"text": text, "start": 0} for text in texts]


class PdfViewTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        self.raw = Path(folder.name)
        patcher = patch.dict(settings.__dict__, raw_data_dir=self.raw)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.pdf = self.raw / "garden.pdf"
        self.pdf.write_bytes(make_pdf([[(60, 700, 11, "Cover")], PAGE]))

    TEXT = "\n".join(item[3] for item in PAGE)

    def test_marks_only_the_quote(self):
        image, marked = draw_page(self.pdf, 2, self.TEXT, quotes("Water them early in the morning."))
        rows = yellow_rows(image)
        self.assertEqual(marked, 1)
        self.assertGreater(min(rows), 1 - 738 / 842)  # the line above, at 740, stays white
        self.assertLess(max(rows), 1 - 710 / 842)

    def test_rotated_page(self):
        self.pdf.write_bytes(make_pdf([PAGE], rotate=90))
        image, marked = draw_page(self.pdf, 1, self.TEXT, quotes("Basil likes warm soil."))
        self.assertTrue(marked and image.width > image.height)
        self.assertTrue(yellow_rows(image))

    def test_unknown_or_no_quote_marks_nothing(self):
        for wanted in (quotes("Something else entirely"), []):
            image, marked = draw_page(self.pdf, 2, self.TEXT, wanted)
            self.assertEqual((marked, yellow_rows(image)), (0, []))

    def test_repeated_words_are_marked_in_the_right_passage(self):
        page = "Oak section\nHeight is 9 m.\nLeaves fall late.\n\nElm section\nHeight is 9 m.\nLeaves fall early."
        start, _ = place_quotes(page, "Elm section\nHeight is 9 m.\nLeaves fall early.", [{"text": "Height is 9 m.", "start": 12}])[0]
        self.assertGreater(start, page.index("Elm"))

    def test_find_pdf(self):
        self.assertEqual(find_pdf("garden.pdf::3"), self.pdf.resolve())
        self.assertEqual(find_pdf("Old folder/garden.pdf::0"), self.pdf.resolve())
        (self.raw / "a.md").write_text("x")
        for bad in ("gone.pdf::1", "../../secret.pdf::1", "a.md::0"):
            with self.assertRaises(DocumentError):
                find_pdf(bad)

    def test_page_out_of_range_and_damaged_file(self):
        with self.assertRaises(DocumentError):
            draw_page(self.pdf, 9, "x", [])
        self.pdf.write_bytes(b"not a pdf")
        with self.assertRaises(DocumentError):
            draw_page(self.pdf, 1, "x", [])


if __name__ == "__main__":
    unittest.main()
