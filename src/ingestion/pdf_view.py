"""Draw a PDF page with the exact words behind an answer marked in yellow.

The index stores text, not positions, so the words are searched on the page again.
pypdf extracted the text and PDFium draws the page, and the two differ in spaces, line
breaks and ligatures. Only letters and digits are compared (see textmatch.py). PDFium
knows where each character is drawn.
"""

import ctypes
import threading
from pathlib import Path

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c
from PIL import Image, ImageChops, ImageDraw

from src.config import settings
from src.ingestion.errors import DocumentError
from src.textmatch import find_all, whole_sentence

PAGE_WIDTH = 1400  # pixels; sharp enough to read when zoomed in
YELLOW = (255, 236, 110)
_lock = threading.Lock()  # PDFium can't be used by two threads at once, and Streamlit uses several


def place_quotes(page: str, passage: str, quotes: list[dict]) -> list[tuple[int, int]]:
    """Where each quote is on the page. quotes are {"text", "start"}, start being its place in the passage.

    The same words can be on the page several times. Lines that are there only once show how
    far the passage is shifted, so the copy nearest to the expected place is the right one.
    """
    shifts, offset = {}, 0  # place in the passage -> how much further it is on the page
    for line in passage.splitlines(keepends=True):
        spans = find_all(page, line)
        if len(spans) == 1:
            shifts[offset] = spans[0][0] - offset
        offset += len(line)

    places = []
    for quote in quotes:
        spans = find_all(page, quote["text"])
        if spans:
            start = quote["start"]
            expected = start + (shifts[min(shifts, key=lambda place: abs(place - start))] if shifts else 0)
            places.append(whole_sentence(page, *min(spans, key=lambda span: abs(span[0] - expected))))
    return places


def find_pdf(chunk_id: str) -> Path:
    """The PDF a passage came from, also after it was moved to another collection."""
    root = settings.raw_data_dir.resolve()
    path = (root / chunk_id.rpartition("::")[0]).resolve()
    if not path.is_file():
        path = next((p for p in root.rglob("*") if p.is_file() and p.name == path.name), path)
    if not path.is_relative_to(root) or path.suffix.lower() != ".pdf" or not path.is_file():
        raise DocumentError("This PDF is no longer in your notes.")
    return path


def draw_page(path: Path, page_number: int, passage: str, quotes: list[dict]) -> tuple[Image.Image, int]:
    """Return the page as an image, and how many of the quotes were found and marked."""
    with _lock:
        try:
            pdf = pdfium.PdfDocument(path)
        except pdfium.PdfiumError as error:
            raise DocumentError("This PDF can't be opened.") from error
        try:
            if not 1 <= page_number <= len(pdf):
                raise DocumentError("This page is no longer in the PDF.")
            page = pdf[page_number - 1]
            text_page = page.get_textpage()
            text = "".join(
                chr(pdfium_c.FPDFText_GetUnicode(text_page, i) or 32) for i in range(text_page.count_chars())
            )
            places = place_quotes(text, passage, quotes)
            boxes = []
            for start, end in places:
                for i in range(text_page.count_rects(start, end - start)):
                    left, top, right, bottom = (ctypes.c_double() for _ in range(4))
                    pdfium_c.FPDFText_GetRect(text_page, i, left, top, right, bottom)
                    boxes.append((left.value, top.value, right.value, bottom.value))

            bitmap = page.render(scale=PAGE_WIDTH / page.get_width())
            to_pixels = bitmap.get_posconv(page).to_bitmap  # also handles rotated and cropped pages
            image = bitmap.to_pil().convert("RGB").copy()
            marks = Image.new("RGB", image.size, "white")
            draw = ImageDraw.Draw(marks)
            for left, top, right, bottom in boxes:
                (x1, y1), (x2, y2) = to_pixels(left, top), to_pixels(right, bottom)
                draw.rectangle((min(x1, x2) - 3, min(y1, y2) - 4, max(x1, x2) + 3, max(y1, y2) + 4), fill=YELLOW)
            return ImageChops.multiply(image, marks), len(places)  # like a real marker: text stays black
        finally:
            pdf.close()
