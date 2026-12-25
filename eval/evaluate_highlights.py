"""Check that the marked words on a PDF page are exactly the ones that prove the answer.

Uses made-up PDFs and real LLM calls (about one request per question):
    python -m eval.evaluate_highlights WORK_FOLDER

"exact" means every expected sentence or row is marked and nothing else is.
"""

import json
import sys
import textwrap
from pathlib import Path

import pypdfium2 as pdfium

from src.config import settings
from src.ingestion.pdf_view import place_quotes
from src.textmatch import letters_with_positions
from tests.make_pdf import make_pdf

CLINIC = [
    ("h", "Riverside Animal Clinic: Annual Report"),
    ("p", "The clinic opened in March 2011 in a former bakery on Mill Street. It started with two vets and one nurse, and it treated 640 animals in its first year. Today the team has nine people, and Dr. Lena Ortiz has led it since 2019. The building was extended twice, and the second extension added a recovery room with twelve beds."),
    ("p", "In 2025 the clinic treated 4,310 animals, which is 12 percent more than in the year before. Dogs were the largest group, followed by cats and rabbits. The most common reason for a visit was a vaccination, and the second most common was a dental problem. The average waiting time fell from 34 minutes to 21 minutes after online booking was introduced in May."),
    ("h", "Money"),
    ("t", "Year Income Costs Profit"), ("t", "2023 512000 488000 24000"), ("t", "2024 548000 531000 17000"), ("t", "2025 611000 570000 41000"),
    ("p", "The largest cost was staff, at 61 percent of all costs. A new X-ray machine was bought in August for 38,500 dollars, and it is expected to last ten years. The clinic has no debts, because the last loan was repaid in 2022."),
    ("h", "Rules for visitors"),
    ("t", "- Dogs must be on a lead in the waiting room."), ("t", "- Cats must be in a closed box."), ("t", "- Visits can be cancelled free of charge until 24 hours before."),
    ("p", "The emergency line is open every night from 8 pm to 6 am. A night visit costs 95 dollars more than a visit during the day. Owners who can't pay at once can spread the bill over six months without interest."),
]
CARD = [
    ("h", "Student result card (sample)"), ("t", "Name: Sample Student"), ("t", "Programme: BS Marine Biology"),
    ("h", "Term 1"), ("t", "Course Credits Grade Points"), ("t", "Ocean Chemistry 3 B+ 3.33"), ("t", "Statistics 4 A- 3.67"), ("t", "Field Methods 2 C+ 2.33"), ("t", "Term GPA: 3.26"),
    ("h", "Term 2"), ("t", "Course Credits Grade Points"), ("t", "Fish Ecology 3 A 4.00"), ("t", "Genetics 4 B 3.00"), ("t", "Scientific Writing 2 B- 2.67"), ("t", "Term GPA: 3.26"),
    ("t", "Cumulative GPA: 3.26"), ("t", "Status: Good standing"),
]
QUESTIONS = [
    ("How much did the X-ray machine cost?", ["A new X-ray machine was bought in August for 38,500 dollars, and it is expected to last ten years."]),
    ("Who leads the clinic?", ["Today the team has nine people, and Dr. Lena Ortiz has led it since 2019."]),
    ("What was the clinic's profit in 2024?", ["2024 548000 531000 17000"]),
    ("Until when can I cancel a visit for free?", ["Visits can be cancelled free of charge until 24 hours before."]),
    ("How did the average waiting time change, and why?", ["The average waiting time fell from 34 minutes to 21 minutes after online booking was introduced in May."]),
    ("How much more was the clinic's profit in 2025 than in 2023?", ["2023 512000 488000 24000", "2025 611000 570000 41000"]),
    ("Does the clinic have any debts?", ["The clinic has no debts, because the last loan was repaid in 2022."]),
    ("How many beds does the recovery room have?", ["The building was extended twice, and the second extension added a recovery room with twelve beds."]),
    ("What grade did the student get in Genetics?", ["Genetics 4 B 3.00"]),
    ("What is the student's cumulative GPA?", ["Cumulative GPA: 3.26"]),
    ("raat ko clinic jane par kitne paise zyada lagte hain?", ["A night visit costs 95 dollars more than a visit during the day."]),
    ("What was the term GPA in term 2?", ["Term GPA: 3.26"]),
]


def lay_out(items: list[tuple[str, str]]) -> list[list[tuple[int, int, int, str]]]:
    """Place headings, wrapped paragraphs (p) and single lines (t) on pages."""
    pages, y = [[]], 780
    for kind, text in items:
        for line in textwrap.wrap(text, 88) if kind == "p" else [text]:
            if y < 80:
                pages, y = [*pages, []], 780
            pages[-1].append((60, y, 15 if kind == "h" else 11, line))
            y -= 16
        y -= {"h": 6, "p": 10, "t": 0}[kind]
    return pages


def marked_words(folder: Path, source: dict) -> list[str]:
    page = pdfium.PdfDocument(folder / source["file_name"])[source["page"] - 1].get_textpage()
    text = page.get_text_range().replace("\r", " ")
    if source["file_name"] == "result_card.pdf":  # "Term GPA: 3.26" is there twice, so also show which one it is
        print("    places:", [start for start, _ in place_quotes(text, source["text"], source["quotes"])], "term 2 starts at", text.find("Term 2"))
    return [" ".join(text[start:end].split()) for start, end in place_quotes(text, source["text"], source["quotes"])]


def main(work: Path) -> None:
    settings.raw_data_dir, settings.chroma_dir = work / "raw", work / "chroma"
    settings.raw_data_dir.mkdir(parents=True, exist_ok=True)
    for name, items in (("clinic_report.pdf", CLINIC), ("result_card.pdf", CARD)):
        (settings.raw_data_dir / name).write_bytes(make_pdf(lay_out(items)))

    from src.generation.rag import answer_question
    from src.ingestion.loader import load_documents
    from src.ingestion.splitter import split_documents
    from src.ingestion.store import get_vector_store, index_chunks
    from src.retrieval.retriever import get_retriever

    index_chunks(get_vector_store(), split_documents(load_documents()))
    retriever, exact, complete, rows = get_retriever(), 0, 0, []
    for question, expected in QUESTIONS:
        result = answer_question(question, retriever)
        marks = [mark for source in result["sources"] for mark in marked_words(settings.raw_data_dir, source)]
        same = {letters_with_positions(m)[0] for m in marks}, {letters_with_positions(e)[0] for e in expected}
        exact += same[0] == same[1]
        complete += same[1] <= same[0]
        rows.append({"question": question, "answer": result["answer"], "marked": marks, "exact": same[0] == same[1]})
        print("EXACT " if same[0] == same[1] else "DIFFERS", question, "\n    ", result["answer"][:160].replace("\n", " "), "\n    marked:", marks, flush=True)
    print(f"\nexact: {exact} of {len(QUESTIONS)}, contains the proof: {complete} of {len(QUESTIONS)}")
    (work / "highlights.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main(Path(sys.argv[1]))
