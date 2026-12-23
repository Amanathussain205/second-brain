import tempfile
import unittest
import zipfile
from pathlib import Path

from src.ingestion.docx_reader import read_docx_text
from src.ingestion.errors import DocumentError
from src.ingestion.loader import load_file
from src.ingestion.splitter import split_documents

NS = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
STYLES = f"""<w:styles {NS}>
<w:style w:styleId="Titel"><w:name w:val="Title"/></w:style>
<w:style w:styleId="berschrift1"><w:name w:val="heading 1"/></w:style>
</w:styles>"""


def p(text: str, style: str = "", listed: bool = False) -> str:
    properties = f'<w:pStyle w:val="{style}"/>' if style else ""
    properties += '<w:numPr><w:numId w:val="1"/></w:numPr>' if listed else ""
    return f"<w:p><w:pPr>{properties}</w:pPr><w:r><w:t>{text}</w:t></w:r></w:p>"


def make_docx(path: Path, body: str, prefix: str = "") -> Path:
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("word/document.xml", f"{prefix}<w:document {NS}><w:body>{body}</w:body></w:document>")
        archive.writestr("word/styles.xml", STYLES)
    return path


class DocxTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "a.docx"

    def read(self, body: str) -> str:
        return read_docx_text(make_docx(self.path, body))

    def test_headings_lists_and_plain_text(self):
        text = self.read(p("Plan", "Titel") + p("Goals", "berschrift1") + p("# not a heading") + p("First", listed=True))
        self.assertEqual(text, "# Plan\n\n# Goals\n\n\\# not a heading\n\n- First")

    def test_table_rows_stay_together(self):
        def cell(text):
            return f"<w:tc>{p(text)}</w:tc>"
        table = f"<w:tbl><w:tr>{cell('Course')}{cell('Grade')}</w:tr><w:tr>{cell('AI')}{cell('A')}</w:tr></w:tbl>"
        self.assertEqual(self.read(table), "| Course | Grade |\n| AI | A |")

    def test_split_words_and_line_breaks_are_joined_correctly(self):
        body = "<w:p><w:r><w:t>Hel</w:t></w:r><w:r><w:t>lo</w:t><w:br/><w:t>you</w:t></w:r></w:p>"
        self.assertEqual(self.read(body), "Hello\nyou")

    def test_deleted_text_is_left_out_and_inserted_text_is_kept(self):
        body = "<w:p><w:del><w:r><w:delText>old</w:delText></w:r></w:del><w:ins><w:r><w:t>new</w:t></w:r></w:ins></w:p>"
        self.assertEqual(self.read(body), "new")

    def test_chunks_know_their_section(self):
        make_docx(self.path, p("Goals", "berschrift1") + p("Ship it") + p("Risks", "berschrift1") + p("Delay"))
        self.assertEqual([c.metadata["h1"] for c in split_documents(load_file(self.path))], ["Goals", "Risks"])

    def test_unusable_files_explain_why(self):
        self.path.write_bytes(b"\xd0\xcf\x11\xe0 old word")
        with self.assertRaisesRegex(DocumentError, "old .doc"):
            read_docx_text(self.path)
        self.path.write_bytes(b"not a zip")
        with self.assertRaisesRegex(DocumentError, "damaged"):
            read_docx_text(self.path)
        with self.assertRaisesRegex(DocumentError, "No text"):
            self.read(p(""))
        with self.assertRaisesRegex(DocumentError, "damaged"):
            read_docx_text(make_docx(self.path, p("x"), prefix='<!DOCTYPE x [<!ENTITY a "b">]>'))


if __name__ == "__main__":
    unittest.main()
