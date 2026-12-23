"""Uses temporary folders and fake embeddings, so it needs neither Ollama nor your notes."""

import io
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from langchain_chroma import Chroma
from langchain_core.embeddings import DeterministicFakeEmbedding
from pypdf import PdfWriter

from src.config import settings
from src.generation.rag import get_location
from src.ingestion.documents import (
    DocumentError,
    add_document,
    clean_file_name,
    list_documents,
    remove_document,
)

LONG_NOTE = b"# Title\n\n## One\n" + b"first words " * 200 + b"\n\n## Two\nsecond part"



def make_pdf(*pages: str, password: str | None = None) -> bytes:
    """Build a small PDF by hand. An empty string makes a page without text, like a scan."""
    kids = " ".join(f"{4 + 2 * i} 0 R" for i in range(len(pages)))
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    for i, text in enumerate(pages):
        content = f"BT /F1 12 Tf 72 700 Td ({text}) Tj ET" if text else ""
        objects.append(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {5 + 2 * i} 0 R >>"
        )
        objects.append(f"<< /Length {len(content)} >>\nstream\n{content}\nendstream")

    pdf, offsets = "%PDF-1.4\n", []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(pdf))
        pdf += f"{number} 0 obj\n{body}\nendobj\n"
    start = len(pdf)
    pdf += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n"
    pdf += "".join(f"{offset:010d} 00000 n \n" for offset in offsets)
    pdf += f"trailer << /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{start}\n%%EOF"
    if password is None:
        return pdf.encode("latin-1")

    writer = PdfWriter(clone_from=io.BytesIO(pdf.encode("latin-1")))
    writer.encrypt(password, algorithm="RC4-128")
    output = io.BytesIO()
    writer.write(output)
    return output.getvalue()


class DocumentsTest(unittest.TestCase):
    def setUp(self):
        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        self.addCleanup(setattr, settings, "raw_data_dir", settings.raw_data_dir)
        settings.raw_data_dir = self.raw = root / "raw"
        self.addCleanup(setattr, settings, "notes_cache_file", settings.notes_cache_file)
        settings.notes_cache_file = root / "summary_notes.json"
        self.store = Chroma(
            collection_name=f"test_{root.name.lower().strip('_')}_x",
            embedding_function=DeterministicFakeEmbedding(size=8),
        )
        self.addCleanup(self.store.delete_collection)

    def texts(self) -> str:
        return " ".join(self.store.get()["documents"])

    def test_add_saves_and_indexes(self):
        count = add_document(self.store, "a.md", LONG_NOTE)
        self.assertGreater(count, 1)
        self.assertEqual(list_documents(self.store), {"a.md": count})
        self.assertEqual((self.raw / "a.md").read_bytes(), LONG_NOTE)

    def test_replace_needs_permission_and_leaves_no_old_chunks(self):
        add_document(self.store, "a.md", LONG_NOTE)
        with self.assertRaises(DocumentError):
            add_document(self.store, "a.md", b"new text")
        self.assertIn("first words", self.texts())
        add_document(self.store, "a.md", b"new text", replace=True)
        self.assertEqual(self.texts(), "new text")

    def test_failed_embedding_keeps_the_old_version(self):
        add_document(self.store, "a.md", b"old text")
        with patch.object(DeterministicFakeEmbedding, "embed_documents", side_effect=ConnectionError):
            with self.assertRaises(ConnectionError):
                add_document(self.store, "a.md", b"new text", replace=True)
        self.assertEqual(self.texts(), "old text")
        self.assertEqual((self.raw / "a.md").read_bytes(), b"old text")
        self.assertEqual([p.name for p in self.raw.parent.iterdir()], ["raw"])

    def test_same_content_under_another_name_is_refused(self):
        add_document(self.store, "a.md", b"text")
        with self.assertRaisesRegex(DocumentError, "a.md"):
            add_document(self.store, "b.md", b"text")

    def test_unusable_files_are_refused(self):
        for name, data in [("a.exe", b"x"), ("a.md", b"  \n"), ("a.txt", b"\xff\xfe\x00"), ("con.md", b"x"), (".md", b"x")]:
            with self.subTest(name), self.assertRaises(DocumentError):
                add_document(self.store, name, data)
        self.assertEqual(list_documents(self.store), {})

    def test_pdf_chunks_keep_their_page_and_have_unique_ids(self):
        count = add_document(self.store, "a.pdf", make_pdf("alpha " * 300, "", "gamma"))
        found = self.store.similarity_search("x", k=count)
        self.assertEqual({get_location(d) for d in found}, {"page 1", "page 3"})
        self.assertEqual(sorted(d.metadata["chunk_index"] for d in found), list(range(count)))
        self.assertGreater(count, 2)

    def test_unreadable_pdfs_explain_why(self):
        cases = {"No text": make_pdf(""), "locked": make_pdf("x", password="p"), "damaged": b"not a pdf"}
        for message, data in cases.items():
            with self.subTest(message), self.assertRaisesRegex(DocumentError, message):
                add_document(self.store, "a.pdf", data)

    def test_too_large_file_is_refused(self):
        with self.assertRaisesRegex(DocumentError, "larger"):
            add_document(self.store, "a.txt", b"x" * (settings.max_upload_mb * 1024 * 1024 + 1))

    def test_file_name_cannot_leave_the_folder(self):
        self.assertEqual(clean_file_name("../../evil.md"), "evil.md")
        self.assertEqual(clean_file_name(r"C:\x\evil.md"), "evil.md")
        with self.assertRaises(DocumentError):
            remove_document(self.store, "../other.md")

    def test_remove_clears_the_index_and_keeps_the_file(self):
        add_document(self.store, "a.md", b"text")
        remove_document(self.store, "a.md")
        self.assertEqual(list_documents(self.store), {})
        self.assertFalse((self.raw / "a.md").exists())
        self.assertEqual([p.read_bytes() for p in (self.raw.parent / "removed").iterdir()], [b"text"])


if __name__ == "__main__":
    unittest.main()
