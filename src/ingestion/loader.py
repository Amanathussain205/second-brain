"""Step 1 of ingestion: turn files in data/raw into LangChain Documents."""

import logging
from pathlib import Path

from langchain_core.documents import Document
from pypdf import PdfReader
from pypdf.errors import DependencyError, FileNotDecryptedError, PyPdfError, WrongPasswordError

from src.config import settings
from src.ingestion.docx_reader import read_docx_text
from src.ingestion.errors import DocumentError

logger = logging.getLogger(__name__)


def read_text_file(path: Path) -> list[Document]:
    """Read a plain-text or Markdown file as one Document (keeps # headings intact)."""
    return [Document(page_content=path.read_text(encoding="utf-8-sig"))]  # -sig drops the hidden mark Notepad may add


def read_pdf_file(path: Path) -> list[Document]:
    """Read a PDF as one Document per page, so answers can cite the page number."""
    try:
        with PdfReader(path) as reader:
            pages = [page.extract_text() for page in reader.pages]
    except (FileNotDecryptedError, WrongPasswordError, DependencyError) as error:
        raise DocumentError("This PDF is locked. Save a copy without a password and try again.") from error
    except PyPdfError as error:
        raise DocumentError("This PDF is damaged or isn't a real PDF.") from error

    docs = []
    for number, text in enumerate(pages, start=1):
        # Broken fonts can produce characters that can't be stored or sent to a model.
        text = text.replace("\x00", "").encode("utf-8", errors="ignore").decode("utf-8")
        if text.strip():
            docs.append(Document(page_content=text, metadata={"page": number}))

    if not docs:
        raise DocumentError("No text was found in this PDF. Scanned pages are images, which can't be read yet.")
    if len(docs) < len(pages):
        logger.warning("%s: %d of %d pages have no text", path.name, len(pages) - len(docs), len(pages))
    return docs


def read_docx_file(path: Path) -> list[Document]:
    """Read a Word file as one Document, with its headings as Markdown headings."""
    return [Document(page_content=read_docx_text(path))]


# File extension -> reader function.
LOADERS = {
    ".md": read_text_file,
    ".txt": read_text_file,
    ".pdf": read_pdf_file,
    ".docx": read_docx_file,
}


def load_file(path: Path) -> list[Document]:
    """Load one file and attach our own metadata to every Document it yields."""
    reader = LOADERS[path.suffix.lower()]
    docs = reader(path)

    for doc in docs:
        doc.metadata.update(
            {
                "source": str(path),
                "file_name": path.name,
                "file_type": path.suffix.lower().lstrip("."),
            }
        )
    return docs


def load_documents(data_dir: Path | None = None) -> list[Document]:
    """Load every supported file under data_dir. Bad files are logged and skipped."""
    data_dir = data_dir or settings.raw_data_dir
    if not data_dir.exists():
        raise FileNotFoundError(f"Data folder not found: {data_dir}")

    documents: list[Document] = []
    for path in sorted(data_dir.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix.lower() not in LOADERS:
            logger.warning("Skipping unsupported file: %s", path.name)
            continue
        try:
            documents.extend(load_file(path))
        except Exception:
            logger.exception("Failed to load %s", path.name)

    logger.info("Loaded %d documents from %s", len(documents), data_dir)
    return documents


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for doc in load_documents():
        print(doc.metadata["file_name"], "|", len(doc.page_content), "chars")
