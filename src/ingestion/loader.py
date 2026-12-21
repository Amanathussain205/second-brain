"""Step 1 of ingestion: turn files in data/raw into LangChain Documents."""

import logging
from pathlib import Path

from langchain_core.documents import Document

from src.config import settings

logger = logging.getLogger(__name__)


def read_text_file(path: Path) -> list[Document]:
    """Read a plain-text or Markdown file as one Document (keeps # headings intact)."""
    return [Document(page_content=path.read_text(encoding="utf-8"))]


# File extension -> reader function. Adding PDF/DOCX later = one new line here.
LOADERS = {
    ".md": read_text_file,
    ".txt": read_text_file,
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
