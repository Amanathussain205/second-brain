"""Step 2 of ingestion: split loaded Documents into retrieval-sized chunks.

Two passes:
1. Markdown and Word files are cut at their # / ## / ### headings, so each piece is one
   section and remembers which section it came from (in metadata).
2. Any piece still longer than chunk_size is cut again by size.
"""

import logging
from collections import Counter

from langchain_core.documents import Document
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

from src.config import settings

logger = logging.getLogger(__name__)

HEADERS_TO_SPLIT_ON = [("#", "h1"), ("##", "h2"), ("###", "h3")]


def split_by_headers(doc: Document) -> list[Document]:
    """Cut one Markdown Document into sections, keeping the file's metadata."""
    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=HEADERS_TO_SPLIT_ON,
        strip_headers=False,  # keep the heading text inside the chunk too
    )
    sections = header_splitter.split_text(doc.page_content)

    # split_text only returns header metadata, so copy the file metadata back in.
    for section in sections:
        section.metadata = {**doc.metadata, **section.metadata}
    return sections


def split_documents(docs: list[Document]) -> list[Document]:
    """Split every Document into chunks no longer than settings.chunk_size characters."""
    size_splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )

    chunks: list[Document] = []
    chunks_per_file: Counter[str] = Counter()  # a PDF is several Documents, one per page
    for doc in docs:
        sections = split_by_headers(doc) if doc.metadata.get("file_type") in ("md", "docx") else [doc]
        doc_chunks = size_splitter.split_documents(sections)

        # Position of each chunk inside its file: needed for stable IDs in step 4.
        for chunk in doc_chunks:
            source = chunk.metadata["source"]
            chunk.metadata["chunk_index"] = chunks_per_file[source]
            chunks_per_file[source] += 1
        chunks.extend(doc_chunks)

    logger.info("Split %d documents into %d chunks", len(docs), len(chunks))
    return chunks


if __name__ == "__main__":
    from src.ingestion.loader import load_documents

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    chunks = split_documents(load_documents())

    sizes = [len(c.page_content) for c in chunks]
    print(f"{len(chunks)} chunks | min {min(sizes)} | max {max(sizes)} | avg {sum(sizes) // len(sizes)} chars")
    print("\nExample chunk metadata:", chunks[5].metadata)
    print("Example chunk text:\n", chunks[5].page_content[:300], "...")
