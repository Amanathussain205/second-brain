"""Step 4 of ingestion: save chunks + their vectors in a persistent Chroma collection.

Re-running ingestion is safe (idempotent):
- every chunk gets a fixed ID built from its file path and chunk_index, and
- when a file is (re)indexed, all of its old chunks are deleted, so a file
  that shrinks from 12 chunks to 9 leaves no stale leftovers behind.
Embedding runs before the delete, so if Ollama fails the old chunks survive.

Every embedding model has its own collection, because vectors from two models can't
be compared: the numbers mean different things. upgrade_index() moves the notes over.
"""

import logging
import re
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document

from src.config import settings
from src.ingestion.embedder import get_embeddings

logger = logging.getLogger(__name__)


def index_name() -> str:
    """The collection for the current embedding model."""
    model = re.sub(r"[^a-z0-9]+", "-", settings.embedding_model.lower()).strip("-")
    return f"{settings.collection_name}-{model}"


def get_vector_store() -> Chroma:
    """Open (or create) the on-disk Chroma collection used by ingestion and retrieval."""
    return Chroma(
        collection_name=index_name(),
        embedding_function=get_embeddings(),
        persist_directory=str(settings.chroma_dir),
        collection_metadata={"hnsw:space": "cosine"},  # compare by angle, like step 3
    )


def make_chunk_id(chunk: Document) -> str:
    """Stable ID: same file + same position -> same ID on every run."""
    relative_path = Path(chunk.metadata["source"]).relative_to(settings.raw_data_dir)
    return f"{relative_path.as_posix()}::{chunk.metadata['chunk_index']}"


def index_chunks(store: Chroma, chunks: list[Document]) -> None:
    """Replace each file's chunks in the store with the freshly split ones."""
    chunks_by_source: dict[str, list[Document]] = defaultdict(list)
    for chunk in chunks:
        chunks_by_source[chunk.metadata["source"]].append(chunk)

    for source, file_chunks in chunks_by_source.items():
        texts = [c.page_content for c in file_chunks]
        vectors = store.embeddings.embed_documents(texts)

        old_ids = store.get(where={"source": source}, include=[])["ids"]
        if old_ids:
            store.delete(ids=old_ids)

        # LangChain's add_documents would embed again, so write to the collection directly.
        store._collection.add(
            ids=[make_chunk_id(c) for c in file_chunks],
            documents=texts,
            embeddings=vectors,
            metadatas=[c.metadata for c in file_chunks],
        )
        logger.info(
            "Indexed %s: removed %d old chunks, added %d",
            Path(source).name, len(old_ids), len(file_chunks),
        )


def upgrade_index(store: Chroma, progress: Callable[[int, int], None] = lambda done, total: None) -> int:
    """Index the notes again if they were indexed with a different embedding model.

    Returns the number of files indexed. The old index is deleted only when every file is
    done, so after an interruption the next run continues with the files that are left.
    """
    from src.ingestion.loader import load_file
    from src.ingestion.splitter import split_documents

    current = store._collection.name
    old = [c for c in store._client.list_collections()
           if c.name != current and (c.name == settings.collection_name or c.name.startswith(f"{settings.collection_name}-"))]
    if not old:
        return 0

    def sources(collection) -> set[str]:
        return {m["source"] for m in collection.get(include=["metadatas"])["metadatas"]}

    waiting = sorted(set().union(*map(sources, old)) - sources(store._collection))
    for done, source in enumerate(waiting):
        progress(done, len(waiting))
        if not Path(source).exists():
            logger.warning("Not indexed again, because the file is gone: %s", Path(source).name)
            continue
        index_chunks(store, split_documents([d for d in load_file(Path(source)) if d.page_content.strip()]))
    for collection in old:
        store._client.delete_collection(collection.name)
    logger.info("Upgraded the index: %d files", len(waiting))
    return len(waiting)


if __name__ == "__main__":
    from src.ingestion.loader import load_documents
    from src.ingestion.splitter import split_documents

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # hide one log line per Ollama call

    store = get_vector_store()
    index_chunks(store, split_documents(load_documents()))
    print(f"Collection '{index_name()}' now holds {len(store.get()['ids'])} chunks")

    query = "How does BM25 differ from semantic search?"
    print(f"\nTop 3 for: {query!r}")
    for doc, distance in store.similarity_search_with_score(query, k=3):
        print(f"  {distance:.3f}  {doc.metadata['file_name']} > {doc.metadata.get('h2', '')}")
