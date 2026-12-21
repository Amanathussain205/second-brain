"""Step 3 of ingestion: the embedding model that turns text into vectors.

The model runs inside the local Ollama app, so Ollama must be running.
Every other module gets its embedder from get_embeddings(), so swapping
models for an experiment is a one-line change in .env (EMBEDDING_MODEL=...).
"""

import logging
import math

from langchain_ollama import OllamaEmbeddings

from src.config import settings

logger = logging.getLogger(__name__)


def get_embeddings() -> OllamaEmbeddings:
    """Return the embedding model configured in settings."""
    return OllamaEmbeddings(model=settings.embedding_model, base_url=settings.ollama_base_url)


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """How closely two vectors point the same way: 1 = same meaning, ~0 = unrelated."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    return dot / (norm_a * norm_b)


if __name__ == "__main__":
    from src.ingestion.loader import load_documents
    from src.ingestion.splitter import split_documents

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    chunks = split_documents(load_documents())
    embeddings = get_embeddings()

    chunk_vectors = embeddings.embed_documents([c.page_content for c in chunks])
    print(f"Embedded {len(chunk_vectors)} chunks, each a vector of {len(chunk_vectors[0])} numbers")

    query = "How does BM25 differ from semantic search?"
    query_vector = embeddings.embed_query(query)

    scored = sorted(
        zip(chunks, chunk_vectors),
        key=lambda pair: cosine_similarity(query_vector, pair[1]),
        reverse=True,
    )
    print(f"\nTop 3 chunks for: {query!r}")
    for chunk, vector in scored[:3]:
        score = cosine_similarity(query_vector, vector)
        print(f"  {score:.3f}  {chunk.metadata['file_name']} > {chunk.metadata.get('h2', '')}")
