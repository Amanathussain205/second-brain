"""Phase 3, part 1: fetch the chunks most relevant to a question."""

from langchain_core.vectorstores import VectorStoreRetriever

from src.config import settings
from src.ingestion.store import get_vector_store


def get_retriever(k: int | None = None) -> VectorStoreRetriever:
    """Question in -> list of the k most similar chunks (Documents) out."""
    return get_vector_store().as_retriever(search_kwargs={"k": k or settings.top_k})
