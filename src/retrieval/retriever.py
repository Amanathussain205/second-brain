"""Fetch the chunks most relevant to a question."""

from langchain_core.retrievers import BaseRetriever

from src.config import settings
from src.ingestion.store import get_vector_store
from src.retrieval.hybrid import get_hybrid_retriever


def get_retriever(k: int | None = None) -> BaseRetriever:
    """Question in -> list of the k best chunks (Documents) out.

    settings.retrieval_mode picks the technique, so callers never change.
    """
    k = k or settings.top_k
    if settings.retrieval_mode == "hybrid":
        return get_hybrid_retriever(k)
    return get_vector_store().as_retriever(search_kwargs={"k": k})
