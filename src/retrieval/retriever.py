"""Fetch the chunks most relevant to a question."""

from langchain_core.retrievers import BaseRetriever
from langchain_core.vectorstores import VectorStoreRetriever

from src.config import settings
from src.ingestion.store import get_vector_store
from src.retrieval.hybrid import HybridRetriever, get_hybrid_retriever, source_filter
from src.retrieval.reranker import RerankingRetriever, get_cross_encoder


def _get_search_retriever(k: int) -> BaseRetriever:
    if settings.retrieval_mode == "hybrid":
        return get_hybrid_retriever(k)
    return get_vector_store().as_retriever(search_kwargs={"k": k})


def limit_to_sources(retriever: BaseRetriever, sources: list[str]) -> BaseRetriever:
    """A copy of the retriever that searches only these files.

    The limit applies inside each search, before ranking. Filtering the results
    afterwards could leave too few, and other files' text would pass through more code.
    """
    if not sources:
        raise ValueError("No files to search")  # never fall back to searching everything
    if isinstance(retriever, RerankingRetriever):
        return retriever.model_copy(update={"base": limit_to_sources(retriever.base, sources)})
    if isinstance(retriever, HybridRetriever):
        return retriever.model_copy(update={"sources": sources})
    if isinstance(retriever, VectorStoreRetriever):
        search_kwargs = {**retriever.search_kwargs, "filter": source_filter(sources)}
        return retriever.model_copy(update={"search_kwargs": search_kwargs})
    raise TypeError(f"Can't limit a {type(retriever).__name__}")


def get_retriever(k: int | None = None) -> BaseRetriever:
    """Question in -> list of the k best chunks (Documents) out.

    Settings pick the technique, so callers never change.
    """
    k = k or settings.top_k
    if not settings.rerank:
        return _get_search_retriever(k)
    return RerankingRetriever(
        base=_get_search_retriever(max(k, settings.rerank_candidates)),
        cross_encoder=get_cross_encoder(),
        k=k,
        candidates=max(k, settings.rerank_candidates),
    )
