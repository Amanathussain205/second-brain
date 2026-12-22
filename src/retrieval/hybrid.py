"""Phase 4: hybrid search = vector search (meaning) + BM25 (exact words).

The two searches score on different scales, so their scores can't be added.
Reciprocal Rank Fusion (RRF) merges them by position instead: each list gives a
chunk 1 / (rrf_k + rank) points, and the points are summed.
"""

import logging

import bm25s
from langchain_chroma import Chroma
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from src.config import settings
from src.ingestion.store import get_vector_store

logging.getLogger("bm25s").setLevel(logging.WARNING)  # it logs at DEBUG by default


class BM25Index:
    """In-memory keyword index over every chunk in the Chroma collection.

    It is built from Chroma rather than from the files, so both searches always
    cover the same chunks. Create a new one after re-running ingestion.
    """

    def __init__(self, store: Chroma) -> None:
        records = store.get(include=["documents", "metadatas"])
        self.docs = [
            Document(id=id_, page_content=text, metadata=metadata)
            for id_, text, metadata in zip(
                records["ids"], records["documents"], records["metadatas"], strict=True
            )
        ]
        if not self.docs:
            raise RuntimeError("The collection is empty. Run: python -m src.ingestion.store")

        self.bm25 = bm25s.BM25()
        self.bm25.index(self._tokenize([d.page_content for d in self.docs]), show_progress=False)

    @staticmethod
    def _tokenize(texts: list[str]):
        """Lowercase, split into words and drop common words such as 'the'."""
        return bm25s.tokenize(texts, stopwords="en", show_progress=False)

    def search(self, query: str, k: int) -> list[Document]:
        """Return up to k chunks that share at least one word with the query."""
        positions, scores = self.bm25.retrieve(
            self._tokenize([query]), k=min(k, len(self.docs)), show_progress=False
        )
        return [self.docs[i] for i, score in zip(positions[0], scores[0]) if score > 0]


def reciprocal_rank_fusion(rankings: list[list[Document]], rrf_k: int) -> list[Document]:
    """Merge ranked lists into one, best first. Chunks are matched by their ID."""
    scores: dict[str, float] = {}
    docs_by_id: dict[str, Document] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            scores[doc.id] = scores.get(doc.id, 0.0) + 1 / (rrf_k + rank)
            docs_by_id[doc.id] = doc
    return [docs_by_id[id_] for id_ in sorted(scores, key=scores.get, reverse=True)]


class HybridRetriever(BaseRetriever):
    """Drop-in replacement for the vector retriever: same .invoke(question)."""

    store: Chroma
    keyword_index: BM25Index
    k: int
    candidates: int  # how many chunks each search contributes before merging
    rrf_k: int

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        by_meaning = self.store.similarity_search(query, k=self.candidates)
        by_keyword = self.keyword_index.search(query, k=self.candidates)
        return reciprocal_rank_fusion([by_meaning, by_keyword], self.rrf_k)[: self.k]


def get_hybrid_retriever(k: int) -> HybridRetriever:
    store = get_vector_store()
    return HybridRetriever(
        store=store,
        keyword_index=BM25Index(store),
        k=k,
        candidates=max(k, settings.hybrid_candidates),
        rrf_k=settings.rrf_k,
    )
