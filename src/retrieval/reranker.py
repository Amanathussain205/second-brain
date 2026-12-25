"""Phase 4: reorder retrieved chunks with a cross-encoder.

An embedding model reads the question and the chunk separately. A cross-encoder
reads them together, which is more accurate but too slow for a whole collection,
so it only scores the candidates that a faster search has already found.

Its order doesn't simply replace the first one. It was trained on short English web
searches, so on other questions it can push the right chunk down. The final order
merges its ranking with the ranking by meaning, so one bad judgement can't decide.

The model runs on the CPU through ONNX Runtime, so PyTorch is not needed.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from tokenizers import Padding, Tokenizer, Truncation

from src.config import settings
from src.retrieval.hybrid import HybridRetriever, reciprocal_rank_fusion

MAX_TOKENS = 512  # the model's input limit for question + chunk together
BATCH_SIZE = 8


class CrossEncoder:
    """Scores how well each text answers a question. Higher is better."""

    def __init__(self, model: str, revision: str) -> None:
        # Downloaded on first use, then read from the local Hugging Face cache.
        model_path = hf_hub_download(model, "onnx/model.onnx", revision=revision)
        tokenizer_path = hf_hub_download(model, "tokenizer.json", revision=revision)

        self.session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        self.input_names = {i.name for i in self.session.get_inputs()}

        tokenizer = Tokenizer.from_file(tokenizer_path)
        # If a pair is too long, shorten the chunk and keep the whole question.
        tokenizer.truncation = Truncation(max_length=MAX_TOKENS, strategy="only_second")
        tokenizer.padding = Padding()
        self.tokenizer = tokenizer.compile()

    def score(self, question: str, texts: list[str]) -> list[float]:
        scores: list[float] = []
        for start in range(0, len(texts), BATCH_SIZE):
            pairs = [(question, text) for text in texts[start : start + BATCH_SIZE]]
            encoded = self.tokenizer.encode_batch(pairs)
            inputs = {
                "input_ids": np.array([e.ids for e in encoded], dtype=np.int64),
                "attention_mask": np.array([e.attention_mask for e in encoded], dtype=np.int64),
                "token_type_ids": np.array([e.type_ids for e in encoded], dtype=np.int64),
            }
            inputs = {name: value for name, value in inputs.items() if name in self.input_names}
            logits = self.session.run(None, inputs)[0]
            scores.extend(logits[:, 0].tolist())
        return scores


@lru_cache(maxsize=1)
def get_cross_encoder() -> CrossEncoder:
    """Load the model once per process, because loading is slow."""
    return CrossEncoder(settings.reranker_model, settings.reranker_revision)


def with_title(doc: Document) -> str:
    """The chunk under its file name and headings, because a chunk alone may not say what it is about."""
    headings = [doc.metadata.get(level) for level in ("h1", "h2", "h3")]
    return " > ".join(filter(None, [Path(doc.metadata.get("file_name", "")).stem, *headings])) + "\n" + doc.page_content


class RerankingRetriever(BaseRetriever):
    """Wraps any retriever: fetch its candidates, rescore them, keep the best k."""

    base: BaseRetriever
    cross_encoder: CrossEncoder
    k: int
    candidates: int  # chunks to rescore

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        if isinstance(self.base, HybridRetriever):
            candidates, by_meaning = self.base.search(query)
        else:
            candidates = by_meaning = self.base.invoke(query)
        candidates = candidates[: self.candidates]
        scores = self.cross_encoder.score(query, [with_title(doc) for doc in candidates])
        ranked = sorted(zip(scores, candidates), key=lambda pair: pair[0], reverse=True)
        return reciprocal_rank_fusion([by_meaning, [doc for _, doc in ranked]], settings.rrf_k)[: self.k]
