"""Phase 4: reorder retrieved chunks with a cross-encoder.

An embedding model reads the question and the chunk separately. A cross-encoder
reads them together, which is more accurate but too slow for a whole collection,
so it only scores the candidates that a faster search has already found.

The model runs on the CPU through ONNX Runtime, so PyTorch is not needed.
"""

from functools import lru_cache

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from tokenizers import Padding, Tokenizer, Truncation

from src.config import settings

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


class RerankingRetriever(BaseRetriever):
    """Wraps any retriever: fetch its candidates, rescore them, keep the best k."""

    base: BaseRetriever
    cross_encoder: CrossEncoder
    k: int

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        candidates = self.base.invoke(query)
        scores = self.cross_encoder.score(query, [doc.page_content for doc in candidates])
        ranked = sorted(zip(scores, candidates), key=lambda pair: pair[0], reverse=True)
        return [doc for _, doc in ranked[: self.k]]
