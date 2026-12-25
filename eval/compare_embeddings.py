"""Compare embedding models on a hard test, using the app's own search code.

The text is the public guides of Python packages that are installed anyway, so
nothing personal is used and nothing is downloaded. A passage counts as right if it
contains the evidence text, so the test still works if chunk sizes change.

    python -m eval.compare_embeddings WORK_FOLDER MODEL [MODEL ...]

Add +labels to a model's name to mark each text as a question or a passage.
Each model gets its own index in WORK_FOLDER, which can be deleted afterwards.
"""

import json
import sys
import time
from email import message_from_string
from importlib.metadata import distribution
from pathlib import Path

from langchain_ollama import OllamaEmbeddings

from src.config import settings
from src.ingestion.embedder import get_embeddings

PACKAGES = [
    "watchdog", "tqdm", "python-dotenv", "bm25s", "httpcore",  # the answers are in these
    "typer", "h11", "httpx-sse", "colorama",  # these make it harder
]
TESTSET = Path(__file__).with_name("embedding_testset.json")
DEPTH = 8


# Tried and not used in the app, because it didn't help: some models are trained with a label that says whether a text is a question or a passage.
# Without it they still work, but match less well. (question label, passage label)
PREFIXES = {
    "nomic-embed-text": ("search_query: ", "search_document: "),
    "qwen3-embedding": (
        "Instruct: Given a question about the user's notes, retrieve the passages that answer it\nQuery:",
        "",
    ),
}


class LabelledEmbeddings(OllamaEmbeddings):
    """Ollama embeddings that add the labels the model was trained with."""

    query_prefix: str = ""
    document_prefix: str = ""

    def embed_query(self, text: str) -> list[float]:
        return super().embed_documents([self.query_prefix + text])[0]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return super().embed_documents([self.document_prefix + text for text in texts])


def with_labels(embeddings: OllamaEmbeddings) -> LabelledEmbeddings:
    query, document = PREFIXES.get(embeddings.model.split(":")[0], ("", ""))
    return LabelledEmbeddings(
        model=embeddings.model, base_url=embeddings.base_url, query_prefix=query, document_prefix=document
    )


def write_corpus(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("*.md"):
        old.unlink()
    for name in PACKAGES:
        text = message_from_string(distribution(name).read_text("METADATA")).get_payload()
        (folder / f"{name}.md").write_text(text, encoding="utf-8", newline="\n")


def rank_of(docs, evidence: list[str]) -> int | None:
    clean = [" ".join(e.split()) for e in evidence]
    for rank, doc in enumerate(docs[:DEPTH], start=1):
        if any(e in " ".join(doc.page_content.split()) for e in clean):
            return rank
    return None


def score(ranks: list[int | None]) -> dict:
    return {
        "hit@1": sum(r == 1 for r in ranks) / len(ranks),
        "hit@6": sum(r is not None and r <= 6 for r in ranks) / len(ranks),
        "mrr": sum(1 / r for r in ranks if r) / len(ranks),
    }


def main(work: Path, models: list[str]) -> None:
    from src.ingestion.loader import load_documents
    from src.ingestion.splitter import split_documents
    from src.ingestion import store as store_module
    from src.ingestion.store import get_vector_store, index_chunks
    from src.retrieval.retriever import get_retriever

    settings.raw_data_dir = work / "raw"
    write_corpus(settings.raw_data_dir)
    chunks = split_documents(load_documents())
    tests = json.loads(TESTSET.read_text(encoding="utf-8"))
    missing = [t["id"] for t in tests if rank_of([c for c in chunks if rank_of([c], t["evidence"])], t["evidence"]) is None]
    print(f"{len(chunks)} passages, {len(tests)} questions, evidence not found for: {missing or 'none'}", flush=True)

    results = {}
    for model in models:
        settings.embedding_model = model.removesuffix("+labels")
        embeddings = get_embeddings()
        if model.endswith("+labels"):
            embeddings = with_labels(embeddings)
        store_module.get_embeddings = lambda embeddings=embeddings: embeddings
        settings.chroma_dir = work / ("chroma_" + "".join(c if c.isalnum() else "_" for c in model))
        store = get_vector_store()
        started = time.time()
        if len(store.get(include=[])["ids"]) != len(chunks):
            index_chunks(store, chunks)
        indexing = time.time() - started
        for label, mode, rerank in (("meaning only", "vector", False), ("full search", "hybrid", True)):
            settings.retrieval_mode, settings.rerank = mode, rerank
            retriever = get_retriever(k=DEPTH)
            retriever.invoke("warm up")
            started = time.time()
            ranks = [rank_of(retriever.invoke(t["q"]), t["evidence"]) for t in tests]
            seconds = (time.time() - started) / len(tests)
            groups = {k: score([r for r, t in zip(ranks, tests) if t["kind"] == k]) for k in dict.fromkeys(t["kind"] for t in tests)}
            results[f"{model} | {label}"] = {"all": score(ranks), **groups, "ranks": dict(zip([t["id"] for t in tests], ranks)),
                                             "seconds_per_question": seconds, "indexing_seconds": indexing}
            parts = "  ".join(f"{k}: {v['mrr']:.2f}" for k, v in groups.items())
            total = score(ranks)
            print(f"{model:24} {label:13} hit@1 {total['hit@1']:.3f}  hit@6 {total['hit@6']:.3f}  MRR {total['mrr']:.3f} | {parts} | {seconds:.2f}s/question, indexing {indexing:.0f}s", flush=True)
    path = work / "results.json"
    old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    path.write_text(json.dumps(old | results, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2:])
