"""Measure retrieval quality on a fixed test set, so changes can be compared with numbers.

Each test question lists the (file, section) pairs that contain its answer.
For every question we retrieve the top chunks and check where the first
relevant chunk appears.

Metrics (higher is better, all between 0 and 1):
- hit@k:  share of questions where at least one relevant chunk is in the top k
- recall@k: share of each question's relevant sections found in the top k, averaged
- MRR:    mean reciprocal rank; 1 if the first relevant chunk is ranked 1st,
          0.5 if 2nd, 0.33 if 3rd ... 0 if not found in the top MAX_K

Run from the project root:
    python -m eval.evaluate_retrieval
"""

import json
import logging
from datetime import datetime
from pathlib import Path

from src.config import settings
from src.retrieval.retriever import get_retriever

EVAL_DIR = Path(__file__).resolve().parent
TESTSET_PATH = EVAL_DIR / "retrieval_testset.json"
RESULTS_DIR = EVAL_DIR / "results"
K_VALUES = [1, 4, 8]
MAX_K = max(K_VALUES)


def section_of(doc) -> tuple[str, str]:
    return doc.metadata["file_name"], doc.metadata.get("h2", "")


def evaluate() -> dict:
    testset = json.loads(TESTSET_PATH.read_text(encoding="utf-8"))
    retriever = get_retriever(k=MAX_K)

    per_question = []
    for item in testset:
        relevant = {tuple(pair) for pair in item["relevant"]}
        ranked = [section_of(doc) for doc in retriever.invoke(item["question"])]

        first_hit = next((rank for rank, sec in enumerate(ranked, start=1) if sec in relevant), None)
        per_question.append(
            {
                "id": item["id"],
                "question": item["question"],
                "first_relevant_rank": first_hit,
                "retrieved": [f"{f} > {s}" for f, s in ranked],
                **{f"hit@{k}": first_hit is not None and first_hit <= k for k in K_VALUES},
                **{f"recall@{k}": len(relevant & set(ranked[:k])) / len(relevant) for k in K_VALUES},
            }
        )

    n = len(per_question)
    summary = {f"hit@{k}": sum(q[f"hit@{k}"] for q in per_question) / n for k in K_VALUES}
    summary |= {f"recall@{k}": sum(q[f"recall@{k}"] for q in per_question) / n for k in K_VALUES}
    summary["mrr"] = sum(1 / q["first_relevant_rank"] for q in per_question if q["first_relevant_rank"]) / n

    return {"summary": summary, "questions": per_question}


def save_results(results: dict, label: str) -> Path:
    """Save scores together with the settings that produced them (reproducibility)."""
    RESULTS_DIR.mkdir(exist_ok=True)
    run = {
        "label": label,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "settings": settings.model_dump(mode="json", exclude={"groq_api_key", "raw_data_dir", "chroma_dir"}),
        **results,
    }
    path = RESULTS_DIR / f"{datetime.now():%Y%m%d-%H%M%S}_{label}.json"
    path.write_text(json.dumps(run, indent=2), encoding="utf-8")
    return path


if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.WARNING)
    label = sys.argv[1] if len(sys.argv) > 1 else "run"

    results = evaluate()
    print(f"\nRetrieval evaluation: {len(results['questions'])} questions, label '{label}'\n")
    for name, value in results["summary"].items():
        print(f"  {name:<10} {value:.3f}")

    misses = [q for q in results["questions"] if not q["hit@4"]]
    if misses:
        print(f"\nMissed in top 4 ({len(misses)}):")
        for q in misses:
            print(f"  {q['id']} {q['question']}")
            print(f"      first relevant rank: {q['first_relevant_rank']}, got: {q['retrieved'][0]}")

    print(f"\nSaved to {save_results(results, label)}")
