"""Answer the tricky questions and save the results, to compare prompts and settings by reading them.

Each question lists the points a good answer must cover. A person judges the
answers, because word matching can't tell whether an explanation is right.
Uses one LLM request per question, paced to stay under a per-minute token limit.

Run from the project root:
    python -m eval.run_hard_questions <label> [question ids...]
"""

import json
import logging
import sys
import time
from datetime import datetime

from eval.evaluate_retrieval import EVAL_DIR, RESULTS_DIR
from src.config import settings
from src.generation.rag import answer_question
from src.retrieval.retriever import get_retriever

SECONDS_BETWEEN_QUESTIONS = 22


def main(label: str, only: list[str]) -> None:
    testset = json.loads((EVAL_DIR / "hard_testset.json").read_text(encoding="utf-8"))
    questions = [item for item in testset if not only or item["id"] in only]
    retriever = get_retriever()

    answers = []
    for i, item in enumerate(questions):
        if i:
            time.sleep(SECONDS_BETWEEN_QUESTIONS)
        start = time.perf_counter()
        result = answer_question(item["question"], retriever)
        answers.append(
            {
                "id": item["id"],
                "question": item["question"],
                "must_cover": item["must_cover"],
                "answer": result["answer"],
                "cited": [f"{s['file_name']} > {s['section']}" for s in result["sources"]],
                "seconds": round(time.perf_counter() - start, 1),
            }
        )
        print(f"\n### {item['id']} {item['question']}\n{result['answer']}\nCited: {answers[-1]['cited']}", flush=True)

    path = RESULTS_DIR / f"{datetime.now():%Y%m%d-%H%M%S}_{label}.json"
    details = {"label": label, "llm_model": settings.llm_model, "top_k": settings.top_k, "answers": answers}
    path.write_text(json.dumps(details, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved to {path}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    sys.stdout.reconfigure(encoding="utf-8")
    main(sys.argv[1] if len(sys.argv) > 1 else "hard", sys.argv[2:])
