"""Measure the briefing on made-up documents with planted conflicts.

    python -m eval.evaluate_briefing WORK_FOLDER tune|final|fresh|unseen [--facts-only]

Reports how many planted conflicts were found, and how many alerts were false. The
look-alikes in the documents (another year, another person, 48 hours = two days) are there
to provoke false alarms. Facts and comparisons are saved in WORK_FOLDER, so a run that hits
Groq's daily limit can continue. After a change in src/briefing, use a new folder.
"""

import json
import logging
import sys
from datetime import date
from pathlib import Path

from langchain_core.documents import Document

from src.briefing.facts import drop_repeats, group_passages, read_facts
from src.ingestion.splitter import split_documents

TESTSET = Path(__file__).with_name("briefing_testset.json")


def load_chunks(files: dict[str, str]) -> dict[str, list[Document]]:
    return {
        name: split_documents([Document(text, metadata={"source": name, "file_name": name, "file_type": name.split(".")[-1]})])
        for name, text in files.items()
    }


def get_facts(work: Path, name: str, chunks: dict[str, list[Document]]) -> dict[str, list[dict]]:
    path = work / f"facts_{name}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    found = []
    for group in group_passages([p for passages in chunks.values() for p in passages]):
        found += read_facts(group)
    facts = {file: [f for f in drop_repeats(found) if f["file"] == file] for file in chunks}
    print({file: len(items) for file, items in facts.items()}, flush=True)
    path.write_text(json.dumps(facts, ensure_ascii=False, indent=1), encoding="utf-8")
    return facts


def is_same_pair(a: dict, b: dict, planted: list[str]) -> bool:
    def holds(fact: dict, file: str, words: str) -> bool:
        return fact["file"] == file and words in fact["quote"]["text"]

    file_a, words_a, file_b, words_b = planted
    return (holds(a, file_a, words_a) and holds(b, file_b, words_b)) or (
        holds(b, file_a, words_a) and holds(a, file_b, words_b)
    )


def main(work: Path, name: str, facts_only: bool) -> None:
    work.mkdir(parents=True, exist_ok=True)
    test = json.loads(TESTSET.read_text(encoding="utf-8"))["sets"][name]
    facts = get_facts(work, name, load_chunks(test["files"]))
    if facts_only:
        for file, items in facts.items():
            print(f"\n{file}")
            for f in items:
                print(f"  [{f['kind']}] {f['about']} ({f['scope']}) = {f['value']} {f['date']} | {f['quote']['text'][:70]}")
        return

    from src.briefing.compare import compare_facts, get_upcoming

    flat = [{**fact, "file": file} for file, items in facts.items() for fact in items]
    path = work / f"pairs_{name}.json"
    known = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    findings = compare_facts(flat, known, save=lambda: path.write_text(json.dumps(known, ensure_ascii=False), encoding="utf-8"))
    alerts = [f for f in findings if f["verdict"] == "conflict"]
    must = [c for c in test["conflicts"] if c not in test["optional"]]
    found = [c for c in must if any(is_same_pair(f["a"], f["b"], c) for f in alerts)]
    false = [f for f in alerts if not any(is_same_pair(f["a"], f["b"], c) for c in test["conflicts"] + test["optional"])]
    for f in findings:
        print(f"\n{f['verdict'].upper()}: {f['title']}\n   {f['why']}\n   A {f['a']['file']}: {f['a']['quote']['text']}\n   B {f['b']['file']}: {f['b']['quote']['text']}")
    links = [l for l in test["links"] if any(is_same_pair(f["a"], f["b"], l) for f in findings if f["verdict"] == "link")]
    upcoming = {f["date"]: f for f in get_upcoming(flat, date.fromisoformat(test["today"]), days=100)}
    print(f"\nconflicts found: {len(found)} of {len(must)}; missed: {[c for c in must if c not in found]}")
    print(f"false alarms: {len(false)} of {len(alerts)} alerts")
    print(f"links found: {len(links)} of {len(test['links'])}")
    print(f"dates found: {sum(d in upcoming for d in test['deadlines'])} of {len(test['deadlines'])}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    sys.stdout.reconfigure(encoding="utf-8")
    main(Path(sys.argv[1]), sys.argv[2], "--facts-only" in sys.argv)
