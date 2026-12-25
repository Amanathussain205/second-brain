"""The briefing: everything the app noticed in the notes without being asked.

Facts, comparisons and changes are kept in one file (data/briefing.json). A document is read
once. If its text changes, everything that was known about it is thrown away and read again.
"""

import hashlib
import json
import logging
import os
from collections import defaultdict
from collections.abc import Callable
from datetime import date
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document

from src.briefing.compare import compare_facts, get_upcoming, merge_repeats
from src.briefing.facts import drop_repeats, group_passages, read_facts
from src.config import settings

logger = logging.getLogger(__name__)

VERSION = 1  # raise this when facts are read differently, so that all notes are read again


def load_passages(store: Chroma) -> dict[str, list[Document]]:
    """The passages of every document in order, by file name."""
    data = store.get(include=["documents", "metadatas"])
    files = defaultdict(list)
    for chunk_id, text, metadata in zip(data["ids"], data["documents"], data["metadatas"], strict=True):
        files[metadata["file_name"]].append(Document(text, metadata={**metadata, "chunk_id": chunk_id}))
    return {name: sorted(p, key=lambda d: d.metadata["chunk_index"]) for name, p in sorted(files.items())}


def fingerprint(passages: list[Document]) -> str:
    text = "\n".join([str(VERSION), *(p.page_content for p in passages)])
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class Briefing:
    def __init__(self, path: Path | None = None) -> None:
        self.path = path or settings.briefing_file
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            data = {}
        except (OSError, ValueError):
            logger.warning("The saved briefing could not be read, so the notes will be read again")
            data = {}
        self.files: dict[str, dict] = data.get("files", {})  # name -> {"fingerprint", "facts", "read": passages}
        self.pairs: dict[str, dict] = data.get("pairs", {})  # pair -> what the comparison found
        self.changes: list[dict] = data.get("changes", [])
        self.dismissed: list[str] = data.get("dismissed", [])
        self.compared: bool = data.get("compared", True)  # False if a comparison was interrupted

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".tmp")
        data = {name: getattr(self, name) for name in ("files", "pairs", "changes", "dismissed", "compared")}
        temporary.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        os.replace(temporary, self.path)

    def forget(self, name: str) -> None:
        """Remove everything that was read from a document."""
        self.files.pop(name, None)
        self.pairs = {key: pair for key, pair in self.pairs.items() if name not in pair["files"]}

    def sync(self, passages: dict[str, list[Document]]) -> list[str]:
        """Forget documents that were removed or changed. Returns the ones that still have to be read."""
        outdated = [n for n, f in self.files.items() if n not in passages or f["fingerprint"] != fingerprint(passages[n])]
        for name in outdated:
            self.forget(name)
        kept = [c for c in self.changes if c["file"] in passages]
        if outdated or len(kept) != len(self.changes):
            self.changes = kept
            self.save()
        return [n for n, p in passages.items() if n not in self.files or self.files[n]["read"] < len(p)]

    def get_unread(self, passages: dict[str, list[Document]]) -> list[Document]:
        """The passages that still have to be read. A long note can be half done."""
        waiting = self.sync(passages)
        return [p for n in waiting for p in passages[n][self.files.get(n, {"read": 0})["read"] :]]

    def read(self, passages: dict[str, list[Document]], progress: Callable[[float, str], None]) -> None:
        """Read the new documents and compare their facts with all others. Safe to interrupt."""
        groups = group_passages(self.get_unread(passages))
        self.compared = False
        for number, group in enumerate(groups):
            names = list(dict.fromkeys(p.metadata["file_name"] for p in group))
            progress(0.6 * number / len(groups), f"Reading {', '.join(names)}")
            facts = read_facts(group)
            for name in names:
                file = self.files.setdefault(name, {"fingerprint": fingerprint(passages[name]), "facts": [], "read": 0})
                file["facts"] = drop_repeats(file["facts"] + [f for f in facts if f["file"] == name])
                file["read"] += sum(p.metadata["file_name"] == name for p in group)
            self.save()  # after every request, so nothing is read twice if the daily limit is reached

        facts = [fact for f in self.files.values() for fact in f["facts"]]
        compare_facts(
            facts,
            self.pairs,
            lambda done, total: progress(0.6 + 0.4 * done / total, f"Comparing {len(facts)} facts"),
            self.save,
        )
        self.compared = True
        self.save()

    def dismiss(self, key: str) -> None:
        self.dismissed.append(key)
        self.save()

    def add_change(self, change: dict | None) -> None:
        if change:
            self.changes = [change, *(c for c in self.changes if c["file"] != change["file"])]
            self.save()

    def remove_change(self, name: str) -> None:
        self.changes = [c for c in self.changes if c["file"] != name]
        self.save()

    def count_facts(self) -> int:
        return sum(len(f["facts"]) for f in self.files.values())

    def get_findings(self, verdict: str, files: set[str]) -> list[dict]:
        found = [
            {**pair, "key": key}
            for key, pair in self.pairs.items()
            if pair["verdict"] == verdict and key not in self.dismissed and set(pair["files"]) <= files
        ]
        return merge_repeats(found)

    def get_upcoming(self, files: set[str], today: date | None = None, days: int = 60) -> list[dict]:
        facts = [fact for n, f in self.files.items() if n in files for fact in f["facts"]]
        return get_upcoming(facts, today or date.today(), days)


def as_source(fact: dict, passages: dict[str, list[Document]]) -> dict | None:
    """The passage of a fact in the shape that the page uses for the sources of an answer."""
    passage = next((p for p in passages.get(fact["file"], []) if p.metadata["chunk_index"] == fact["chunk"]), None)
    if passage is None:
        return None
    return {
        "id": passage.metadata["chunk_id"],
        "file_name": fact["file"],
        "page": passage.metadata.get("page"),
        "section": f"page {passage.metadata['page']}" if passage.metadata.get("page") else fact["section"],
        "text": passage.page_content,
        "quotes": [fact["quote"]],
    }
