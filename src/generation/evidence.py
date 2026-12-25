"""Find the exact words in a source that support an answer.

A source is a passage of up to 1,000 characters, but usually one sentence or table row
in it answers the question. In the same reply as the answer, the LLM copies those words
into a hidden block. A copy can be wrong, so each one is checked against the source, and
only text that is really there is marked. If the LLM gave no usable copy, the line that
shares the most numbers and words with the answer is used.
"""

import re

from src.textmatch import find_all, whole_sentence

EVIDENCE_INSTRUCTIONS = """After your answer, add this block. The app hides it and uses it to highlight the proof:
```evidence
[2] exact words copied from source 2
```
Write one line for each fact your answer takes from a source, with that source's id. Copy the shortest
complete sentence or the one table row that states the fact, letter for letter, in the source's own
language. Never copy a heading, a neighbouring sentence that isn't needed, or a whole paragraph. For
several rows, write one line per row. Leave the block out only if your answer cites no source."""

_BLOCK = re.compile(r"\s*`{3,}\s*evidence\b.*", re.DOTALL | re.IGNORECASE)
_LINE = re.compile(r"^\W*[\[【](\d{1,4})[\]】]\s*(.+?)\s*$", re.MULTILINE)
# The start of the block while it is still arriving: `, ``, ```, ```e, ```evid ...
_BLOCK_STARTING = re.compile(r"\s*`{1,3}\s*(?:e(?:v(?:i(?:d(?:e(?:n(?:ce?)?)?)?)?)?)?)?$", re.IGNORECASE)
_TOO_LONG = 400  # characters; a longer "quote" is a paragraph, not the precise words


def split_evidence(reply: str) -> tuple[str, dict[int, list[str]]]:
    """Separate the answer from the hidden block. Returns the answer and the quotes per source number."""
    match = _BLOCK.search(reply)
    if not match:
        return reply.strip(), {}
    quotes: dict[int, list[str]] = {}
    for number, quote in _LINE.findall(match.group(0)):
        quotes.setdefault(int(number), []).append(quote.strip(' "“”\''))
    return reply[: match.start()].strip(), quotes


def hide_evidence(so_far: str) -> str:
    """The answer while it is still being written, without any part of the hidden block."""
    return _BLOCK_STARTING.sub("", _BLOCK.sub("", so_far))


def check_quotes(source: str, quotes: list[str], answer: str = "") -> list[dict]:
    """Keep the quotes that are really in the source, as complete sentences in the source's own words.

    Each one is {"text", "start"}, because the same words can be in a source more than once.
    """
    kept = {}
    for quote in quotes:
        spans = find_all(source, quote)
        if spans and len(quote) <= _TOO_LONG:
            span = max(spans, key=lambda s: _fits(source, s[0], answer)) if len(spans) > 1 else spans[0]
            start, end = whole_sentence(source, *span)
            kept[start] = {"text": source[start:end], "start": start}
    return list(kept.values())


def _fits(source: str, start: int, answer: str) -> float:
    """How well the lines above this place match the answer, e.g. "Term 2" above "GPA: 3.26". Near lines count more."""
    wanted = _facts(re.sub(r"\[\d+\]", "", answer))  # a source id is not a fact
    above = source[:start].splitlines()[::-1][:15]
    return max((_weight(_facts(line) & wanted) * 0.95**distance for distance, line in enumerate(above)), default=0.0)


def guess_quote(source: str, answer: str, number: int) -> list[dict]:
    """The line or sentence that shares the most with the sentences citing this source."""
    claims = [line for line in re.split(r"\n|(?<=\])\s+(?=[A-Z])", answer) if f"[{number}]" in line]
    wanted = _facts(" ".join(claims).replace(f"[{number}]", ""))
    best, best_score = "", 0.0
    for piece in re.split(r"\n|(?<=[.!?۔؟])\s+", source):
        if piece.lstrip().startswith("#"):  # a heading names a topic, but doesn't prove anything
            continue
        shared = _facts(piece) & wanted
        score = _weight(shared) / (len(_facts(piece)) + 3) ** 0.5
        if score > best_score:
            best, best_score = piece.strip(), score
    if best_score < 0.8:
        return []
    return check_quotes(source, [best], answer)


def _weight(shared: set[str]) -> int:
    return sum(3 if fact[0].isdigit() else 1 for fact in shared)  # a shared number says more than a word


def _facts(text: str) -> set[str]:
    words = re.findall(r"\d[\d.,]*\d|\w+", text.casefold())
    return {w.replace(",", "") for w in words if w[0].isdigit() or len(w) > 3}


def find_evidence(source: str, answer: str, number: int, quotes: list[str]) -> list[dict]:
    return check_quotes(source, quotes, answer) or guess_quote(source, answer, number)


