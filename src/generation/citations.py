"""Check the [n] citations in an answer against the sources the LLM was given."""

import re

# Matches [2], [1, 3], [4-6] and the 【2】 style that some models use.
_NUMBERS = r"\d{1,4}(?:\s*[-\u2010-\u2013]\s*\d{1,4})?"
_CITATION = re.compile(rf"[\[【]\s*({_NUMBERS}(?:\s*,\s*{_NUMBERS})*)\s*[\]】]")
# Code can contain things like items[0], which are not citations.
_CODE = re.compile(r"(```.*?```|`[^`\n]*`)", re.DOTALL)


def _expand(text: str) -> list[int]:
    """"1, 4-6" -> [1, 4, 5, 6]"""
    numbers = []
    for item in text.split(","):
        ends = [int(n) for n in re.findall(r"\d+", item)]
        numbers += range(ends[0], ends[-1] + 1) if ends[0] <= ends[-1] else ends
    return numbers


def remove_citations(answer: str) -> str:
    """Drop every citation, leaving code untouched."""
    return clean_citations(answer, source_count=0)[0]


def clean_citations(answer: str, source_count: int) -> tuple[str, set[int], set[int]]:
    """Drop citations to sources that don't exist and write the rest as [n].

    Returns (cleaned answer, valid numbers cited, invalid numbers removed).
    """
    valid: set[int] = set()
    invalid: set[int] = set()

    def fix(match: re.Match) -> str:
        numbers = _expand(match.group(1))
        kept = [n for n in numbers if 1 <= n <= source_count]
        valid.update(kept)
        invalid.update(set(numbers) - set(kept))
        return "".join(f"[{n}]" for n in kept)

    parts = _CODE.split(answer)  # odd positions are code
    parts[::2] = [_CITATION.sub(fix, text) for text in parts[::2]]
    cleaned = "".join(parts)

    if invalid:  # tidy the gap a removed citation leaves behind
        cleaned = re.sub(r"(?<=\S)[ \t]+(?=[.,;:](?:\s|$))", "", cleaned)
        cleaned = re.sub(r"[ \t,]+$", "", cleaned, flags=re.MULTILINE)
    return cleaned.strip(), valid, invalid
