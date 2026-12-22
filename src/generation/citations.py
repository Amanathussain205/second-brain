"""Check the [n] citations in an answer against the sources the LLM was given."""

import re

# Matches [2], [1, 3] and the 【2】 style that some models use.
_CITATION = re.compile(r"[\[【]\s*(\d+(?:\s*,\s*\d+)*)\s*[\]】]")
# Code can contain things like items[0], which are not citations.
_CODE = re.compile(r"(```.*?```|`[^`\n]*`)", re.DOTALL)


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
        numbers = [int(n) for n in match.group(1).split(",")]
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
