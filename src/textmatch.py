"""Find a quote inside a text, although spaces, line breaks or punctuation may differ.

Only letters and digits are compared. Each one remembers its position in the original
text, so a match can be turned back into an exact start and end.
"""

import unicodedata

_SENTENCE_END = ".!?۔؟"
_LONGEST_STRETCH = 300  # characters; further away than this is another sentence, or no sentence at all


def letters_with_positions(text: str) -> tuple[str, list[int]]:
    letters, positions = [], []
    for i, char in enumerate(text):
        for letter in unicodedata.normalize("NFKC", char).casefold():
            if letter.isalnum():
                letters.append(letter)
                positions.append(i)
    return "".join(letters), positions


def find_all(text: str, quote: str) -> list[tuple[int, int]]:
    """Every place where the quote is in the text, as (start, end). Never inside a longer word or number."""
    letters, positions = letters_with_positions(text)
    wanted = letters_with_positions(quote)[0]
    found = []
    at = letters.find(wanted) if wanted else -1
    while at >= 0:
        start, end = positions[at], positions[at + len(wanted) - 1] + 1
        if not _joined(text, start) and not _joined(text, end):
            found.append((start, end))
        at = letters.find(wanted, at + 1)
    return found


def _joined(text: str, i: int) -> bool:
    """Would a cut at i split a word or a number such as 3.27?"""
    before, after = text[max(0, i - 2) : i], text[i : i + 2]
    if not before or not after:
        return False
    if before[-1].isalnum() and after[0].isalnum():
        return True
    return (before[-1] in ".," and before[:1].isdigit() and after[0].isdigit()) or (
        before[-1].isdigit() and after[0] in ".," and after[1:].isdigit()
    )


def _is_wrapped(text: str, newline: int, longest: int) -> bool:
    """Is this line break only there because the page is not wide enough?"""
    before = text[text.rfind("\n", 0, newline) + 1 : newline].strip()
    after = text[newline + 1 :].lstrip(" \t\r")
    if not before or not after or after[0] in "\n#|-•*":
        return False
    return after[0].islower() or (len(before) >= 40 and len(before) >= 0.7 * longest)


def _ends_sentence(text: str, i: int) -> bool:
    return text[i] in _SENTENCE_END and (i + 1 == len(text) or not text[i + 1].isalnum())


def whole_sentence(text: str, start: int, end: int) -> tuple[int, int]:
    """Widen a match to the complete sentence or table row it is in, and no further."""
    text = text.replace("\r", " ")
    longest = max(map(len, text.split("\n")), default=0)

    first = start
    while first > 0 and start - first <= _LONGEST_STRETCH:
        before = first - 1
        if text[before] == "\n" and not _is_wrapped(text, before, longest):
            break
        if text[before].isspace() and before > 0 and _ends_sentence(text, before - 1):
            break
        first = before
    if start - first <= _LONGEST_STRETCH:
        start = first

    last = end
    while last < len(text) and last - end <= _LONGEST_STRETCH and not _ends_sentence(text, last - 1):
        if text[last] == "\n" and not _is_wrapped(text, last, longest):
            break
        last += 1
    if last - end <= _LONGEST_STRETCH:
        end = last

    while start < end and (text[start].isspace() or text[start] in "•*-"):
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end
