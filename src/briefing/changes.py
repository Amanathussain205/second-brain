"""When a file is replaced by a new version: what changed, and which saved answers are now outdated?

No LLM is needed. The old and the new text are compared sentence by sentence. Every answer
remembers the exact words that proved it, so if those words are gone from the new version,
the answer may be wrong now.
"""

import difflib
import re
from datetime import datetime
from pathlib import Path

from src.generation.chat_store import get_chat_path, list_chats, load_chat
from src.textmatch import letters_with_positions, whole_sentence

SAME_SENTENCE = 0.55  # how alike an old and a new sentence must be to count as one that changed
MOST_SHOWN = 30


def split_sentences(text: str) -> list[str]:
    sentences = []
    for paragraph in re.split(r"\n\s*\n", text.replace("\r\n", "\n")):
        for block in [paragraph] if len(paragraph) < 20_000 else paragraph.split("\n"):
            position = 0
            while position < len(block):
                if block[position].isspace():
                    position += 1
                    continue
                _, end = whole_sentence(block, position, position + 1)
                end = max(end, position + 1)
                if letters_with_positions(sentence := block[position:end])[0]:
                    sentences.append(" ".join(sentence.split()))
                position = end
    return sentences


def _words(text: str) -> str:
    """Only the words and numbers, so line breaks and punctuation don't matter."""
    return f" {' '.join(re.findall(r'\d+(?:[.,]\d+)*|\w+', text.casefold()))} "


def compare_versions(old: str, new: str) -> dict[str, list]:
    """{"changed": [{"old", "new"}], "added": [...], "removed": [...]}, ignoring spaces and punctuation."""
    before, after = split_sentences(old), split_sentences(new)
    # Look in the whole other text. A sentence that only moved, or is wrapped differently, is still there.
    old_words, new_words = _words(old), _words(new)
    gone = [s for s in before if _words(s) not in new_words]
    fresh = [s for s in after if _words(s) not in old_words]

    changed = []
    for sentence in list(gone)[:500]:
        best = difflib.get_close_matches(sentence, fresh, n=1, cutoff=SAME_SENTENCE)
        if best:
            changed.append({"old": sentence, "new": best[0]})
            gone.remove(sentence)
            fresh.remove(best[0])
    return {"changed": changed[:MOST_SHOWN], "added": fresh[:MOST_SHOWN], "removed": gone[:MOST_SHOWN]}


def find_outdated_answers(file_name: str, new_text: str, chats_dir: Path) -> list[dict]:
    """Saved answers that were proved by words which are no longer in this file."""
    words = _words(new_text)
    outdated = []
    for chat_id in list_chats(chats_dir):
        messages = load_chat(get_chat_path(chats_dir, chat_id))
        for question, answer in zip(messages, messages[1:], strict=False):
            if question["role"] != "user" or answer["role"] != "assistant":
                continue
            lost = [
                quote["text"]
                for source in answer.get("sources", [])
                if source["file_name"] == file_name
                for quote in source.get("quotes", [])
                if _words(quote["text"]) not in words
            ]
            if lost:
                outdated.append({"chat_id": chat_id, "question": question["content"], "quote": lost[0]})
    return outdated


def describe_change(file_name: str, old: str, new: str, chats_dir: Path) -> dict | None:
    difference = compare_versions(old, new)
    if not any(difference.values()):
        return None
    return {
        "file": file_name,
        "when": datetime.now().isoformat(timespec="minutes"),
        **difference,
        "outdated": find_outdated_answers(file_name, new, chats_dir),
    }
