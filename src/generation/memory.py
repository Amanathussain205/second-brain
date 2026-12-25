"""Short-term memory: which parts of the chat to reuse for the next question.

A message is a dict: {"role": "user" | "assistant", "content": str}. Assistant
messages may also have "sources" (list of dicts with a chunk "id") and "error".
"collection" says where the question was asked. None or missing means all notes.

Follow-ups are handled without asking the LLM to rewrite the question, because
that would double the number of requests, and hosted free tiers limit those.
"""

from src.generation.citations import remove_citations

TURNS_WITH_SOURCES = 3  # how far back a follow-up can reuse an answer's passages


def messages_in_collection(messages: list[dict], collection: str | None) -> list[dict]:
    """The chat a question may build on. Answers from elsewhere could hold other notes' facts."""
    if collection is None:
        return messages
    return [m for m in messages if m.get("collection") == collection]


def complete_turns(messages: list[dict]) -> list[tuple[dict, dict]]:
    """Pair each question with its answer. Failed answers are left out."""
    return [
        (question, answer)
        for question, answer in zip(messages, messages[1:])
        if question["role"] == "user" and answer["role"] == "assistant" and not answer.get("error")
    ]


def recent_history(messages: list[dict], max_chars: int) -> list[tuple[str, str]]:
    """The newest turns that fit the budget, oldest first, ready for a chat prompt."""
    history: list[tuple[str, str]] = []
    used = 0
    for question, answer in reversed(complete_turns(messages)):
        # Old source numbers mean nothing next to the new sources.
        reply = remove_citations(answer["content"])
        size = len(question["content"]) + len(reply)
        if used + size > max_chars:
            if not history:  # always remember the last turn, even if it must be shortened
                history = [("human", question["content"][:max_chars]), ("ai", reply[:max_chars])]
            break
        history = [("human", question["content"]), ("ai", reply), *history]
        used += size
    return history


def recent_source_ids(messages: list[dict], limit: int) -> list[str]:
    """Chunk ids cited by the latest answer that had sources, so 'it' keeps its evidence."""
    for _, answer in reversed(complete_turns(messages)[-TURNS_WITH_SOURCES:]):
        ids = [source["id"] for source in answer.get("sources", []) if source.get("id")]
        if ids:
            return ids[:limit]
    return []


def last_question(messages: list[dict]) -> str | None:
    turns = complete_turns(messages)
    return turns[-1][0]["content"] if turns else None
