"""Keep the chat on disk, so it survives a page refresh or a restart."""

import json
import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)


def load_chat(path: Path) -> list[dict]:
    if not path.exists():
        return []
    try:
        messages = json.loads(path.read_text(encoding="utf-8"))
        if not all(m["role"] in ("user", "assistant") and isinstance(m["content"], str) for m in messages):
            raise ValueError("unexpected message format")
        return messages
    except (ValueError, KeyError, TypeError):
        backup = path.with_suffix(".damaged.json")
        os.replace(path, backup)
        logger.warning("The saved chat could not be read. It was moved to %s", backup)
        return []


def save_chat(path: Path, messages: list[dict]) -> None:
    """Write to a second file first, so a crash can't leave half a chat behind."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(messages, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(temporary, path)


def delete_chat(path: Path) -> None:
    path.unlink(missing_ok=True)
