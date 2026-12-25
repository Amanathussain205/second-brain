"""Keep every chat on disk, one file each, so an earlier chat can be opened again."""

import json
import logging
import os
import re
import secrets
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)


def new_chat_id() -> str:
    """The time comes first, so sorting the ids sorts the chats by age."""
    return f"{datetime.now():%Y%m%d-%H%M%S}-{secrets.token_hex(3)}"


def get_chat_path(folder: Path, chat_id: str) -> Path:
    # The id can come from the page address, so it must not be able to point at another file.
    if not re.fullmatch(r"\d{8}-\d{6}-[0-9a-f]{6}", chat_id):
        raise ValueError("Not a chat id")
    return folder / f"{chat_id}.json"


def list_chats(folder: Path) -> dict[str, str]:
    """Chat id -> its first question, newest first."""
    chats = {}
    for path in sorted(folder.glob("*-*-*.json"), reverse=True) if folder.exists() else []:
        messages = load_chat(path)
        first = next((m["content"] for m in messages if m["role"] == "user"), None)
        if first:
            chats[path.stem] = " ".join(first.split())
    return chats


def adopt_old_chat(old_file: Path, folder: Path) -> None:
    """Older versions kept one chat in one file. Make it the first of the earlier chats."""
    if not old_file.exists():
        return
    if load_chat(old_file):  # a damaged file is set aside by load_chat
        when = datetime.fromtimestamp(old_file.stat().st_mtime)
        folder.mkdir(parents=True, exist_ok=True)
        os.replace(old_file, folder / f"{when:%Y%m%d-%H%M%S}-{secrets.token_hex(3)}.json")
    else:
        old_file.unlink(missing_ok=True)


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
