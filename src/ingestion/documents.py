"""Add, list and remove single documents while the app is running.

The file in data/raw and its chunks in Chroma must always match, so every
change to a document goes through this module.
"""

import logging
import os
import re
import tempfile
from collections import Counter
from datetime import datetime
from pathlib import Path

from langchain_chroma import Chroma

from src.config import settings
from src.ingestion.errors import DocumentError
from src.ingestion.loader import LOADERS, load_file
from src.ingestion.splitter import split_documents
from src.ingestion.store import index_chunks

logger = logging.getLogger(__name__)

_RESERVED_NAMES = {"con", "prn", "aux", "nul"} | {f"{p}{n}" for p in ("com", "lpt") for n in range(1, 10)}


def clean_file_name(name: str) -> str:
    """Keep only the file name, without folders or characters Windows forbids."""
    name = re.split(r"[\\/]", name)[-1]
    name = re.sub(r'[<>:"|?*\x00-\x1f]', "_", name).strip(" .")
    path = Path(name)
    if not path.stem or path.stem.split(".")[0].strip().lower() in _RESERVED_NAMES or len(name) > 150:
        raise DocumentError("This file name can't be used. Rename the file and try again.")
    if path.suffix.lower() not in LOADERS:
        raise DocumentError(f"This file type isn't supported. Use {', '.join(sorted(LOADERS))}.")
    return name


def _find_same_content(data: bytes) -> Path | None:
    for path in settings.raw_data_dir.rglob("*"):
        if path.is_file() and path.stat().st_size == len(data) and path.read_bytes() == data:
            return path
    return None


def add_document(store: Chroma, name: str, data: bytes, replace: bool = False) -> int:
    """Check, index and save one uploaded file. Returns how many chunks it became.

    The file is saved last, so a failed upload leaves the old version untouched.
    """
    name = clean_file_name(name)
    if len(data) > settings.max_upload_mb * 1024 * 1024:
        raise DocumentError(f"This file is larger than {settings.max_upload_mb} MB.")

    settings.raw_data_dir.mkdir(parents=True, exist_ok=True)
    target = settings.raw_data_dir / name
    same = _find_same_content(data)
    if same and same != target:
        raise DocumentError(f"You already have this content, saved as {same.name}.")
    if target.exists() and not same and not replace:
        raise DocumentError("You already have a different file with this name. Tick 'Replace' to update it.")

    # The temporary folder is on the same drive, so the final move can't half-finish.
    with tempfile.TemporaryDirectory(dir=settings.raw_data_dir.parent) as folder:
        temporary = Path(folder) / name
        temporary.write_bytes(data)
        try:
            docs = load_file(temporary)
        except UnicodeDecodeError as error:
            raise DocumentError("This file isn't plain text in UTF-8. Save it as UTF-8 and try again.") from error

        docs = [doc for doc in docs if doc.page_content.strip()]
        if not docs:
            raise DocumentError("No readable text was found in this file.")
        for doc in docs:
            doc.metadata["source"] = str(target)

        chunks = split_documents(docs)
        if len(chunks) > settings.max_chunks_per_file:
            raise DocumentError("This file has too much text. Split it into smaller files.")

        index_chunks(store, chunks)
        os.replace(temporary, target)
    return len(chunks)


def list_documents(store: Chroma) -> dict[str, int]:
    """Every indexed document (path inside data/raw) and its number of chunks."""
    metadatas = store.get(include=["metadatas"])["metadatas"]
    counts = Counter(
        Path(m["source"]).relative_to(settings.raw_data_dir).as_posix() for m in metadatas
    )
    return dict(sorted(counts.items()))


def remove_document(store: Chroma, name: str) -> None:
    """Take a document out of the search index and move its file to data/removed."""
    source = settings.raw_data_dir / name
    if not source.resolve().is_relative_to(settings.raw_data_dir.resolve()):
        raise DocumentError("This document is outside the notes folder.")

    ids = store.get(where={"source": str(source)}, include=[])["ids"]
    if source.exists():
        removed_dir = settings.raw_data_dir.parent / "removed"
        removed_dir.mkdir(exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        os.replace(source, removed_dir / f"{stamp}_{source.name}")
    if ids:
        store.delete(ids=ids)
    settings.notes_cache_file.unlink(missing_ok=True)  # may hold text from this document
    logger.info("Removed %s (%d chunks)", name, len(ids))
