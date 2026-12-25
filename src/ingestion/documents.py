"""Add, list and remove single documents while the app is running.

The file in data/raw and its chunks in Chroma must always match, so every
change to a document goes through this module.

A collection is a folder inside data/raw, so the files alone say which document
belongs where, and rebuilding the index keeps the grouping. Documents directly in
data/raw are in no collection. A collection exists as long as it has a document.
"""

import logging
import os
import re
import tempfile
from collections import Counter
from datetime import datetime
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document

from src.config import settings
from src.ingestion.errors import DocumentError
from src.ingestion.loader import LOADERS, load_file
from src.ingestion.splitter import split_documents
from src.ingestion.store import index_chunks, make_chunk_id

logger = logging.getLogger(__name__)

NO_COLLECTION = ""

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


def clean_collection_name(name: str) -> str:
    """Check a collection name typed by the user. Empty means no collection."""
    name = " ".join(name.split())
    if not name:
        return NO_COLLECTION
    if re.search(r'[<>:"/\\|?*\x00-\x1f]', name) or name.startswith(".") or name.endswith("."):
        raise DocumentError("A collection name can't contain / \\ : * ? \" < > | or start or end with a dot.")
    if len(name) > 50 or name.split(".")[0].strip().lower() in _RESERVED_NAMES:
        raise DocumentError("This collection name can't be used. Choose a different, shorter name.")
    if settings.raw_data_dir.exists():  # "university" and "University" are one folder on Windows
        for folder in settings.raw_data_dir.iterdir():
            if folder.is_dir() and folder.name.lower() == name.lower():
                return folder.name
    return name


def get_collection(name: str) -> str:
    """The collection of a document, given its path inside data/raw."""
    return name.split("/")[0] if "/" in name else NO_COLLECTION


def get_source(name: str) -> str:
    """The "source" metadata of a document's chunks, given its path inside data/raw."""
    return str(settings.raw_data_dir / name)


def _find_same_name(name: str) -> Path | None:
    return next((p for p in settings.raw_data_dir.rglob("*") if p.is_file() and p.name.lower() == name.lower()), None)


def _remove_empty_folder(folder: Path) -> None:
    if folder != settings.raw_data_dir and folder.exists() and not any(folder.iterdir()):
        folder.rmdir()


def _find_same_content(data: bytes) -> Path | None:
    for path in settings.raw_data_dir.rglob("*"):
        if path.is_file() and path.stat().st_size == len(data) and path.read_bytes() == data:
            return path
    return None


def add_document(
    store: Chroma, name: str, data: bytes, replace: bool = False, collection: str = NO_COLLECTION
) -> int:
    """Check, index and save one uploaded file. Returns how many chunks it became.

    The file is saved last, so a failed upload leaves the old version untouched.
    A replaced file stays in the collection it is in.
    """
    name = clean_file_name(name)
    collection = clean_collection_name(collection)
    if len(data) > settings.max_upload_mb * 1024 * 1024:
        raise DocumentError(f"This file is larger than {settings.max_upload_mb} MB.")

    settings.raw_data_dir.mkdir(parents=True, exist_ok=True)
    # One name is used once in all collections, so an answer's source is never ambiguous.
    target = _find_same_name(name) or settings.raw_data_dir / collection / name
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
        target.parent.mkdir(exist_ok=True)
        os.replace(temporary, target)
    return len(chunks)


def list_documents(store: Chroma, collection: str | None = None) -> dict[str, int]:
    """Indexed documents (path inside data/raw) and their number of chunks. None means all."""
    metadatas = store.get(include=["metadatas"])["metadatas"]
    counts = Counter(
        Path(m["source"]).relative_to(settings.raw_data_dir).as_posix() for m in metadatas
    )
    return {name: n for name, n in sorted(counts.items()) if collection in (None, get_collection(name))}


def _check_inside_notes_folder(source: Path) -> None:
    if not source.resolve().is_relative_to(settings.raw_data_dir.resolve()):
        raise DocumentError("This document is outside the notes folder.")


def move_document(store: Chroma, name: str, collection: str) -> str:
    """Move a document to another collection and return its new path. Nothing is embedded again."""
    collection = clean_collection_name(collection)
    source = settings.raw_data_dir / name
    _check_inside_notes_folder(source)
    target = settings.raw_data_dir / collection / source.name
    if target == source:
        return name
    if not source.exists():
        raise DocumentError("The file of this document is missing, so it can't be moved.")
    if target.exists():
        raise DocumentError("That collection already has a file with this name.")

    old = store.get(where={"source": str(source)}, include=["documents", "metadatas", "embeddings"])
    chunks = [
        Document(page_content=text, metadata={**metadata, "source": str(target)})
        for text, metadata in zip(old["documents"], old["metadatas"], strict=True)
    ]
    new_ids = [make_chunk_id(chunk) for chunk in chunks]
    if chunks:
        store._collection.upsert(
            ids=new_ids,
            documents=old["documents"],
            embeddings=old["embeddings"],
            metadatas=[chunk.metadata for chunk in chunks],
        )
    try:
        target.parent.mkdir(exist_ok=True)
        os.replace(source, target)
    except OSError as error:  # e.g. the file is open in Word
        if new_ids:
            store.delete(ids=new_ids)
        _remove_empty_folder(target.parent)
        raise DocumentError("Windows couldn't move this file. Close it in other programs and try again.") from error
    if old["ids"]:
        store.delete(ids=old["ids"])
    _remove_empty_folder(source.parent)
    return target.relative_to(settings.raw_data_dir).as_posix()


def remove_document(store: Chroma, name: str) -> None:
    """Take a document out of the search index and move its file to data/removed."""
    source = settings.raw_data_dir / name
    _check_inside_notes_folder(source)

    ids = store.get(where={"source": str(source)}, include=[])["ids"]
    if source.exists():
        removed_dir = settings.raw_data_dir.parent / "removed"
        removed_dir.mkdir(exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        os.replace(source, removed_dir / f"{stamp}_{source.name}")
    if ids:
        store.delete(ids=ids)
    _remove_empty_folder(source.parent)
    settings.notes_cache_file.unlink(missing_ok=True)  # may hold text from this document
    logger.info("Removed %s (%d chunks)", name, len(ids))
