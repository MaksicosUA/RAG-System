"""Identifiers, hashes and canonical serialization (TS§4)."""

import hashlib
import unicodedata
import uuid
from typing import Any

import orjson

NAMESPACE_RAG = uuid.uuid5(uuid.NAMESPACE_URL, "rag-system")


def normalize_path(path: str) -> str:
    """POSIX, relative, NFC, without "./" or trailing "/" (TS§4).

    "\\" is not a separator: on Linux it is an ordinary filename character, so `a\\b.md` and
    `a/b.md` are different files and must get different ids.
    """
    path = unicodedata.normalize("NFC", path)
    parts = [p for p in path.split("/") if p not in ("", ".")]
    if not parts or ".." in parts or path.startswith("/"):
        raise ValueError(f"not a relative path inside a source: {path!r}")
    return "/".join(parts)


def doc_id(source_id: str, path: str) -> str:
    """Stable document id: sha1 of "<source_id>:<normalized path>"."""
    return hashlib.sha1(f"{source_id}:{normalize_path(path)}".encode()).hexdigest()


def chunk_id(doc_id: str, chunk_index: int) -> str:
    """Stable point id (UUID string), so re-indexing overwrites the same points."""
    if chunk_index < 0:
        raise ValueError("chunk_index must be >= 0")
    return str(uuid.uuid5(NAMESPACE_RAG, f"{doc_id}:{chunk_index}"))


def sha256_hex(data: bytes | str) -> str:
    """sha256 as hex; str is encoded as UTF-8."""
    if isinstance(data, str):
        data = data.encode()
    return hashlib.sha256(data).hexdigest()


def path_prefixes(path: str) -> list[str]:
    """Every prefix of a path, for the keyword-indexed path filter (TS§8.2)."""
    parts = normalize_path(path).split("/")
    return ["/".join(parts[: i + 1]) for i in range(len(parts))]


def canonical_json(obj: Any) -> bytes:
    """Key-order independent JSON for cache keys. Dump pydantic models with mode="json" first."""
    return orjson.dumps(obj, option=orjson.OPT_SORT_KEYS)
