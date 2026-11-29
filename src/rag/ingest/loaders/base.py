"""Shared helpers of the loaders: reading, newline normalization, titles, Document assembly."""

import unicodedata
from collections.abc import Mapping
from itertools import pairwise
from pathlib import Path

from markdown_it import MarkdownIt

from rag.core.config import SourceConfig
from rag.core.errors import LoaderError
from rag.core.ids import doc_id, normalize_path, sha256_hex
from rag.core.types import DocType, Document, PageSpan

# Document.meta key for a non-fatal problem; ingest copies it into the manifest (TS§5.2).
WARNING_KEY = "warning"
BOM = chr(0xFEFF)  # not a literal: an invisible character in the source is unreadable

_COMMONMARK = MarkdownIt("commonmark")  # the same block structure as the prose chunker


def read_bytes(path: Path) -> bytes:
    """The raw file; OS errors become `LoaderError`."""
    try:
        return path.read_bytes()
    except OSError as exc:
        raise LoaderError(path, f"cannot read: {exc.strerror or exc}") from None


def decode(raw: bytes) -> tuple[str, str | None]:
    """UTF-8 text and a warning if bytes had to be replaced. A leading BOM is dropped."""
    try:
        text, warning = raw.decode("utf-8"), None
    except UnicodeDecodeError:
        text, warning = raw.decode("utf-8", errors="replace"), "not valid UTF-8; bytes replaced"
    return text.removeprefix(BOM), warning


def normalize_newlines(text: str) -> str:
    """CRLF and lone CR become LF; nothing else changes, so line i stays line i."""
    return text.replace("\r\n", "\n").replace("\r", "\n")


def first_heading(markdown: str) -> str | None:
    """Text of the first ATX heading (`# …` … `###### …`) with a title, as CommonMark parses it.

    A heading in a list item or a quote counts; text in a code or HTML block, a setext heading
    and an empty `#` do not (ADR-005).
    """
    for token, inline in pairwise(_COMMONMARK.parse(markdown)):
        if (
            token.type == "heading_open"
            and token.markup.startswith("#")  # ATX, not setext
            and (title := inline.content.strip())
        ):
            return title
    return None


def relative_path(path: Path, source: SourceConfig) -> str:
    """Path of `path` inside the source: POSIX, NFC (TS§4)."""
    try:
        rel = path.relative_to(source.path).as_posix()
    except ValueError:
        raise LoaderError(path, f"not inside source {source.id!r} ({source.path})") from None
    return normalize_path(unicodedata.normalize("NFC", rel))


def make_document(
    path: Path,
    source: SourceConfig,
    *,
    raw: bytes,
    doc_type: DocType,
    text: str,
    language: str | None = None,
    title: str | None = None,
    pages: tuple[PageSpan, ...] = (),
    meta: Mapping[str, str] | None = None,
    warning: str | None = None,
) -> Document:
    """Assemble a `Document`; ids and hashes are computed here only."""
    rel = relative_path(path, source)
    stat = path.stat()
    all_meta = dict(meta or {})
    if warning:
        all_meta[WARNING_KEY] = warning
    return Document(
        doc_id=doc_id(source.id, rel),
        source_id=source.id,
        path=rel,
        doc_type=doc_type,
        language=language,
        title=title or path.name,
        text=text,
        content_hash=sha256_hex(raw),
        mtime=stat.st_mtime,
        size=stat.st_size,
        pages=pages,
        meta=all_meta,
    )
