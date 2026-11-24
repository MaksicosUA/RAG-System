"""Loaders turn one file into a `Document` (TS§5.2). `loader_for` picks the one for a path."""

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from rag.core.config import SourceConfig
from rag.core.errors import LoaderError
from rag.core.protocols import Loader
from rag.core.types import Document
from rag.ingest.loaders.code import CodeLoader
from rag.ingest.loaders.docx import DocxLoader
from rag.ingest.loaders.html import HtmlLoader
from rag.ingest.loaders.markdown import MarkdownLoader
from rag.ingest.loaders.pdf import PdfLoader
from rag.ingest.scanner import ScanResult, Skipped, scan

LOADERS: tuple[Loader, ...] = (
    CodeLoader(),
    MarkdownLoader(),
    HtmlLoader(),
    PdfLoader(),
    DocxLoader(),
)


def loader_for(path: Path) -> Loader | None:
    """The loader that supports `path`, or None (the scanner skips it as unsupported)."""
    return next((loader for loader in LOADERS if loader.supports(path)), None)


def load_file(path: Path, source: SourceConfig) -> Document:
    """Load one file; raises `LoaderError` if there is no loader or the file is broken."""
    loader = loader_for(path)
    if loader is None:
        raise LoaderError(path, "no loader for this file type")
    return loader.load(path, source)


@dataclass(frozen=True, slots=True)
class LoadedSource:
    """Result of scanning and loading a whole source; one broken file never stops the rest."""

    documents: tuple[Document, ...]
    errors: tuple[LoaderError, ...]
    skipped: tuple[Skipped, ...]


def iter_documents(scanned: ScanResult, source: SourceConfig) -> Iterator[Document | LoaderError]:
    """Load the scanned files in order, yielding the error instead of raising it."""
    for f in scanned.files:
        try:
            yield load_file(f.abs_path, source)
        except LoaderError as exc:
            yield exc


def load_source(source: SourceConfig) -> LoadedSource:
    """Scan `source` and load every file it keeps."""
    scanned = scan(source)
    documents: list[Document] = []
    errors: list[LoaderError] = []
    for item in iter_documents(scanned, source):
        if isinstance(item, LoaderError):
            errors.append(item)
        else:
            documents.append(item)
    return LoadedSource(tuple(documents), tuple(errors), scanned.skipped)
