"""Internal data structures shared by ingest, store and retrieval (TS§3.1)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, TypedDict

from rag.core.ids import path_prefixes

if TYPE_CHECKING:
    from rag.core.api import SearchFilters

DocType = Literal["code", "markdown", "html", "pdf", "docx", "memory"]
SearchMode = Literal["hybrid", "dense", "bm25"]
Degraded = Literal["reranker_unavailable", "embedder_unavailable", "cache_unavailable"]

U32_MAX = 2**32 - 1  # sparse indices are u32 term hashes (TS§6.1)


@dataclass(frozen=True, slots=True)
class PageSpan:
    """Lines of `Document.text` that belong to one PDF page."""

    page: int  # from 1
    start_line: int  # 1-based, inclusive
    end_line: int


@dataclass(frozen=True, slots=True)
class Document:
    """A loaded file: normalized text plus metadata (TS§5.2)."""

    doc_id: str
    source_id: str
    path: str  # POSIX, relative to the source root, NFC
    doc_type: DocType
    language: str | None  # "python", "typescript", …; None for prose
    title: str | None
    text: str
    content_hash: str  # sha256 of the raw file bytes
    mtime: float
    size: int
    pages: tuple[PageSpan, ...] = ()
    meta: Mapping[str, str] = field(default_factory=dict[str, str])  # memory: author, type, date


@dataclass(frozen=True, slots=True)
class Chunk:
    """A contiguous slice of `Document.text` (TS§3.1 line invariant, TS§5.3)."""

    chunk_id: str
    doc_id: str
    chunk_index: int  # 0..n-1, no gaps
    text: str  # lines start_line..end_line of Document.text, for display
    embed_text: str  # header (TS§5.3) + "\n\n" + text; goes to embed, BM25 and rerank
    token_count: int  # tokens of embed_text
    content_hash: str  # sha256(embed_text)
    start_line: int  # 1-based, inclusive
    end_line: int
    page_start: int | None  # pdf only
    page_end: int | None
    symbol: str | None  # code only
    breadcrumbs: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class SparseVector:
    """BM25 term weights: indices are unique u32 term hashes in ascending order."""

    indices: tuple[int, ...]
    values: tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.indices) != len(self.values):
            raise ValueError("indices and values must have the same length")
        if any(b <= a for a, b in zip(self.indices, self.indices[1:], strict=False)):
            raise ValueError("indices must be unique and ascending")
        if self.indices and not (self.indices[0] >= 0 and self.indices[-1] <= U32_MAX):
            raise ValueError(f"indices must be u32 (0..{U32_MAX})")


class ChunkPayload(TypedDict):
    """Qdrant point payload: the contract between ingest and retrieval (A§4.4, TS§8.2)."""

    chunk_id: str
    doc_id: str
    source_id: str
    doc_type: DocType
    path: str
    path_prefixes: list[str]
    language: str | None
    title: str | None
    breadcrumbs: list[str]
    symbol: str | None
    start_line: int
    end_line: int
    page_start: int | None
    page_end: int | None
    chunk_index: int
    text: str
    content_hash: str
    token_count: int
    indexed_at: str  # ISO-8601 UTC
    index_version: int


def chunk_payload(
    doc: Document, chunk: Chunk, *, indexed_at: str, index_version: int
) -> ChunkPayload:
    """Build the payload of one point; the single place that defines how it is filled."""
    if chunk.doc_id != doc.doc_id:
        raise ValueError(f"chunk {chunk.chunk_id} does not belong to document {doc.doc_id}")
    return ChunkPayload(
        chunk_id=chunk.chunk_id,
        doc_id=doc.doc_id,
        source_id=doc.source_id,
        doc_type=doc.doc_type,
        path=doc.path,
        path_prefixes=path_prefixes(doc.path),
        language=doc.language,
        title=doc.title,
        breadcrumbs=list(chunk.breadcrumbs),
        symbol=chunk.symbol,
        start_line=chunk.start_line,
        end_line=chunk.end_line,
        page_start=chunk.page_start,
        page_end=chunk.page_end,
        chunk_index=chunk.chunk_index,
        text=chunk.text,
        content_hash=chunk.content_hash,
        token_count=chunk.token_count,
        indexed_at=indexed_at,
        index_version=index_version,
    )


@dataclass(frozen=True, slots=True)
class EmbeddedChunk:
    """A point ready for upsert."""

    point_id: str  # = chunk_id
    dense: Sequence[float]
    sparse: SparseVector
    payload: ChunkPayload


@dataclass(frozen=True, slots=True)
class StoreQuery:
    """One store search: dense and/or sparse branch with the same filters (TS§8.4)."""

    dense: Sequence[float] | None  # None: no dense branch
    sparse: SparseVector | None  # None: no bm25 branch
    filters: SearchFilters
    prefetch_limit: int
    limit: int

    def __post_init__(self) -> None:
        if self.dense is None and self.sparse is None:
            raise ValueError("StoreQuery needs a dense or a sparse vector")


@dataclass(frozen=True, slots=True)
class Candidate:
    """A search result from the store, before rerank and post-processing."""

    chunk_id: str
    score: float  # RRF, or the score of the only branch
    payload: ChunkPayload
