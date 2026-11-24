"""Interfaces between modules (A§4.8, TS§3.3, ADR-001). Fakes live in `rag.core.fakes`."""

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

from rag.core.config import SourceConfig
from rag.core.types import (
    Candidate,
    Chunk,
    ChunkPayload,
    DocType,
    Document,
    EmbeddedChunk,
    SparseVector,
    StoreQuery,
)


class Loader(Protocol):
    """Turns one file into a `Document` (TS§5.2)."""

    def supports(self, path: Path) -> bool: ...

    def load(self, path: Path, source: SourceConfig) -> Document: ...


class Chunker(Protocol):
    """Splits a document into chunks that obey the line invariant (TS§3.1, TS§5.3)."""

    def chunk(self, doc: Document) -> list[Chunk]: ...


class TokenCounter(Protocol):
    """Token counting with the embedding model's tokenizer (TS§3.3)."""

    def count(self, text: str) -> int: ...

    def truncate(self, text: str, max_tokens: int) -> str: ...


class SparseEncoder(Protocol):
    """Code-aware BM25 (TS§6). The doc type decides whether stop words are removed."""

    def count_terms(self, text: str, doc_type: DocType) -> int: ...

    def encode_documents(
        self, texts: Sequence[str], doc_types: Sequence[DocType]
    ) -> list[SparseVector]: ...

    def encode_query(self, text: str) -> SparseVector: ...


class DenseEmbedder(Protocol):
    """Dense embeddings; queries get the instruction prefix, documents do not (TS§7.2)."""

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    async def embed_query(self, text: str) -> list[float]: ...


class Reranker(Protocol):
    """Cross-encoder scores in [0, 1], in the order of `passages` (TS§7.2)."""

    async def rerank(self, query: str, passages: Sequence[str]) -> list[float]: ...


class VectorStore(Protocol):
    """Points of one collection (TS§8)."""

    async def upsert(self, chunks: Sequence[EmbeddedChunk]) -> None: ...

    async def delete_docs(self, doc_ids: Sequence[str]) -> None: ...

    async def delete_points(self, point_ids: Sequence[str]) -> None: ...

    async def retrieve(self, point_ids: Sequence[str]) -> list[ChunkPayload]: ...

    async def search(self, q: StoreQuery) -> list[Candidate]: ...


class IndexAdmin(Protocol):
    """Collections and the alias for blue-green rebuilds (TS§8.3)."""

    async def ensure_collection(self, name: str) -> None: ...

    async def alias_target(self) -> str | None: ...

    async def switch_alias(self, name: str) -> None: ...

    async def drop_collection(self, name: str) -> None: ...

    def store(self, collection: str | None = None) -> VectorStore: ...


class Cache(Protocol):
    """Byte cache with TTL (TS§10). The batch methods are for L3 (MGET / pipelined SET)."""

    async def get(self, key: str) -> bytes | None: ...

    async def set(self, key: str, value: bytes, ttl_s: int) -> None: ...

    async def get_many(self, keys: Sequence[str]) -> list[bytes | None]: ...

    async def set_many(self, items: Sequence[tuple[str, bytes]], ttl_s: int) -> None: ...
