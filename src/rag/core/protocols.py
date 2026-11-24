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

    def supports(self, path: Path) -> bool:
        """True if this loader handles the file (by extension or name)."""
        ...

    def load(self, path: Path, source: SourceConfig) -> Document:
        """Read and normalize the file; raise `LoaderError` if it cannot be parsed."""
        ...


class Chunker(Protocol):
    """Splits a document into chunks that obey the line invariant (TS§3.1, TS§5.3)."""

    def chunk(self, doc: Document) -> list[Chunk]:
        """Chunks in order, `chunk_index` 0..n-1 without gaps."""
        ...


class TokenCounter(Protocol):
    """Token counting with the embedding model's tokenizer (TS§3.3)."""

    def count(self, text: str) -> int:
        """Number of tokens in `text`."""
        ...

    def truncate(self, text: str, max_tokens: int) -> str:
        """`text` cut right after its `max_tokens`-th token (the whole text if it is shorter).

        The result is a prefix of `text` with at most `max_tokens` tokens and no trailing
        whitespace after the last kept token; `max_tokens <= 0` gives "".
        """
        ...


class SparseEncoder(Protocol):
    """Code-aware BM25 (TS§6). The doc type decides whether stop words are removed."""

    def count_terms(self, text: str, doc_type: DocType) -> int:
        """Number of terms (with repeats) BM25 sees in `text`; used to compute avgdl."""
        ...

    def encode_documents(
        self, texts: Sequence[str], doc_types: Sequence[DocType]
    ) -> list[SparseVector]:
        """BM25 TF weights per text; `doc_types[i]` belongs to `texts[i]`."""
        ...

    def encode_query(self, text: str) -> SparseVector:
        """Weight 1.0 per unique query term; IDF is applied by Qdrant."""
        ...


class DenseEmbedder(Protocol):
    """Dense embeddings; queries get the instruction prefix, documents do not (TS§7.2)."""

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """One normalized vector per text, in input order; batches as needed."""
        ...

    async def embed_query(self, text: str) -> list[float]:
        """Normalized vector of a search query (with the query instruction)."""
        ...


class Reranker(Protocol):
    """Cross-encoder scores in [0, 1], in the order of `passages` (TS§7.2)."""

    async def rerank(self, query: str, passages: Sequence[str]) -> list[float]:
        """Relevance of each passage to `query`; raises `ProviderUnavailable` on failure."""
        ...


class VectorStore(Protocol):
    """Points of one collection (TS§8)."""

    async def upsert(self, chunks: Sequence[EmbeddedChunk]) -> None:
        """Insert or overwrite points by `point_id`; returns once they are searchable."""
        ...

    async def delete_docs(self, doc_ids: Sequence[str]) -> None:
        """Delete every point of these documents."""
        ...

    async def delete_points(self, point_ids: Sequence[str]) -> None:
        """Delete these points; unknown ids are ignored."""
        ...

    async def retrieve(self, point_ids: Sequence[str]) -> list[ChunkPayload]:
        """Payloads of the points that exist, in the order of `point_ids`."""
        ...

    async def search(self, q: StoreQuery) -> list[Candidate]:
        """Dense, sparse or hybrid (RRF) search with `q.filters` on every branch."""
        ...


class IndexAdmin(Protocol):
    """Collections and the alias for blue-green rebuilds (TS§8.3)."""

    async def ensure_collection(self, name: str) -> None:
        """Create the collection with the TS§8.1 schema unless it exists."""
        ...

    async def alias_target(self) -> str | None:
        """The collection the alias points to, or None if there is no alias yet."""
        ...

    async def switch_alias(self, name: str) -> None:
        """Point the alias at `name` atomically."""
        ...

    async def drop_collection(self, name: str) -> None:
        """Delete a collection that the alias no longer uses."""
        ...

    def store(self, collection: str | None = None) -> VectorStore:
        """A `VectorStore` for `collection`, or for the alias when None."""
        ...


class Cache(Protocol):
    """Byte cache with TTL (TS§10). The batch methods are for L3 (MGET / pipelined SET)."""

    async def get(self, key: str) -> bytes | None:
        """The value, or None if missing or expired."""
        ...

    async def set(self, key: str, value: bytes, ttl_s: int) -> None:
        """Store `value` for `ttl_s` seconds."""
        ...

    async def get_many(self, keys: Sequence[str]) -> list[bytes | None]:
        """Values in the order of `keys`, None where missing."""
        ...

    async def set_many(self, items: Sequence[tuple[str, bytes]], ttl_s: int) -> None:
        """Store all items with the same TTL."""
        ...
