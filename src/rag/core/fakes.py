"""Test doubles for the protocols in `rag.core.protocols` (TS§3.4, ADR-001 п. 7).

They need no network, GPU or running services, and behave deterministically.
"""

import hashlib
import math
import random
import re
import time
from collections.abc import Callable, Sequence
from typing import cast

from qdrant_client import AsyncQdrantClient
from qdrant_client import models as qm

from rag.core.api import SearchFilters
from rag.core.types import Candidate, ChunkPayload, EmbeddedChunk, StoreQuery

_TOKEN_RE = re.compile(r"\S+")


class HashEmbedder:
    """Unit vectors seeded by sha256(text): equal texts give equal vectors, no model needed."""

    def __init__(self, dim: int = 8) -> None:
        self.dim = dim
        self.calls = 0  # embed_* invocations, to assert that unchanged files are skipped

    def vector(self, text: str) -> list[float]:
        """The deterministic unit vector of `text`."""
        rng = random.Random(hashlib.sha256(text.encode()).digest())
        raw = [rng.gauss(0.0, 1.0) for _ in range(self.dim)]
        norm = math.sqrt(sum(x * x for x in raw)) or 1.0
        return [x / norm for x in raw]

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """One vector per text; counts as one call."""
        self.calls += 1
        return [self.vector(t) for t in texts]

    async def embed_query(self, text: str) -> list[float]:
        """Same vector as for a document with this text; counts as one call."""
        self.calls += 1
        return self.vector(text)


class IdentityReranker:
    """Keeps the input order with scores in (0, 1], like a real reranker.

    Up to 100 passages: 1.0, 0.99, 0.98, … (TS§3.4). Beyond that the step shrinks to 1/n, so
    scores never reach 0 and stay strictly decreasing.
    """

    async def rerank(self, query: str, passages: Sequence[str]) -> list[float]:
        """Score passages by position only."""
        n = len(passages)
        step = 1.0 / max(n, 100)
        return [1.0 - step * i for i in range(n)]


class WhitespaceTokenCounter:
    """One token per whitespace-separated word."""

    def count(self, text: str) -> int:
        """Number of whitespace-separated words."""
        return len(text.split())

    def truncate(self, text: str, max_tokens: int) -> str:
        """`text` cut right after word number `max_tokens` (TokenCounter.truncate)."""
        if max_tokens <= 0:
            return ""
        for i, match in enumerate(_TOKEN_RE.finditer(text), start=1):
            if i == max_tokens:
                return text[: match.end()]
        return text


class DictCache:
    """In-process cache with TTL; `clock` is injectable for expiry tests."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._data: dict[str, tuple[bytes, float]] = {}

    async def get(self, key: str) -> bytes | None:
        """The value, or None if missing or expired."""
        item = self._data.get(key)
        if item is None:
            return None
        value, expires = item
        if self._clock() >= expires:
            del self._data[key]
            return None
        return value

    async def set(self, key: str, value: bytes, ttl_s: int) -> None:
        """Store `value` until `clock() + ttl_s`."""
        self._data[key] = (value, self._clock() + ttl_s)

    async def get_many(self, keys: Sequence[str]) -> list[bytes | None]:
        """Values in key order, None where missing or expired."""
        return [await self.get(k) for k in keys]

    async def set_many(self, items: Sequence[tuple[str, bytes]], ttl_s: int) -> None:
        """Store all items with the same TTL."""
        for key, value in items:
            await self.set(key, value, ttl_s)


DENSE = "dense"
SPARSE = "bm25"


def _filter(filters: SearchFilters) -> qm.Filter | None:
    must: list[qm.Condition] = []
    for key, values in (
        ("doc_type", filters.doc_type),
        ("source_id", filters.source_id),
        ("language", filters.language),
    ):
        # `is not None`, not truthiness: an empty list must behave like Qdrant (match nothing),
        # so the fake never hides a filter bug that the real store would expose.
        if values is not None:
            must.append(qm.FieldCondition(key=key, match=qm.MatchAny(any=list(values))))
    if filters.path_prefix:
        must.append(
            qm.FieldCondition(key="path_prefixes", match=qm.MatchValue(value=filters.path_prefix))
        )
    return qm.Filter(must=must) if must else None


class MemoryVectorStore:
    """`VectorStore` over an in-memory Qdrant collection (same IDF and RRF as the server)."""

    def __init__(self, client: AsyncQdrantClient, collection: str) -> None:
        self.client = client
        self.collection = collection

    @classmethod
    async def create(cls, dim: int = 8, collection: str = "kb") -> "MemoryVectorStore":
        """A fresh client with one ready collection."""
        index = MemoryIndex(dim=dim)
        await index.ensure_collection(collection)
        return cls(index.client, collection)

    async def upsert(self, chunks: Sequence[EmbeddedChunk]) -> None:
        """Insert or overwrite points by id."""
        if not chunks:
            return
        points = [
            qm.PointStruct(
                id=c.point_id,
                vector={
                    DENSE: list(c.dense),
                    SPARSE: qm.SparseVector(
                        indices=list(c.sparse.indices), values=list(c.sparse.values)
                    ),
                },
                payload=dict(c.payload),
            )
            for c in chunks
        ]
        await self.client.upsert(self.collection, points=points, wait=True)

    async def delete_docs(self, doc_ids: Sequence[str]) -> None:
        """Delete every point of these documents."""
        if not doc_ids:
            return
        selector = qm.FilterSelector(
            filter=qm.Filter(
                must=[qm.FieldCondition(key="doc_id", match=qm.MatchAny(any=list(doc_ids)))]
            )
        )
        await self.client.delete(self.collection, points_selector=selector, wait=True)

    async def delete_points(self, point_ids: Sequence[str]) -> None:
        """Delete these points; unknown ids are ignored."""
        if not point_ids:
            return
        selector = qm.PointIdsList(points=list(point_ids))
        await self.client.delete(self.collection, points_selector=selector, wait=True)

    async def retrieve(self, point_ids: Sequence[str]) -> list[ChunkPayload]:
        """Payloads of existing points, in the order of `point_ids`."""
        records = await self.client.retrieve(self.collection, ids=list(point_ids))
        by_id = {str(r.id): cast(ChunkPayload, r.payload) for r in records}
        return [by_id[i] for i in point_ids if i in by_id]

    async def search(self, q: StoreQuery) -> list[Candidate]:
        """Dense, sparse or hybrid (RRF) search, filters on every branch."""
        flt = _filter(q.filters)
        sparse = (
            qm.SparseVector(indices=list(q.sparse.indices), values=list(q.sparse.values))
            if q.sparse is not None
            else None
        )
        if q.dense is not None and sparse is not None:
            result = await self.client.query_points(
                self.collection,
                prefetch=[
                    qm.Prefetch(
                        query=list(q.dense), using=DENSE, limit=q.prefetch_limit, filter=flt
                    ),
                    qm.Prefetch(query=sparse, using=SPARSE, limit=q.prefetch_limit, filter=flt),
                ],
                query=qm.FusionQuery(fusion=qm.Fusion.RRF),
                limit=q.limit,
                with_payload=True,
            )
        elif q.dense is not None:
            result = await self.client.query_points(
                self.collection, query=list(q.dense), using=DENSE, query_filter=flt,
                limit=q.limit, with_payload=True,
            )  # fmt: skip
        else:
            result = await self.client.query_points(
                self.collection, query=sparse, using=SPARSE, query_filter=flt,
                limit=q.limit, with_payload=True,
            )  # fmt: skip
        return [
            Candidate(chunk_id=str(p.id), score=p.score, payload=cast(ChunkPayload, p.payload))
            for p in result.points
        ]


class MemoryIndex:
    """`IndexAdmin` over one in-memory Qdrant client: collections plus the alias."""

    def __init__(self, dim: int = 8, alias: str = "kb") -> None:
        self.client = AsyncQdrantClient(location=":memory:")
        self.dim = dim
        self.alias = alias

    async def ensure_collection(self, name: str) -> None:
        """Create the collection (dense + bm25 with IDF) unless it exists."""
        if await self.client.collection_exists(name):
            return
        await self.client.create_collection(
            name,
            vectors_config={DENSE: qm.VectorParams(size=self.dim, distance=qm.Distance.COSINE)},
            sparse_vectors_config={SPARSE: qm.SparseVectorParams(modifier=qm.Modifier.IDF)},
        )

    async def alias_target(self) -> str | None:
        """The collection behind the alias, or None."""
        aliases = await self.client.get_aliases()
        for alias in aliases.aliases:
            if alias.alias_name == self.alias:
                return alias.collection_name
        return None

    async def switch_alias(self, name: str) -> None:
        """Point the alias at `name` in one atomic update."""
        actions: list[qm.AliasOperations] = []
        if await self.alias_target() is not None:
            actions.append(
                qm.DeleteAliasOperation(delete_alias=qm.DeleteAlias(alias_name=self.alias))
            )
        actions.append(
            qm.CreateAliasOperation(
                create_alias=qm.CreateAlias(collection_name=name, alias_name=self.alias)
            )
        )
        await self.client.update_collection_aliases(change_aliases_operations=actions)

    async def drop_collection(self, name: str) -> None:
        """Delete the collection."""
        await self.client.delete_collection(name)

    def store(self, collection: str | None = None) -> MemoryVectorStore:
        """A store for `collection`, or for the alias when None."""
        return MemoryVectorStore(self.client, collection or self.alias)
