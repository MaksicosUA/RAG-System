"""Qdrant store (TS§8): the collection schema, blue-green aliases, points and search.

All calls go to the Qdrant REST API. Any failure (unreachable server, HTTP error, timeout)
becomes `StoreError` naming the Qdrant URL, so callers have a single error to handle.
"""

import logging
from collections.abc import Awaitable, Sequence
from typing import cast

import httpx
from qdrant_client import AsyncQdrantClient
from qdrant_client import models as qm
from qdrant_client.http.exceptions import ApiException, ResponseHandlingException

from rag.core.api import SearchFilters
from rag.core.config import QdrantConfig
from rag.core.errors import StoreError
from rag.core.types import Candidate, ChunkPayload, EmbeddedChunk, StoreQuery

log = logging.getLogger(__name__)

DENSE = "dense"
SPARSE = "bm25"
# Keyword indexes of TS§8.1; `path_prefixes` serves the path filter of TS§8.2.
PAYLOAD_INDEXES = ("source_id", "doc_type", "language", "path", "path_prefixes", "doc_id")
_FAILURES = (ApiException, ResponseHandlingException, httpx.HTTPError, OSError, TimeoutError)


def collection_name(config: QdrantConfig, version: int) -> str:
    """The name of collection `version`: `kb_v1`, `kb_v2`, ... (TS§8.3)."""
    return f"{config.collection_prefix}{version}"


def search_filter(filters: SearchFilters) -> qm.Filter | None:
    """`SearchFilters` as one Qdrant `must` filter (TS§8.2), or None when nothing is set.

    Lists become `match: {any: [...]}`; the path prefix is an exact match on `path_prefixes`.
    `SearchFilters` turns an empty list into None, so an empty `any` (match nothing) never
    reaches Qdrant.
    """
    must: list[qm.Condition] = []
    for key, values in (
        ("doc_type", filters.doc_type),
        ("source_id", filters.source_id),
        ("language", filters.language),
    ):
        if values is not None:
            must.append(qm.FieldCondition(key=key, match=qm.MatchAny(any=list(values))))
    if filters.path_prefix:
        must.append(
            qm.FieldCondition(key="path_prefixes", match=qm.MatchValue(value=filters.path_prefix))
        )
    return qm.Filter(must=must) if must else None


async def _call[R](url: str, what: str, operation: Awaitable[R]) -> R:
    try:
        return await operation
    except _FAILURES as exc:
        raise StoreError(f"Qdrant at {url}: {what} failed: {type(exc).__name__}: {exc}") from None


class QdrantStore:
    """`VectorStore` over one collection or alias of a Qdrant server."""

    def __init__(self, client: AsyncQdrantClient, collection: str, config: QdrantConfig) -> None:
        self._client = client
        self.collection = collection
        self._url = config.url
        self._batch = config.upsert_batch
        self._ef = config.search_ef

    async def upsert(self, chunks: Sequence[EmbeddedChunk]) -> None:
        """Insert or overwrite points in batches of `upsert_batch`, each with `wait=true`."""
        for start in range(0, len(chunks), self._batch):
            points = [_point(c) for c in chunks[start : start + self._batch]]
            await _call(
                self._url,
                f"upsert into {self.collection}",
                self._client.upsert(self.collection, points=points, wait=True),
            )

    async def delete_docs(self, doc_ids: Sequence[str]) -> None:
        """Delete every point of these documents (by the `doc_id` payload)."""
        if not doc_ids:
            return
        condition = qm.FieldCondition(key="doc_id", match=qm.MatchAny(any=list(doc_ids)))
        selector = qm.FilterSelector(filter=qm.Filter(must=[condition]))
        await _call(
            self._url,
            f"delete documents from {self.collection}",
            self._client.delete(self.collection, points_selector=selector, wait=True),
        )

    async def delete_points(self, point_ids: Sequence[str]) -> None:
        """Delete these points (a document's tail, TS§5.5); unknown ids are ignored."""
        if not point_ids:
            return
        selector = qm.PointIdsList(points=list(point_ids))
        await _call(
            self._url,
            f"delete points from {self.collection}",
            self._client.delete(self.collection, points_selector=selector, wait=True),
        )

    async def retrieve(self, point_ids: Sequence[str]) -> list[ChunkPayload]:
        """Payloads of the points that exist, in the order of `point_ids`."""
        if not point_ids:
            return []
        records = await _call(
            self._url,
            f"retrieve from {self.collection}",
            self._client.retrieve(
                self.collection, ids=list(point_ids), with_payload=True, with_vectors=False
            ),
        )
        by_id = {str(r.id): cast(ChunkPayload, r.payload) for r in records}
        return [by_id[i] for i in point_ids if i in by_id]

    async def search(self, q: StoreQuery) -> list[Candidate]:
        """Hybrid (RRF over a dense and a bm25 prefetch), dense or bm25 search (TS§8.4).

        The filter goes into every branch; `hnsw_ef = search_ef` on the dense one.
        """
        flt = search_filter(q.filters)
        ef = qm.SearchParams(hnsw_ef=self._ef)
        sparse = (
            qm.SparseVector(indices=list(q.sparse.indices), values=list(q.sparse.values))
            if q.sparse is not None
            else None
        )
        if q.dense is not None and sparse is not None:
            operation = self._client.query_points(
                self.collection,
                prefetch=[
                    qm.Prefetch(
                        query=list(q.dense), using=DENSE, limit=q.prefetch_limit, filter=flt,
                        params=ef,
                    ),
                    qm.Prefetch(query=sparse, using=SPARSE, limit=q.prefetch_limit, filter=flt),
                ],
                query=qm.FusionQuery(fusion=qm.Fusion.RRF),
                limit=q.limit,
                with_payload=True,
            )  # fmt: skip
        elif q.dense is not None:
            operation = self._client.query_points(
                self.collection, query=list(q.dense), using=DENSE, query_filter=flt,
                search_params=ef, limit=q.limit, with_payload=True,
            )  # fmt: skip
        else:
            operation = self._client.query_points(
                self.collection, query=sparse, using=SPARSE, query_filter=flt,
                limit=q.limit, with_payload=True,
            )  # fmt: skip
        result = await _call(self._url, f"search {self.collection}", operation)
        return [
            Candidate(chunk_id=str(p.id), score=p.score, payload=cast(ChunkPayload, p.payload))
            for p in result.points
        ]


def _point(chunk: EmbeddedChunk) -> qm.PointStruct:
    sparse = qm.SparseVector(indices=list(chunk.sparse.indices), values=list(chunk.sparse.values))
    return qm.PointStruct(
        id=chunk.point_id,
        vector={DENSE: list(chunk.dense), SPARSE: sparse},
        payload=dict(chunk.payload),
    )


class QdrantIndex:
    """`IndexAdmin` of a Qdrant server: collections with the TS§8.1 schema and the alias."""

    def __init__(
        self, config: QdrantConfig, dim: int, client: AsyncQdrantClient | None = None
    ) -> None:
        self._config = config
        self._dim = dim
        self.alias = config.alias
        # No version check on construction: it would call the server before any request.
        self.client = client or AsyncQdrantClient(url=config.url, check_compatibility=False)

    async def ensure_collection(self, name: str) -> None:
        """Create `name` with the TS§8.1 schema and its payload indexes unless they exist.

        Safe to call again or concurrently. An existing collection must match the parts of
        TS§8.1 that results depend on (see `_check_schema`), else it is an error.
        """
        url = self._config.url
        if await _call(url, f"check {name}", self.client.collection_exists(name)):
            await self._check_schema(name)
        else:
            hnsw = qm.HnswConfigDiff(
                m=self._config.hnsw.m, ef_construct=self._config.hnsw.ef_construct
            )
            dense = qm.VectorParams(size=self._dim, distance=qm.Distance.COSINE, hnsw_config=hnsw)
            quantization = qm.ScalarQuantization(
                scalar=qm.ScalarQuantizationConfig(type=qm.ScalarType.INT8, always_ram=True)
            )
            try:
                await _call(
                    url,
                    f"create {name}",
                    self.client.create_collection(
                        name,
                        vectors_config={DENSE: dense},
                        sparse_vectors_config={
                            SPARSE: qm.SparseVectorParams(modifier=qm.Modifier.IDF)
                        },
                        quantization_config=quantization,
                    ),
                )
            except StoreError:
                # Created meanwhile by another process: fine if it is there now.
                if not await _call(url, f"check {name}", self.client.collection_exists(name)):
                    raise
                await self._check_schema(name)
        for field in PAYLOAD_INDEXES:  # creating an existing index changes nothing
            await _call(
                url,
                f"index {field} of {name}",
                self.client.create_payload_index(
                    name, field, field_schema=qm.PayloadSchemaType.KEYWORD, wait=True
                ),
            )

    async def _check_schema(self, name: str) -> None:
        """An existing collection must have what search relies on: a `dense` vector of this
        size with the Cosine distance and a `bm25` sparse vector with IDF. HNSW and quantization
        only change speed and memory, so a difference there is a warning.
        """
        info = await _call(self._config.url, f"read {name}", self.client.get_collection(name))
        params = info.config.params
        dense = params.vectors.get(DENSE) if isinstance(params.vectors, dict) else None
        bm25 = (params.sparse_vectors or {}).get(SPARSE)
        problems: list[str] = []
        if dense is None:
            problems.append(f"no named vector {DENSE!r}")
        else:
            if dense.size != self._dim:
                problems.append(f"{DENSE} size {dense.size}, expected {self._dim}")
            if dense.distance != qm.Distance.COSINE:
                problems.append(f"{DENSE} distance {dense.distance.value}, expected Cosine")
        if bm25 is None:
            problems.append(f"no sparse vector {SPARSE!r}")
        elif bm25.modifier != qm.Modifier.IDF:
            modifier = bm25.modifier.value if bm25.modifier else "none"
            problems.append(f"{SPARSE} modifier {modifier}, expected idf")
        if problems:
            raise StoreError(
                f"Qdrant at {self._config.url}: collection {name} does not match TS§8.1: "
                f"{'; '.join(problems)}. Rebuild into a new version (`rag ingest --rebuild`)"
            )
        hnsw = (dense.hnsw_config if dense else None) or info.config.hnsw_config
        expected = (self._config.hnsw.m, self._config.hnsw.ef_construct)
        if (hnsw.m, hnsw.ef_construct) != expected or info.config.quantization_config is None:
            log.warning(
                "collection %s: hnsw m=%s ef_construct=%s, quantization %s; TS§8.1 wants "
                "m=%s ef_construct=%s and int8 (speed and memory only)",
                name, hnsw.m, hnsw.ef_construct, info.config.quantization_config, *expected,
            )  # fmt: skip

    async def alias_target(self) -> str | None:
        """The collection the alias points to, or None if there is no alias yet."""
        aliases = await _call(self._config.url, "read aliases", self.client.get_aliases())
        return next(
            (a.collection_name for a in aliases.aliases if a.alias_name == self.alias), None
        )

    async def switch_alias(self, name: str) -> None:
        """Point the alias at `name`: delete and create in one atomic request (TS§8.3)."""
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
        await _call(
            self._config.url,
            f"point {self.alias} at {name}",
            self.client.update_collection_aliases(change_aliases_operations=actions),
        )

    async def drop_collection(self, name: str) -> None:
        """Delete a collection the alias no longer uses; the one it uses is refused."""
        if await self.alias_target() == name:
            raise StoreError(
                f"Qdrant at {self._config.url}: {name} is behind the alias {self.alias}; "
                "switch the alias first"
            )
        await _call(self._config.url, f"drop {name}", self.client.delete_collection(name))

    def store(self, collection: str | None = None) -> QdrantStore:
        """A `QdrantStore` for `collection`, or for the alias when None."""
        return QdrantStore(self.client, collection or self.alias, self._config)

    async def aclose(self) -> None:
        """Close the HTTP connections of the client."""
        await self.client.close()
