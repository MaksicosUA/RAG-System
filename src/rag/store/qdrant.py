"""Qdrant store (TS§8): the collection schema, blue-green aliases, points and search.

All calls go to the Qdrant REST API. Any failure (unreachable server, HTTP error, timeout)
becomes `StoreError` naming the Qdrant URL, so callers have a single error to handle.
"""

import asyncio
import logging
from collections.abc import Awaitable, Sequence
from typing import cast

import httpx
from qdrant_client import AsyncQdrantClient
from qdrant_client import models as qm
from qdrant_client.http.exceptions import (
    ApiException,
    ResponseHandlingException,
    UnexpectedResponse,
)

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
# A collection that another process is still creating already exists, but reading it answers
# HTTP 500 ("0 of 0 read operations failed") until its shards are ready: wait this long for it,
# reads and pauses included.
_READY_S = 10.0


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


def _check_datatype(
    vector: str, datatype: qm.Datatype | None, problems: list[str], notes: list[str]
) -> None:
    """float32 (the default) is TS§8.1; float16 only loses precision; anything else (uint8,
    the turbo formats) stores the normalized vectors and the BM25 weights wrongly."""
    if datatype in (None, qm.Datatype.FLOAT32):
        return
    if datatype == qm.Datatype.FLOAT16:
        notes.append(f"{vector} stored as float16")
    else:
        problems.append(f"{vector} stored as {datatype.value}, expected float32")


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
        """An existing collection must store and score vectors the way TS§8.1 does.

        Errors (results would be wrong): no named `dense` vector, another size or distance than
        Cosine, a multivector, values stored as anything but floats; no `bm25` sparse vector,
        no IDF, or its weights stored as anything but floats. Warnings (precision, speed or
        memory only): float16 storage, other HNSW settings, other quantization than int8 in RAM.
        """
        info = await _call(self._config.url, f"read {name}", self._read_collection(name))
        config = info.config
        params = config.params
        dense = params.vectors.get(DENSE) if isinstance(params.vectors, dict) else None
        bm25 = (params.sparse_vectors or {}).get(SPARSE)
        problems: list[str] = []
        notes: list[str] = []
        if dense is None:
            problems.append(f"no named vector {DENSE!r}")
        else:
            if dense.size != self._dim:
                problems.append(f"{DENSE} size {dense.size}, expected {self._dim}")
            if dense.distance != qm.Distance.COSINE:
                problems.append(f"{DENSE} distance {dense.distance.value}, expected Cosine")
            if dense.multivector_config is not None:
                problems.append(f"{DENSE} is a multivector")
            _check_datatype(DENSE, dense.datatype, problems, notes)
        if bm25 is None:
            problems.append(f"no sparse vector {SPARSE!r}")
        else:
            if bm25.modifier != qm.Modifier.IDF:
                modifier = bm25.modifier.value if bm25.modifier else "none"
                problems.append(f"{SPARSE} modifier {modifier}, expected idf")
            _check_datatype(SPARSE, bm25.index.datatype if bm25.index else None, problems, notes)
        if problems:
            raise StoreError(
                f"Qdrant at {self._config.url}: collection {name} does not match TS§8.1: "
                f"{'; '.join(problems)}. Rebuild into a new version (`rag ingest --rebuild`)"
            )
        assert dense is not None  # no problems: the dense vector is there
        own = dense.hnsw_config or qm.HnswConfigDiff()
        m = own.m if own.m is not None else config.hnsw_config.m
        ef = own.ef_construct if own.ef_construct is not None else config.hnsw_config.ef_construct
        if (m, ef) != (self._config.hnsw.m, self._config.hnsw.ef_construct):
            notes.append(
                f"hnsw m={m} ef_construct={ef}, expected m={self._config.hnsw.m} "
                f"ef_construct={self._config.hnsw.ef_construct}"
            )
        quantization = dense.quantization_config or config.quantization_config
        scalar = quantization.scalar if isinstance(quantization, qm.ScalarQuantization) else None
        if scalar is None or scalar.type != qm.ScalarType.INT8 or scalar.always_ram is not True:
            notes.append(f"quantization {quantization}, expected scalar int8 with always_ram")
        if notes:
            log.warning(
                "collection %s differs from TS§8.1 in speed, memory or precision only: %s",
                name, "; ".join(notes),
            )  # fmt: skip

    async def _read_collection(self, name: str) -> qm.CollectionInfo:
        """The collection's info, waiting while Qdrant answers 5xx for it, `_READY_S` in all.

        Only called for a collection that exists, so a 5xx is taken as "still being created"
        (seen with concurrent `ensure_collection`). The limit covers the reads and the pauses
        between them: when it is reached, a read still running is cancelled and the last 5xx
        is raised. A 4xx or any other error is raised at once.
        """
        last: UnexpectedResponse | None = None
        delay = 0.02
        limit = asyncio.timeout(_READY_S)
        try:
            async with limit:
                while True:
                    try:
                        return await self.client.get_collection(name)
                    except UnexpectedResponse as exc:
                        if exc.status_code is None or exc.status_code < 500:
                            raise
                        last = exc
                    await asyncio.sleep(delay)
                    delay = min(delay * 2, 0.5)
        except TimeoutError:
            if last is not None and limit.expired():
                raise last from None
            raise  # no 5xx yet: the read itself took `_READY_S`; `_call` names it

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
