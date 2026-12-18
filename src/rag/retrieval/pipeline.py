"""The search pipeline (TS§9.1, A§4.5): `SearchRequest` → `SearchResponse`.

Normalize, L2, embed (L1) and BM25, one store query (RRF for hybrid), rerank (L3), then
post-processing. A failing reranker, embedder (in hybrid) or cache degrades the response
instead of failing it (TS§9.3); degraded responses are never cached.
"""

import logging
import time
import unicodedata
from collections.abc import Callable, Sequence
from pathlib import Path

from rag.cache.levels import CachedEmbedder, CachedReranker, ResultCache, pipeline_version
from rag.core.api import SearchRequest, SearchResponse
from rag.core.config import Settings
from rag.core.errors import ProviderUnavailable
from rag.core.protocols import (
    Cache,
    DenseEmbedder,
    Reranker,
    SparseEncoder,
    TokenCounter,
    VectorStore,
)
from rag.core.types import Degraded, StoreQuery
from rag.ingest.manifest import Manifest
from rag.retrieval.passages import rerank_passage
from rag.retrieval.postprocess import DocText, Scored, postprocess

log = logging.getLogger(__name__)


def normalize(query: str) -> str:
    """NFC, whitespace runs collapsed to one space, stripped; the case is kept (TS§9.1)."""
    return " ".join(unicodedata.normalize("NFC", query).split())


class ManifestVersion:
    """`index_version` of `state.db`, read anew on every call (TS§9.1): a fresh read-only
    connection each time, so an ingest that just finished is seen at once."""

    def __init__(self, path: Path) -> None:
        self._path = path

    def __call__(self) -> int:
        with Manifest.read_only(self._path) as manifest:
            return manifest.index_version()


class ManifestText:
    """The stored text of a document (`doc_text`), read through a fresh read-only connection;
    merged neighbours show their rows from it (TS§17 п. 2)."""

    def __init__(self, path: Path) -> None:
        self._path = path

    def __call__(self, doc_id: str) -> str | None:
        with Manifest.read_only(self._path) as manifest:
            text = manifest.text(doc_id)
        return None if text is None else text.text


def _fused(top: Sequence[Scored], scores: Sequence[float], weight: float) -> list[Scored]:
    """`weight · rerank + (1 - weight) · store / max(store)` over the reranked candidates
    (ADR-011): the reranker alone pushed tests above the code they test."""
    best = max(c.score for c in top)
    return [
        Scored(c.payload, weight * s + (1 - weight) * (c.score / best if best > 0 else 0.0), s)
        for c, s in zip(top, scores, strict=True)
    ]


class Retriever:
    """Runs searches. Takes the raw providers; with a `Cache` it adds L1, L2 and L3 itself, so
    `use_cache=False` can bypass all three.

    `doc_text` gives the stored text of a document for merging neighbours; without it nothing
    is merged. `cache_available` defaults to the cache's own `available` (`RedisCache`).
    """

    def __init__(
        self,
        *,
        settings: Settings,
        store: VectorStore,
        embedder: DenseEmbedder,
        reranker: Reranker,
        bm25: SparseEncoder,
        tokens: TokenCounter,
        index_version: Callable[[], int],
        doc_text: DocText = lambda doc_id: None,
        cache: Cache | None = None,
        cache_available: Callable[[], bool] | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._config = settings.retrieval
        self._chunking = settings.chunking
        self._store = store
        self._embedder = embedder
        self._reranker = reranker
        self._bm25 = bm25
        self._tokens = tokens
        self._index_version = index_version
        self._doc_text = doc_text
        self._cache_available = cache_available or (lambda: bool(getattr(cache, "available", True)))
        self._clock = clock
        self._results: ResultCache | None = None
        self._cached_embedder: DenseEmbedder = embedder
        self._cached_reranker: Reranker = reranker
        if cache is not None:
            ttl = settings.redis.ttl_s
            self._results = ResultCache(
                cache, pipeline_ver=pipeline_version(settings), ttl_s=ttl.results
            )
            self._cached_embedder = CachedEmbedder(
                embedder, cache, settings.models, ttl_s=ttl.embed
            )
            self._cached_reranker = CachedReranker(
                reranker, cache, settings.models.rerank_model, ttl_s=ttl.rerank
            )

    async def search(self, request: SearchRequest, *, use_cache: bool = True) -> SearchResponse:
        """Search (TS§9.1). Raises `ProviderUnavailable` if the embedder fails in `dense` mode,
        `StoreError` if Qdrant fails and `ValueError` for a query that is only whitespace."""
        started = self._clock()
        query = normalize(request.query)
        if not query:
            raise ValueError("the query is empty")
        version = self._index_version()
        results = self._results if use_cache else None
        cache_off = results is not None and not self._cache_available()
        if results is not None:
            hit = await results.get(version, query, request)
            if hit is not None:
                return self._done(hit.model_copy(update={"took_ms": self._ms(started)}), query)
        embedder = self._cached_embedder if results is not None else self._embedder
        reranker = self._cached_reranker if results is not None else self._reranker

        degraded: list[Degraded] = []
        dense = sparse = None
        if request.mode in ("hybrid", "dense"):
            try:
                dense = await embedder.embed_query(query)
            except ProviderUnavailable:
                if request.mode == "dense":
                    raise
                degraded.append("embedder_unavailable")
        if request.mode in ("hybrid", "bm25"):
            encoded = self._bm25.encode_query(query)
            sparse = encoded if encoded.indices else None  # only stop words: nothing to match

        candidates: list[Scored] = []
        if dense is not None or sparse is not None:
            limit = self._config.prefetch_limit
            # Every fused point (RRF of two lists of `limit` has at most twice `limit`), so
            # Qdrant cuts no group of equal scores; equal scores go by chunk id (ADR-009).
            found = await self._store.search(
                StoreQuery(dense, sparse, request.filters, prefetch_limit=limit, limit=2 * limit)
            )
            ranked = sorted(found, key=lambda c: (-c.score, c.chunk_id))[:limit]
            candidates = [Scored(c.payload, c.score) for c in ranked]

        reranked = False
        # Switched off in the config (ADR-018): a setting, not a failure, so nothing is degraded.
        if request.rerank and candidates and self._config.rerank_enabled:
            top = candidates[: self._config.rerank_top_n]
            passages = [
                rerank_passage(
                    c.payload, self._tokens, self._chunking, self._config.rerank_passage_tokens
                )
                for c in top
            ]
            try:
                scores = await reranker.rerank(query, passages)
            except ProviderUnavailable:
                degraded.append("reranker_unavailable")  # the store's order stays
            else:
                candidates = sorted(  # stable: ties keep the order of the store
                    _fused(top, scores, self._config.rerank_weight), key=lambda c: -c.score
                )
                reranked = True

        hits, truncated = postprocess(candidates, request, reranked, self._config, self._doc_text)
        response = SearchResponse(
            query=query,
            mode=request.mode,
            reranked=reranked,
            degraded=degraded,
            index_version=version,
            hits=hits,
            truncated=truncated,
        )
        if results is not None:
            await results.set(version, query, request, response)  # skips degraded ones
            # After the last cache operation: a failed L2 write counts as well.
            if cache_off or not self._cache_available():
                response = response.model_copy(
                    update={"degraded": [*degraded, "cache_unavailable"]}
                )
        return self._done(response.model_copy(update={"took_ms": self._ms(started)}), query)

    def _ms(self, started: float) -> float:
        return round((self._clock() - started) * 1000, 1)

    def _done(self, response: SearchResponse, query: str) -> SearchResponse:
        log.debug("search query: %r", query)
        log.info(
            "search: %s ms, mode=%s, reranked=%s, degraded=%s, cache_hit=%s, hits=%d",
            response.took_ms,
            response.mode,
            response.reranked,
            ",".join(response.degraded) or "-",
            response.cache_hit,
            len(response.hits),
        )
        return response
