"""The three cache levels over any `Cache` (TS§10, ADR-007): keys, values and their wrappers.

L1 holds query vectors, L2 whole search responses, L3 rerank scores. A key is made of everything
its value depends on, so nothing is ever invalidated: a new index version, model, setting or
passage makes a new key, and Redis evicts the old ones (`allkeys-lru`).

A stored value that cannot be decoded (damaged, or left by another version) is a miss, never an
error; the fresh value then overwrites it.
"""

import hashlib
from collections.abc import Sequence

import numpy as np
import orjson
from pydantic import ValidationError

from rag.core.api import SearchRequest, SearchResponse
from rag.core.config import ModelsConfig, Settings
from rag.core.ids import canonical_json, sha256_hex
from rag.core.protocols import Cache, DenseEmbedder, Reranker

# Raise on every change of the search logic: it is in every L2 key (2: ADR-009, 3: ADR-011).
PIPELINE_VERSION = 3


def pipeline_version(settings: Settings) -> str:
    """`{PIPELINE_VERSION}:{sha1[:8]}` of every setting a search result depends on (ADR-007).

    That is the whole `retrieval` section plus the models, the query instruction and `search_ef`,
    so changing any of them in rag.yaml stops old L2 entries from being read.
    """
    used = {
        "retrieval": settings.retrieval.model_dump(mode="json"),
        "embed_model": settings.models.embed_model,
        "query_instruction": settings.models.query_instruction,
        "rerank_model": settings.models.rerank_model,
        "search_ef": settings.qdrant.search_ef,
    }
    return f"{PIPELINE_VERSION}:{hashlib.sha1(canonical_json(used)).hexdigest()[:8]}"


def query_text(instruction: str, query: str) -> str:
    """What is embedded for a query: the Qwen3 instruction, then the query (TS§7.2)."""
    return f"Instruct: {instruction}\nQuery:{query}"


def embed_key(model: str, text: str) -> str:
    """L1 key: `emb:{embed_model}:{sha256(text with the instruction)}`."""
    return f"emb:{model}:{sha256_hex(text)}"


def result_key(index_version: int, query: str, request: SearchRequest, pipeline_ver: str) -> str:
    """L2 key: `res:{index_version}:{sha256(canonical_json(q, filters, mode, …))}`.

    `query` is the normalized query (TS§9.1); `request.query` is not used. A filter list is a set
    of allowed values, so its order and repeats do not change the key.
    """
    filters = request.filters.model_dump(mode="json")
    for name, value in filters.items():
        if isinstance(value, list):
            filters[name] = sorted(set(value))
    fields = {
        "q": query,
        "filters": filters,
        "mode": request.mode,
        "top_k": request.top_k,
        "rerank": request.rerank,
        "max_chars": request.max_chars,
        "pipeline_ver": pipeline_ver,
    }
    return f"res:{index_version}:{sha256_hex(canonical_json(fields))}"


def rerank_key(model: str, query: str, passage: str) -> str:
    """L3 key: `rr:{rerank_model}:{sha256(q)}:{sha256(passage)}`, the text that was scored."""
    return f"rr:{model}:{sha256_hex(query)}:{sha256_hex(passage)}"


def encode_vector(vector: Sequence[float]) -> bytes:
    """L1 value: float32 little-endian."""
    return np.asarray(vector, "<f4").tobytes()


def decode_vector(raw: bytes, dim: int) -> list[float] | None:
    """The vector, or None unless `raw` is exactly `dim` finite float32 numbers."""
    if len(raw) != 4 * dim:
        return None
    vector = np.frombuffer(raw, "<f4")
    return vector.astype(float).tolist() if bool(np.isfinite(vector).all()) else None


def encode_score(score: float) -> bytes:
    """L3 value: the score as an ASCII string that reads back to the same float."""
    return repr(float(score)).encode("ascii")


def decode_score(raw: bytes) -> float | None:
    """The score, or None unless `raw` is a number in [0, 1]."""
    try:
        score = float(raw.decode("ascii"))
    except ValueError:  # UnicodeDecodeError is a ValueError
        return None
    return score if 0 <= score <= 1 else None  # NaN fails both comparisons


def encode_response(response: SearchResponse) -> bytes:
    """L2 value: orjson of the response without `cache_hit` and `took_ms`."""
    return orjson.dumps(response.model_dump(mode="json", exclude={"cache_hit", "took_ms"}))


def decode_response(raw: bytes) -> SearchResponse | None:
    """The response, or None unless `raw` is a valid one."""
    try:
        return SearchResponse.model_validate_json(raw)
    except ValidationError:
        return None


class CachedEmbedder:
    """`DenseEmbedder` with L1 for queries; document vectors are not cached (A§4.6).

    A query vector is returned as float32 values whether it came from the cache or from the
    model, so a cache hit never changes a search result.
    """

    def __init__(
        self, embedder: DenseEmbedder, cache: Cache, models: ModelsConfig, *, ttl_s: int
    ) -> None:
        self._embedder = embedder
        self._cache = cache
        self._model = models.embed_model
        self._instruction = models.query_instruction
        self._dim = models.embed_dim
        self._ttl = ttl_s

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Straight to the embedder: unchanged chunks are already skipped by the manifest."""
        return await self._embedder.embed_documents(texts)

    async def embed_query(self, text: str) -> list[float]:
        """The cached vector of the query, or the embedder's one, which is then cached."""
        key = embed_key(self._model, query_text(self._instruction, text))
        raw = await self._cache.get(key)
        if raw is not None and (vector := decode_vector(raw, self._dim)) is not None:
            return vector
        fresh = await self._embedder.embed_query(text)
        raw = encode_vector(fresh)
        if (vector := decode_vector(raw, self._dim)) is None:
            return fresh  # not `embed_dim` finite numbers: it could never be read back
        await self._cache.set(key, raw, self._ttl)
        return vector


class CachedReranker:
    """`Reranker` with L3: one `MGET`, then only the passages without a score go to the model."""

    def __init__(self, reranker: Reranker, cache: Cache, model: str, *, ttl_s: int) -> None:
        self._reranker = reranker
        self._cache = cache
        self._model = model
        self._ttl = ttl_s

    async def rerank(self, query: str, passages: Sequence[str]) -> list[float]:
        """Scores in the order of `passages`; a passage repeated in the input is scored once.

        `ProviderUnavailable` of the reranker passes through and nothing new is cached.
        """
        if not passages:
            return []
        keys = [rerank_key(self._model, query, p) for p in passages]
        scores: dict[str, float] = {}
        for key, raw in zip(keys, await self._cache.get_many(keys), strict=True):
            if raw is not None and (score := decode_score(raw)) is not None:
                scores[key] = score
        missing: dict[str, str] = {}
        for key, passage in zip(keys, passages, strict=True):
            if key not in scores:
                missing.setdefault(key, passage)
        if missing:
            fresh = await self._reranker.rerank(query, list(missing.values()))
            new = dict(zip(missing, fresh, strict=True))
            await self._cache.set_many([(k, encode_score(s)) for k, s in new.items()], self._ttl)
            scores |= new
        return [scores[key] for key in keys]


class ResultCache:
    """L2: whole search responses by index version, normalized query, request and pipeline."""

    def __init__(self, cache: Cache, *, pipeline_ver: str, ttl_s: int) -> None:
        self._cache = cache
        self._pipeline_ver = pipeline_ver
        self._ttl = ttl_s

    async def get(
        self, index_version: int, query: str, request: SearchRequest
    ) -> SearchResponse | None:
        """The cached response marked `cache_hit`, or None."""
        raw = await self._cache.get(result_key(index_version, query, request, self._pipeline_ver))
        response = None if raw is None else decode_response(raw)
        return None if response is None else response.model_copy(update={"cache_hit": True})

    async def set(
        self, index_version: int, query: str, request: SearchRequest, response: SearchResponse
    ) -> None:
        """Cache `response`, unless it is degraded: those are never cached (TS§9.1)."""
        if response.degraded:
            return
        key = result_key(index_version, query, request, self._pipeline_ver)
        await self._cache.set(key, encode_response(response), self._ttl)
