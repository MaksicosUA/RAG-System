"""Cache levels (TS§10, ADR-007) over `DictCache` with a fake clock: no Redis needed."""

import hashlib
import json
import math
import random
import re
import struct
from collections.abc import Sequence
from typing import Any

import httpx
import numpy as np
import pytest
import respx

from rag.cache import (
    PIPELINE_VERSION,
    CachedEmbedder,
    CachedReranker,
    ResultCache,
    embed_key,
    pipeline_version,
    query_text,
    rerank_key,
    result_key,
)
from rag.cache.levels import (
    decode_response,
    decode_score,
    decode_vector,
    encode_response,
    encode_score,
    encode_vector,
)
from rag.core.api import SearchFilters, SearchHit, SearchRequest, SearchResponse
from rag.core.config import ModelsConfig, Settings, load_settings
from rag.core.errors import ProviderUnavailable
from rag.core.fakes import DictCache, HashEmbedder
from rag.core.protocols import Cache, DenseEmbedder, Reranker
from rag.providers import HttpEmbedder

QUERY = "how is rrf fused"
MODELS = ModelsConfig(embed_dim=8)
TTL = 100


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class SpyCache(DictCache):
    """DictCache that records which methods were called and with what TTL."""

    def __init__(self, clock: Clock | None = None) -> None:
        super().__init__(clock or Clock())
        self.calls: list[tuple[str, Any]] = []

    async def get(self, key: str) -> bytes | None:
        self.calls.append(("get", key))
        return await super().get(key)

    async def set(self, key: str, value: bytes, ttl_s: int) -> None:
        self.calls.append(("set", ttl_s))
        await super().set(key, value, ttl_s)

    async def get_many(self, keys: Sequence[str]) -> list[bytes | None]:
        self.calls.append(("get_many", len(keys)))
        return [await super(SpyCache, self).get(k) for k in keys]

    async def set_many(self, items: Sequence[tuple[str, bytes]], ttl_s: int) -> None:
        self.calls.append(("set_many", (len(items), ttl_s)))
        for key, value in items:
            await super().set(key, value, ttl_s)

    def keys(self) -> list[str]:
        return list(self._data)

    def raw(self, key: str) -> bytes:
        return self._data[key][0]

    def put(self, key: str, value: bytes) -> None:
        self._data[key] = (value, math.inf)


class ScoringReranker:
    """Scores from the passage alone (so a cached and a fresh score agree); records its input."""

    def __init__(self) -> None:
        self.seen: list[list[str]] = []
        self.fail = False

    @staticmethod
    def score(passage: str) -> float:
        return hashlib.sha256(passage.encode()).digest()[0] / 255

    async def rerank(self, query: str, passages: Sequence[str]) -> list[float]:
        self.seen.append(list(passages))
        if self.fail:
            raise ProviderUnavailable("reranker down")
        return [self.score(p) for p in passages]


def test_the_wrappers_are_the_protocols() -> None:
    _: DenseEmbedder = CachedEmbedder(HashEmbedder(8), DictCache(), MODELS, ttl_s=TTL)
    __: Reranker = CachedReranker(ScoringReranker(), DictCache(), "m", ttl_s=TTL)
    ___: Cache = SpyCache()


# --- keys: snapshots for fixed inputs ---------------------------------------------------


def test_embed_key_snapshot() -> None:
    text = query_text(Settings().models.query_instruction, QUERY)
    assert text == (
        "Instruct: Given a search query about a codebase or technical documentation, "
        "retrieve relevant code or text passages\nQuery:how is rrf fused"
    )
    key = embed_key("Qwen/Qwen3-Embedding-0.6B", text)
    assert key == (
        "emb:Qwen/Qwen3-Embedding-0.6B:"
        "a58a04b0a1f1617d66ab0a31e3993db27c86be7c3e017961f3ba9132c32b68dc"
    )
    assert key == f"emb:Qwen/Qwen3-Embedding-0.6B:{_sha(text)}"


def test_result_key_snapshot() -> None:
    filters = SearchFilters(doc_type=["markdown", "code"], path_prefix="src/rag")
    key = result_key(7, QUERY, SearchRequest(query=QUERY, filters=filters), "1:0123abcd")
    document = (
        '{"filters":{"doc_type":["code","markdown"],"language":null,"path_prefix":"src/rag",'
        '"source_id":null},"max_chars":12000,"mode":"hybrid","pipeline_ver":"1:0123abcd",'
        '"q":"how is rrf fused","rerank":true,"top_k":8}'
    )
    assert key == "res:7:377104f96f5139f7bde605282b15380d5d58c6c7dd30eba12f07148ae597faa0"
    assert key == f"res:7:{_sha(document)}"


def test_rerank_key_snapshot() -> None:
    key = rerank_key("BAAI/bge-reranker-v2-m3", QUERY, "def fuse(): ...")
    assert key == (
        "rr:BAAI/bge-reranker-v2-m3:"
        "d1fe00333c2a805618a48b7105fc80e28bdfa83c2a5db4b32a5e573e51357106:"
        "3ac330e164d5d261db26c01e3002885bd044fcc37d088293a969cecffad0e37b"
    )
    assert key == f"rr:BAAI/bge-reranker-v2-m3:{_sha(QUERY)}:{_sha('def fuse(): ...')}"


def test_pipeline_version_snapshot() -> None:
    document = (
        '{"embed_model":"Qwen/Qwen3-Embedding-0.6B","query_instruction":"Given a search query '
        'about a codebase or technical documentation, retrieve relevant code or text passages",'
        '"rerank_model":"BAAI/bge-reranker-v2-m3","retrieval":{"default_max_chars":12000,'
        '"default_top_k":8,"max_chunks_per_doc":3,"merge_adjacent":true,"min_rerank_score":0.0,'
        '"prefetch_limit":50,"rerank_enabled":true,"rerank_passage_tokens":256,"rerank_top_n":30,'
        '"rerank_weight":0.5},'
        '"search_ef":128}'
    )
    assert PIPELINE_VERSION == 3
    # 60ad2f63 before ADR-018 added `rerank_enabled`: old L2 entries are not read after the update.
    assert pipeline_version(Settings()) == "3:2494e667"
    assert pipeline_version(Settings()) == f"3:{hashlib.sha1(document.encode()).hexdigest()[:8]}"


@respx.mock
async def test_the_l1_text_is_what_the_embedder_sends() -> None:
    route = respx.post("http://m.test/embed").mock(
        return_value=httpx.Response(200, json=[[0.0] * 8])
    )
    models = MODELS.model_copy(update={"embed_url": "http://m.test", "query_instruction": "Find"})
    async with httpx.AsyncClient() as client:
        await HttpEmbedder(models, client=client).embed_query(QUERY)
    assert json.loads(route.calls[0].request.content)["inputs"] == [query_text("Find", QUERY)]


# --- keys: what changes them ------------------------------------------------------------


def _key(request: SearchRequest, *, version: int = 1, q: str = QUERY, pipe: str = "1:x") -> str:
    return result_key(version, q, request, pipe)


def test_result_key_ignores_order_repeats_and_empty_filter_lists() -> None:
    base = SearchRequest(query=QUERY, filters=SearchFilters(doc_type=["code", "markdown"]))
    same = SearchRequest(
        query=QUERY, filters=SearchFilters(doc_type=["markdown", "code", "code"], language=[])
    )
    assert _key(base) == _key(same)
    slash = SearchRequest(query=QUERY, filters=SearchFilters(path_prefix="/src/rag/"))
    plain = SearchRequest(query=QUERY, filters=SearchFilters(path_prefix="src/rag"))
    assert _key(slash) == _key(plain)


def test_result_key_uses_the_normalized_query_not_the_request_text() -> None:
    a = SearchRequest(query="  how is   rrf fused ")
    b = SearchRequest(query=QUERY)
    assert _key(a) == _key(b)
    assert _key(b, q="How is rrf fused") != _key(b)


@pytest.mark.parametrize(
    "change",
    [
        {"top_k": 9},
        {"mode": "bm25"},
        {"mode": "dense"},
        {"rerank": False},
        {"max_chars": 12001},
        {"filters": SearchFilters(doc_type=["code"])},
        {"filters": SearchFilters(source_id=["docs"])},
        {"filters": SearchFilters(language=["python"])},
        {"filters": SearchFilters(path_prefix="src")},
    ],
)
def test_every_request_field_changes_the_result_key(change: dict[str, Any]) -> None:
    base = SearchRequest(query=QUERY)
    assert _key(base.model_copy(update=change)) != _key(base)


def test_index_version_and_pipeline_change_the_result_key() -> None:
    base = SearchRequest(query=QUERY)
    assert _key(base, version=2) != _key(base)
    assert _key(base, version=2).startswith("res:2:")
    assert _key(base, pipe="1:y") != _key(base)


def _other(value: object) -> object:
    if isinstance(value, bool):
        return not value
    if isinstance(value, float):
        return value + 0.5
    if isinstance(value, int):
        return value + 1
    return f"{value}-other"


def test_pipeline_version_has_the_documented_form() -> None:
    assert re.fullmatch(rf"{PIPELINE_VERSION}:[0-9a-f]{{8}}", pipeline_version(Settings()))
    assert pipeline_version(Settings()) == pipeline_version(Settings())


@pytest.mark.parametrize("field", sorted(Settings().retrieval.model_dump()))
def test_every_retrieval_setting_changes_the_pipeline_version(field: str) -> None:
    settings = Settings()
    value = getattr(settings.retrieval, field)
    retrieval = settings.retrieval.model_validate(
        {**settings.retrieval.model_dump(), field: _other(value)}
    )
    changed = settings.model_copy(update={"retrieval": retrieval})
    assert pipeline_version(changed) != pipeline_version(settings)


@pytest.mark.parametrize(
    ("section", "field"),
    [
        ("models", "embed_model"),
        ("models", "rerank_model"),
        ("models", "query_instruction"),
        ("qdrant", "search_ef"),
    ],
)
def test_query_time_settings_change_the_pipeline_version(section: str, field: str) -> None:
    settings = Settings()
    part = getattr(settings, section)
    part = part.model_copy(update={field: _other(getattr(part, field))})
    assert pipeline_version(settings.model_copy(update={section: part})) != pipeline_version(
        settings
    )


@pytest.mark.parametrize(
    ("section", "field"),
    [
        ("models", "embed_url"),
        ("models", "embed_batch_size"),
        ("qdrant", "upsert_batch"),
        ("redis", "retry_after_s"),
        ("chunking", "code_window_lines"),
        ("mcp", "port"),
        ("bm25", "k1"),
    ],
)
def test_other_settings_keep_the_pipeline_version(section: str, field: str) -> None:
    settings = Settings()
    part = getattr(settings, section)
    part = part.model_copy(update={field: _other(getattr(part, field))})
    assert pipeline_version(settings.model_copy(update={section: part})) == pipeline_version(
        settings
    )


def test_a_retrieval_override_from_the_environment_changes_the_pipeline_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    before = pipeline_version(load_settings())
    monkeypatch.setenv("RAG__RETRIEVAL__RERANK_TOP_N", "20")
    assert pipeline_version(load_settings()) != before


# --- values -----------------------------------------------------------------------------


def test_a_vector_is_float32_little_endian_and_reads_back() -> None:
    vector = [0.1, -0.5, 1.0, 3.4e-38]
    raw = encode_vector(vector)
    assert raw == np.asarray(vector, "<f4").tobytes()
    assert raw[:4] == struct.pack("<f", 0.1)
    assert decode_vector(raw, 4) == [float(np.float32(x)) for x in vector]


@pytest.mark.parametrize(
    "raw",
    [
        b"",
        b"\x00" * 15,
        b"\x00" * 17,
        np.asarray([1, 2, 3, np.nan], "<f4").tobytes(),
        np.asarray([1, 2, np.inf, 0], "<f4").tobytes(),
    ],
)
def test_a_vector_that_is_not_dim_finite_numbers_is_a_miss(raw: bytes) -> None:
    assert decode_vector(raw, 4) is None


def test_a_score_is_ascii_and_reads_back_exactly() -> None:
    rng = random.Random(3)
    for score in [0.0, 1.0, 0.5, 1e-300, *(rng.random() for _ in range(500))]:
        raw = encode_score(score)
        assert raw.decode("ascii") == repr(score)
        assert decode_score(raw) == score


@pytest.mark.parametrize(
    "raw", [b"", b"abc", b"\xff", b"nan", b"inf", b"-0.1", b"1.0000001", b"2", b"0.5x"]
)
def test_a_score_outside_0_1_or_not_a_number_is_a_miss(raw: bytes) -> None:
    assert decode_score(raw) is None


def _response(**update: Any) -> SearchResponse:
    hit = SearchHit(
        rank=1,
        chunk_ids=["c1", "c2"],
        doc_id="d",
        source_id="docs",
        path="a/b.md",
        doc_type="markdown",
        language=None,
        symbol=None,
        breadcrumbs=["A", "Б"],
        start_line=1,
        end_line=9,
        page_start=None,
        page_end=None,
        score=0.87,
        text="текст\nline",
    )
    fields: dict[str, Any] = {
        "query": QUERY,
        "mode": "hybrid",
        "reranked": True,
        "degraded": [],
        "index_version": 3,
        "hits": [hit],
        "truncated": False,
    }
    return SearchResponse(**(fields | update))


def test_a_response_is_stored_without_cache_hit_and_took_ms() -> None:
    response = _response(cache_hit=True, took_ms=12.5)
    raw = encode_response(response)
    assert set(json.loads(raw)) == {
        "query",
        "mode",
        "reranked",
        "degraded",
        "index_version",
        "hits",
        "truncated",
    }
    assert decode_response(raw) == response.model_copy(update={"cache_hit": False, "took_ms": 0.0})


@pytest.mark.parametrize("raw", [b"", b"\xff", b"[]", b'{"query": "q"}', b"{not json"])
def test_a_damaged_response_is_a_miss(raw: bytes) -> None:
    assert decode_response(raw) is None


# --- L1 ---------------------------------------------------------------------------------


async def test_l1_embeds_a_query_once_and_then_reads_it() -> None:
    embedder, cache = HashEmbedder(8), SpyCache()
    l1 = CachedEmbedder(embedder, cache, MODELS, ttl_s=TTL)
    first = await l1.embed_query(QUERY)
    second = await l1.embed_query(QUERY)
    assert embedder.calls == 1
    assert first == second == [float(np.float32(x)) for x in embedder.vector(QUERY)]
    key = embed_key(MODELS.embed_model, query_text(MODELS.query_instruction, QUERY))
    assert cache.keys() == [key]
    assert cache.raw(key) == np.asarray(embedder.vector(QUERY), "<f4").tobytes()
    assert ("set", TTL) in cache.calls


async def test_l1_expires_after_its_ttl() -> None:
    clock = Clock()
    embedder = HashEmbedder(8)
    l1 = CachedEmbedder(embedder, SpyCache(clock), MODELS, ttl_s=TTL)
    await l1.embed_query(QUERY)
    clock.now += TTL - 1
    await l1.embed_query(QUERY)
    assert embedder.calls == 1
    clock.now += 1
    await l1.embed_query(QUERY)
    assert embedder.calls == 2


async def test_l1_keys_on_the_model_and_the_instruction() -> None:
    embedder, cache = HashEmbedder(8), SpyCache()
    await CachedEmbedder(embedder, cache, MODELS, ttl_s=TTL).embed_query(QUERY)
    other_instruction = MODELS.model_copy(update={"query_instruction": "Find code"})
    await CachedEmbedder(embedder, cache, other_instruction, ttl_s=TTL).embed_query(QUERY)
    other_model = MODELS.model_copy(update={"embed_model": "other/model"})
    await CachedEmbedder(embedder, cache, other_model, ttl_s=TTL).embed_query(QUERY)
    assert embedder.calls == 3
    assert len(cache.keys()) == 3


async def test_l1_replaces_a_damaged_value() -> None:
    embedder, cache = HashEmbedder(8), SpyCache()
    key = embed_key(MODELS.embed_model, query_text(MODELS.query_instruction, QUERY))
    l1 = CachedEmbedder(embedder, cache, MODELS, ttl_s=TTL)
    for damaged in (b"\x00" * 7, np.ones(4, "<f4").tobytes()):  # not 8 float32 numbers
        cache.put(key, damaged)
        vector = await l1.embed_query(QUERY)
        assert decode_vector(cache.raw(key), 8) == vector
    assert embedder.calls == 2


async def test_l1_does_not_cache_a_vector_of_the_wrong_size() -> None:
    embedder, cache = HashEmbedder(5), SpyCache()
    vector = await CachedEmbedder(embedder, cache, MODELS, ttl_s=TTL).embed_query(QUERY)
    assert vector == embedder.vector(QUERY)
    assert cache.keys() == []


async def test_l1_does_not_cache_documents() -> None:
    embedder, cache = HashEmbedder(8), SpyCache()
    vectors = await CachedEmbedder(embedder, cache, MODELS, ttl_s=TTL).embed_documents(["a", "b"])
    assert vectors == [embedder.vector("a"), embedder.vector("b")]
    assert cache.calls == []


# --- L3 ---------------------------------------------------------------------------------


def _passages(n: int) -> list[str]:
    return [f"passage {i}" for i in range(n)]


async def test_l3_with_30_of_40_cached_the_reranker_gets_exactly_the_other_10() -> None:
    reranker, cache = ScoringReranker(), SpyCache()
    l3 = CachedReranker(reranker, cache, "rr-model", ttl_s=TTL)
    passages = _passages(40)
    cached = [p for i, p in enumerate(passages) if i % 4 != 0]  # 30, spread over the list
    await l3.rerank(QUERY, cached)
    reranker.seen.clear()
    cache.calls.clear()

    scores = await l3.rerank(QUERY, passages)

    assert reranker.seen == [[p for i, p in enumerate(passages) if i % 4 == 0]]
    assert len(reranker.seen[0]) == 10
    assert scores == [ScoringReranker.score(p) for p in passages]
    assert cache.calls == [("get_many", 40), ("set_many", (10, TTL))]


async def test_l3_all_cached_calls_no_model_and_writes_nothing() -> None:
    reranker, cache = ScoringReranker(), SpyCache()
    l3 = CachedReranker(reranker, cache, "rr-model", ttl_s=TTL)
    await l3.rerank(QUERY, _passages(5))
    cache.calls.clear()
    assert await l3.rerank(QUERY, _passages(5)[::-1]) == [
        ScoringReranker.score(p) for p in _passages(5)[::-1]
    ]
    assert len(reranker.seen) == 1
    assert cache.calls == [("get_many", 5)]


async def test_l3_stores_ascii_scores_under_the_documented_keys() -> None:
    cache = SpyCache()
    await CachedReranker(ScoringReranker(), cache, "rr-model", ttl_s=TTL).rerank(QUERY, ["p"])
    key = f"rr:rr-model:{_sha(QUERY)}:{_sha('p')}"
    assert cache.keys() == [key]
    assert cache.raw(key) == repr(ScoringReranker.score("p")).encode("ascii")


async def test_l3_scores_a_repeated_passage_once() -> None:
    reranker = ScoringReranker()
    l3 = CachedReranker(reranker, SpyCache(), "rr-model", ttl_s=TTL)
    scores = await l3.rerank(QUERY, ["a", "b", "a"])
    assert reranker.seen == [["a", "b"]]
    a, b = ScoringReranker.score("a"), ScoringReranker.score("b")
    assert scores == [a, b, a]


async def test_l3_without_passages_touches_nothing() -> None:
    reranker, cache = ScoringReranker(), SpyCache()
    assert await CachedReranker(reranker, cache, "m", ttl_s=TTL).rerank(QUERY, []) == []
    assert reranker.seen == [] and cache.calls == []


async def test_l3_passes_a_reranker_failure_through_and_caches_nothing() -> None:
    reranker, cache = ScoringReranker(), SpyCache()
    reranker.fail = True
    with pytest.raises(ProviderUnavailable):
        await CachedReranker(reranker, cache, "m", ttl_s=TTL).rerank(QUERY, ["a"])
    assert cache.keys() == []


async def test_l3_keys_on_model_query_and_passage_text() -> None:
    reranker, cache = ScoringReranker(), SpyCache()
    await CachedReranker(reranker, cache, "m", ttl_s=TTL).rerank(QUERY, ["passage"])
    await CachedReranker(reranker, cache, "m2", ttl_s=TTL).rerank(QUERY, ["passage"])
    await CachedReranker(reranker, cache, "m", ttl_s=TTL).rerank("other", ["passage"])
    # A shorter cut of the same chunk (rerank_passage_tokens changed) is another passage.
    await CachedReranker(reranker, cache, "m", ttl_s=TTL).rerank(QUERY, ["passa"])
    assert len(reranker.seen) == 4


async def test_l3_replaces_a_damaged_score_and_expires_after_its_ttl() -> None:
    clock = Clock()
    reranker, cache = ScoringReranker(), SpyCache(clock)
    l3 = CachedReranker(reranker, cache, "m", ttl_s=TTL)
    cache.put(rerank_key("m", QUERY, "a"), b"1.5")
    assert await l3.rerank(QUERY, ["a"]) == [ScoringReranker.score("a")]
    assert len(reranker.seen) == 1
    clock.now += TTL
    await l3.rerank(QUERY, ["a"])
    assert len(reranker.seen) == 2


# --- L2 ---------------------------------------------------------------------------------


async def test_l2_reads_back_a_response_marked_as_a_cache_hit() -> None:
    cache = SpyCache()
    l2 = ResultCache(cache, pipeline_ver="1:abc", ttl_s=TTL)
    request = SearchRequest(query=QUERY)
    assert await l2.get(3, QUERY, request) is None
    response = _response(took_ms=40.0)
    await l2.set(3, QUERY, request, response)
    hit = await l2.get(3, QUERY, request)
    assert hit == response.model_copy(update={"cache_hit": True, "took_ms": 0.0})
    assert cache.keys() == [result_key(3, QUERY, request, "1:abc")]
    assert ("set", TTL) in cache.calls


async def test_l2_never_stores_a_degraded_response() -> None:
    cache = SpyCache()
    l2 = ResultCache(cache, pipeline_ver="1:abc", ttl_s=TTL)
    request = SearchRequest(query=QUERY)
    await l2.set(3, QUERY, request, _response(degraded=["reranker_unavailable"], reranked=False))
    assert cache.keys() == []
    assert await l2.get(3, QUERY, request) is None


async def test_l2_misses_after_a_new_index_or_pipeline_version() -> None:
    cache = SpyCache()
    request = SearchRequest(query=QUERY)
    await ResultCache(cache, pipeline_ver="1:abc", ttl_s=TTL).set(3, QUERY, request, _response())
    assert await ResultCache(cache, pipeline_ver="1:abc", ttl_s=TTL).get(4, QUERY, request) is None
    assert await ResultCache(cache, pipeline_ver="1:def", ttl_s=TTL).get(3, QUERY, request) is None


async def test_l2_treats_a_damaged_value_as_a_miss_and_expires() -> None:
    clock = Clock()
    cache = SpyCache(clock)
    l2 = ResultCache(cache, pipeline_ver="1:abc", ttl_s=TTL)
    request = SearchRequest(query=QUERY)
    cache.put(result_key(3, QUERY, request, "1:abc"), b'{"query": 1}')
    assert await l2.get(3, QUERY, request) is None
    await l2.set(3, QUERY, request, _response())
    assert await l2.get(3, QUERY, request) is not None
    clock.now += TTL
    assert await l2.get(3, QUERY, request) is None
