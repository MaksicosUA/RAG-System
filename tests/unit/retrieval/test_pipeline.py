"""The search pipeline (TS§9.1, TS§9.3) on fakes: modes, rerank, degradation, L1/L2/L3."""

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from rag.cache import RedisCache
from rag.core.api import SearchRequest
from rag.core.config import RedisConfig, Settings
from rag.core.errors import ProviderUnavailable, StoreError
from rag.core.fakes import DictCache, HashEmbedder, MemoryVectorStore, WhitespaceTokenCounter
from rag.core.ids import doc_id, sha256_hex
from rag.core.types import Candidate, Document, EmbeddedChunk, StoreQuery, chunk_payload
from rag.ingest.chunkers import Chunker
from rag.ingest.manifest import DocRow, DocText, Manifest
from rag.retrieval import ManifestText, ManifestVersion, Retriever, embed_text, normalize
from rag.sparse.encoder import Bm25Encoder

TOKENS = WhitespaceTokenCounter()
BM25 = Bm25Encoder(avgdl=5.0, k1=1.2, b=0.75)
FILES = {
    "src/users.py": "class UserStore:\n    def get_user_by_id(self, user_id):\n"
    "        return self.users.get(user_id)\n",
    "src/orders.py": "def total(order):\n    return sum(item.price for item in order.items)\n",
    "docs/guide.md": "# Guide\n\n## Users\n\nFind a user by id with the user store.\n",
    "docs/billing.md": "# Billing\n\nOrders are paid by card.\n",
}
TEXTS = {doc_id("s", path): text for path, text in FILES.items()}  # what `doc_text` stores


class SpyStore(MemoryVectorStore):
    """Records every search and can fail it; `plain` searches without being recorded."""

    def __init__(self, inner: MemoryVectorStore) -> None:
        super().__init__(inner.client, inner.collection)
        self.queries: list[StoreQuery] = []
        self.error: Exception | None = None
        self.tie: float | None = None  # give every candidate this score, like an RRF tie
        self.scores: dict[str, float] = {}  # path -> the store score of its chunks
        self.reverse = False  # answer in reverse order, as Qdrant may for equal scores

    async def search(self, q: StoreQuery) -> list[Candidate]:
        self.queries.append(q)
        if self.error is not None:
            raise self.error
        found = await super().search(q)
        if self.tie is not None:
            found = [Candidate(c.chunk_id, self.tie, c.payload) for c in found]
        if self.scores:
            found = [
                Candidate(c.chunk_id, self.scores[c.payload["path"]], c.payload) for c in found
            ]
        return found[::-1] if self.reverse else found

    async def plain(self, q: StoreQuery) -> list[Candidate]:
        return await super().search(q)


class Embedder(HashEmbedder):
    def __init__(self) -> None:
        super().__init__(dim=8)
        self.down = False

    async def embed_query(self, text: str) -> list[float]:
        if self.down:
            raise ProviderUnavailable("model server: connection refused")
        return await super().embed_query(text)


class Reranker:
    """Scores from a function of the passage; records every call."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []
        self.down = False
        self.score = lambda passage: 0.5

    async def rerank(self, query: str, passages: Sequence[str]) -> list[float]:
        self.calls.append(list(passages))
        if self.down:
            raise ProviderUnavailable("reranker: timed out")
        return [self.score(p) for p in passages]


class SpyCache(DictCache):
    def __init__(self) -> None:
        super().__init__()
        self.ops: list[str] = []

    async def get(self, key: str) -> bytes | None:
        self.ops.append(f"get {key.split(':')[0]}")
        return await super().get(key)

    async def set(self, key: str, value: bytes, ttl_s: int) -> None:
        self.ops.append(f"set {key.split(':')[0]}")
        await super().set(key, value, ttl_s)

    async def get_many(self, keys: Sequence[str]) -> list[bytes | None]:
        self.ops.append("get_many")
        return await super().get_many(keys)

    async def set_many(self, items: Sequence[tuple[str, bytes]], ttl_s: int) -> None:
        self.ops.append("set_many")
        await super().set_many(items, ttl_s)


class World:
    def __init__(self, store: SpyStore, settings: Settings) -> None:
        self.store = store
        self.settings = settings
        self.embedder = Embedder()
        self.reranker = Reranker()
        self.cache = SpyCache()
        self.version = 1
        self.versions_read = 0

    def index_version(self) -> int:
        self.versions_read += 1
        return self.version

    def retriever(self, **kwargs: Any) -> Retriever:
        return Retriever(
            settings=self.settings,
            store=self.store,
            embedder=self.embedder,
            reranker=self.reranker,
            bm25=BM25,
            tokens=TOKENS,
            index_version=self.index_version,
            **{"cache": self.cache, "doc_text": TEXTS.get, **kwargs},
        )

    async def search(self, use_cache: bool = True, **request: Any) -> Any:
        return await self.retriever().search(SearchRequest(**request), use_cache=use_cache)


async def make_world(chunking: dict[str, Any] | None = None, **retrieval: Any) -> World:
    settings = Settings.model_validate(
        {"retrieval": retrieval, "models": {"embed_dim": 8}, "chunking": chunking or {}}
    )
    store = await MemoryVectorStore.create(dim=8)
    chunker = Chunker(settings.chunking, TOKENS)
    points: list[EmbeddedChunk] = []
    vectors = HashEmbedder(dim=8)
    for path, text in FILES.items():
        doc_type = "code" if path.endswith(".py") else "markdown"
        doc = Document(doc_id("s", path), "s", path, doc_type, "python" if doc_type == "code"
                       else None, None, text, sha256_hex(text), 0.0, len(text))  # fmt: skip
        for c in chunker.chunk(doc):
            points.append(
                EmbeddedChunk(
                    point_id=c.chunk_id,
                    dense=vectors.vector(c.embed_text),
                    sparse=BM25.encode_documents([c.embed_text], [doc_type])[0],
                    payload=chunk_payload(doc, c, indexed_at="t", index_version=1),
                )
            )
    await store.upsert(points)
    return World(SpyStore(store), settings)


@pytest.fixture
async def world() -> World:
    return await make_world()


def test_normalize_collapses_whitespace_and_composes_but_keeps_case() -> None:
    nbsp, acute = chr(0xA0), chr(0x301)
    assert normalize(f"  Get\tUser \n ById{nbsp}now  ") == "Get User ById now"
    decomposed = "cafe" + acute
    assert normalize(decomposed) == "caf" + chr(0xE9) != decomposed
    assert normalize(" \n\t ") == ""


async def test_a_blank_query_is_refused(world: World) -> None:
    with pytest.raises(ValueError, match="the query is empty"):
        await world.search(query=" \t ")


@pytest.mark.parametrize(
    ("mode", "dense", "sparse"),
    [("hybrid", True, True), ("dense", True, False), ("bm25", False, True)],
)
async def test_each_mode_queries_its_branches(
    world: World, mode: str, dense: bool, sparse: bool
) -> None:
    response = await world.search(query="user store", mode=mode, rerank=False)
    (q,) = world.store.queries
    assert (q.dense is not None, q.sparse is not None) == (dense, sparse)
    assert (q.prefetch_limit, q.limit) == (50, 100)  # every fused point (ADR-009)
    assert world.embedder.calls == (1 if dense else 0)
    assert response.mode == mode and response.hits
    assert response.query == "user store"


async def test_filters_reach_the_store(world: World) -> None:
    response = await world.search(query="user", filters={"doc_type": ["markdown"]})
    assert world.store.queries[0].filters.doc_type == ["markdown"]
    assert response.hits and {h.doc_type for h in response.hits} == {"markdown"}


async def test_the_reranker_scores_embed_text_cut_to_the_budget() -> None:
    world = await make_world(rerank_passage_tokens=6, rerank_top_n=3)
    response = await world.search(query="user")
    (q,) = world.store.queries
    found = await world.store.plain(q)
    (passages,) = world.reranker.calls
    expected = [TOKENS.truncate(embed_text(c.payload, TOKENS, world.settings.chunking), 6)
                for c in found[:3]]  # fmt: skip
    assert passages == expected
    assert all(len(p.split()) <= 6 for p in passages)
    assert response.reranked and len(response.hits) <= 3  # only the reranked ones go on


@pytest.mark.parametrize("merge", [True, False])
async def test_with_weight_1_rerank_scores_decide_the_order(merge: bool) -> None:
    world = await make_world(merge_adjacent=merge, rerank_weight=1.0)
    order = ["docs/billing.md", "src/orders.py", "docs/guide.md", "src/users.py"]
    world.reranker.score = lambda passage: next(
        1 - i / 10 for i, path in enumerate(order) if f"File: {path}" in passage
    )
    response = await world.search(query="user")
    assert [h.path for h in response.hits] == order
    assert [h.score for h in response.hits] == [1.0, 0.9, 0.8, 0.7]
    assert response.reranked and response.degraded == []


EVERY_FILE = "user store orders total guide billing"  # bm25 terms in every file


def _ranked(found: Sequence[Candidate]) -> list[str]:
    """Chunk ids by store score, equal scores by chunk id (ADR-009)."""
    return [c.chunk_id for c in sorted(found, key=lambda c: (-c.score, c.chunk_id))]


# Store order: billing, orders, guide, users; the reranker thinks the opposite.
STORE = {"docs/billing.md": 1.0, "src/orders.py": 0.8, "docs/guide.md": 0.6, "src/users.py": 0.4}
RERANK = {"docs/billing.md": 0.1, "src/orders.py": 0.2, "docs/guide.md": 0.8, "src/users.py": 0.9}


async def _fused_world(**retrieval: Any) -> World:
    world = await make_world(merge_adjacent=False, **retrieval)
    world.store.scores = STORE
    world.reranker.score = lambda passage: next(
        r for path, r in RERANK.items() if f"File: {path}" in passage
    )
    return world


@pytest.mark.parametrize(
    ("weight", "expected"),
    [
        # w·rerank + (1-w)·store/1.0, by hand
        (0.5, [("docs/guide.md", 0.70), ("src/users.py", 0.65), ("docs/billing.md", 0.55),
               ("src/orders.py", 0.50)]),
        (0.8, [("src/users.py", 0.80), ("docs/guide.md", 0.76), ("src/orders.py", 0.32),
               ("docs/billing.md", 0.28)]),
        (1.0, [("src/users.py", 0.9), ("docs/guide.md", 0.8), ("src/orders.py", 0.2),
               ("docs/billing.md", 0.1)]),
        (0.0, [("docs/billing.md", 1.0), ("src/orders.py", 0.8), ("docs/guide.md", 0.6),
               ("src/users.py", 0.4)]),
    ],
)  # fmt: skip
async def test_the_rerank_score_is_fused_with_the_store_score(
    weight: float, expected: list[tuple[str, float]]
) -> None:
    world = await _fused_world(rerank_weight=weight)
    response = await world.search(query=EVERY_FILE)
    assert response.reranked
    assert [(h.path, round(h.score, 6)) for h in response.hits] == expected


async def test_the_store_score_is_scaled_by_its_best_reranked_candidate() -> None:
    world = await _fused_world(rerank_weight=0.5)
    world.store.scores = {path: score / 4 for path, score in STORE.items()}  # same order, max .25
    response = await world.search(query=EVERY_FILE)
    assert [round(h.score, 6) for h in response.hits] == [0.70, 0.65, 0.55, 0.50]


async def test_the_threshold_is_on_the_rerank_score_not_the_fused_one() -> None:
    world = await _fused_world(rerank_weight=0.5, min_rerank_score=0.5)
    response = await world.search(query=EVERY_FILE)
    # billing has the fused 0.55 but the reranker gave it 0.1
    assert [h.path for h in response.hits] == ["docs/guide.md", "src/users.py"]


async def test_without_rerank_the_store_scores_decide_the_order(world: World) -> None:
    response = await world.search(query="user", rerank=False)
    found = await world.store.plain(world.store.queries[0])
    assert world.reranker.calls == []
    assert not response.reranked
    assert [h.chunk_ids[0] for h in response.hits] == _ranked(found)[: len(response.hits)]
    assert response.hits[0].score == max(c.score for c in found)


async def test_rerank_switched_off_skips_the_reranker_without_degrading() -> None:
    """ADR-018: `rerank_enabled: false` wins over `rerank: true` and is not a failure."""
    world = await make_world(rerank_enabled=False)
    response = await world.search(query="user", rerank=True)
    found = await world.store.plain(world.store.queries[0])
    assert world.reranker.calls == []
    assert (response.reranked, response.degraded) == (False, [])
    assert [h.chunk_ids[0] for h in response.hits] == _ranked(found)[: len(response.hits)]
    again = await world.search(query="user", rerank=True)  # not degraded, so L2 keeps it
    assert again.cache_hit and len(world.store.queries) == 1


@pytest.mark.parametrize("mode", ["hybrid", "dense", "bm25"])
async def test_equal_scores_go_by_chunk_id_whatever_order_the_store_answers_in(
    mode: str,
) -> None:
    orders = []
    for reverse in (False, True):
        world = await make_world(merge_adjacent=False, max_chunks_per_doc=50)
        world.store.tie, world.store.reverse = 0.5, reverse
        response = await world.search(query=EVERY_FILE, mode=mode, rerank=False, top_k=50)
        orders.append([h.chunk_ids[0] for h in response.hits])
    assert orders[0] == orders[1] == sorted(orders[0])
    assert len(orders[0]) > 2


async def test_the_cut_to_prefetch_limit_comes_after_the_order() -> None:
    """A group of equal scores across the limit: the same members whatever the store order."""
    kept = []
    for reverse in (False, True):
        world = await make_world(merge_adjacent=False, prefetch_limit=2)
        world.store.tie, world.store.reverse = 0.5, reverse
        response = await world.search(query=EVERY_FILE, mode="dense", rerank=False)
        found = await world.store.plain(world.store.queries[0])
        assert len(found) == 4  # twice the limit
        kept.append([h.chunk_ids[0] for h in response.hits])
    assert kept[0] == kept[1] == sorted(c.chunk_id for c in found)[:2]


async def test_the_reranker_sees_the_candidates_in_that_order() -> None:
    passages = []
    for reverse in (False, True):
        world = await make_world(rerank_top_n=3)
        world.store.tie, world.store.reverse = 0.5, reverse
        await world.search(query=EVERY_FILE)
        passages.append(world.reranker.calls[0])
    assert passages[0] == passages[1]


async def test_a_reranker_failure_keeps_the_store_order_and_is_not_cached(world: World) -> None:
    world.reranker.down = True
    response = await world.search(query="user")
    found = await world.store.plain(world.store.queries[0])
    assert (response.reranked, response.degraded) == (False, ["reranker_unavailable"])
    assert [h.chunk_ids[0] for h in response.hits] == _ranked(found)[: len(response.hits)]
    again = await world.search(query="user")
    assert not again.cache_hit and len(world.store.queries) == 2


async def test_an_embedder_failure_in_hybrid_falls_back_to_bm25(world: World) -> None:
    world.embedder.down = True
    response = await world.search(query="user store", rerank=False)
    (q,) = world.store.queries
    assert (q.dense, q.sparse is not None) == (None, True)
    assert response.degraded == ["embedder_unavailable"] and response.hits
    assert all(op != "set res" for op in world.cache.ops)


async def test_an_embedder_failure_in_dense_mode_is_an_error(world: World) -> None:
    world.embedder.down = True
    with pytest.raises(ProviderUnavailable):
        await world.search(query="user", mode="dense")
    assert world.store.queries == []


async def test_a_store_failure_is_an_error(world: World) -> None:
    world.store.error = StoreError("Qdrant at http://127.0.0.1:6333: connection refused")
    with pytest.raises(StoreError):
        await world.search(query="user")


class _DeadRedis:
    async def get(self, key: str) -> bytes | None:
        raise ConnectionError("redis is down")

    async def aclose(self) -> None:
        pass


async def test_a_cache_failure_degrades_but_still_answers(world: World) -> None:
    plain = await world.search(query="user", use_cache=False)
    redis = RedisCache(RedisConfig(), client=_DeadRedis())  # type: ignore[arg-type]
    retriever = world.retriever(cache=redis, cache_available=lambda: redis.available)
    response = await retriever.search(SearchRequest(query="user"))
    assert response.degraded == ["cache_unavailable"]
    assert [h.chunk_ids for h in response.hits] == [h.chunk_ids for h in plain.hits]
    response = await retriever.search(SearchRequest(query="user"))  # the breaker is open
    assert response.degraded == ["cache_unavailable"]


class _BrokenRedis:
    """GET works (a miss), SET fails: the first write opens the breaker."""

    def __init__(self) -> None:
        self.gets = 0

    async def get(self, key: str) -> bytes | None:
        self.gets += 1
        return None

    async def set(self, key: str, value: bytes, ex: int) -> None:
        raise ConnectionError("redis went away")

    async def aclose(self) -> None:
        pass


async def test_a_failed_l2_write_is_reported_as_cache_unavailable(world: World) -> None:
    redis = RedisCache(RedisConfig(), client=_BrokenRedis())  # type: ignore[arg-type]
    retriever = world.retriever(cache=redis)  # no callback: the cache's own `available`
    response = await retriever.search(SearchRequest(query="user", mode="bm25", rerank=False))
    assert response.hits and response.degraded == ["cache_unavailable"]
    assert not redis.available


async def test_a_redis_cache_reports_a_failed_read_without_a_callback(world: World) -> None:
    redis = RedisCache(RedisConfig(), client=_DeadRedis())  # type: ignore[arg-type]
    response = await world.retriever(cache=redis).search(SearchRequest(query="user"))
    assert response.degraded == ["cache_unavailable"] and response.hits


async def test_merged_neighbours_show_the_stored_rows() -> None:
    small = {"prose_max_tokens": 8, "prose_target_tokens": 8, "code_max_tokens": 8,
             "code_target_tokens": 8}  # fmt: skip
    world = await make_world(chunking=small, max_chunks_per_doc=50)
    texts = {**TEXTS, doc_id("s", "docs/guide.md"): None}
    request = SearchRequest(query="user", top_k=50, rerank=False)
    with_text = await world.retriever(cache=None).search(request)
    without = await world.retriever(cache=None, doc_text=texts.get).search(request)
    merged = [h for h in with_text.hits if len(h.chunk_ids) > 1]
    assert any(h.path == "docs/guide.md" for h in merged)  # the test is not vacuous
    for hit in merged:
        rows = FILES[hit.path].split("\n")[hit.start_line - 1 : hit.end_line]
        assert hit.text == "\n".join(rows)
    guide = [h for h in without.hits if h.path == "docs/guide.md"]
    assert guide and all(len(h.chunk_ids) == 1 for h in guide)


async def test_a_repeated_request_is_answered_from_l2(world: World) -> None:
    first = await world.search(query="user  store", filters={"doc_type": ["code", "markdown"]})
    second = await world.search(query=" user store ", filters={"doc_type": ["markdown", "code"]})
    assert len(world.store.queries) == 1
    assert (first.cache_hit, second.cache_hit) == (False, True)
    assert second.hits == first.hits and second.took_ms >= 0
    assert second.model_dump(exclude={"cache_hit", "took_ms"}) == first.model_dump(
        exclude={"cache_hit", "took_ms"}
    )


async def test_l1_and_l3_serve_a_request_that_misses_l2(world: World) -> None:
    await world.search(query="user", top_k=5)
    await world.search(query="user", top_k=4)  # another L2 key, same query vector and passages
    assert len(world.store.queries) == 2
    assert world.embedder.calls == 1
    assert len(world.reranker.calls) == 1


async def test_use_cache_false_touches_no_cache_level(world: World) -> None:
    for _ in range(2):
        response = await world.search(query="user", use_cache=False)
        assert not response.cache_hit
    assert world.cache.ops == []
    assert (world.embedder.calls, len(world.reranker.calls)) == (2, 2)


async def test_the_index_version_is_read_on_every_request(world: World) -> None:
    first = await world.search(query="user")
    assert (first.index_version, world.versions_read) == (1, 1)
    assert (await world.search(query="user")).cache_hit
    world.version = 2  # an ingest finished
    third = await world.search(query="user")
    assert (third.cache_hit, third.index_version, world.versions_read) == (False, 2, 3)
    assert len(world.store.queries) == 2


async def test_a_query_without_bm25_terms_in_bm25_mode_finds_nothing(world: World) -> None:
    response = await world.search(query="???", mode="bm25")
    assert (world.store.queries, response.hits, response.degraded) == ([], [], [])


async def test_the_query_text_is_logged_only_at_debug(
    world: World, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.DEBUG, logger="rag.retrieval.pipeline"):
        await world.search(query="secret words")
    info = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
    debug = [r.getMessage() for r in caplog.records if r.levelno == logging.DEBUG]
    assert len(info) == 1 and "secret" not in info[0]
    assert info[0].startswith("search: ") and "mode=hybrid" in info[0]
    assert any("secret words" in m for m in debug)


def test_manifest_text_reads_the_stored_document_text(tmp_path: Path) -> None:
    db = tmp_path / "state.db"
    text = ManifestText(db)
    assert text("d1") is None
    assert not db.exists()
    row = DocRow("d1", "s", "a.md", "markdown", "h", 0.0, 1, 1, 1, "t", "ok", None)
    with Manifest.open(db) as manifest:
        manifest.save(row, DocText("line one\nline two"))
    assert text("d1") == "line one\nline two"
    assert text("missing") is None


def test_manifest_version_reads_state_db_on_every_call(tmp_path: Path) -> None:
    db = tmp_path / "state.db"
    version = ManifestVersion(db)
    assert version() == 0
    assert not db.exists()  # reading never creates it
    with Manifest.open(db) as manifest:
        manifest.finish(index_version=3)
        assert version() == 3
        manifest.finish(index_version=4)
        assert version() == 4
