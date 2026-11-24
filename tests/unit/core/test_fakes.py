import itertools
import math

import pytest
from qdrant_client import models as qm

from rag.core.api import SearchFilters
from rag.core.fakes import (
    DictCache,
    HashEmbedder,
    IdentityReranker,
    MemoryIndex,
    MemoryVectorStore,
    WhitespaceTokenCounter,
)
from rag.core.ids import chunk_id, doc_id
from rag.core.protocols import (
    Cache,
    DenseEmbedder,
    IndexAdmin,
    Reranker,
    TokenCounter,
    VectorStore,
)
from rag.core.types import ChunkPayload, DocType, EmbeddedChunk, SparseVector, StoreQuery


def test_fakes_satisfy_their_protocols() -> None:
    # Checked by pyright in `make check`: an incompatible fake fails type checking here.
    embedder: DenseEmbedder = HashEmbedder(8)
    reranker: Reranker = IdentityReranker()
    counter: TokenCounter = WhitespaceTokenCounter()
    cache: Cache = DictCache()
    index: IndexAdmin = MemoryIndex(dim=8)
    store: VectorStore = index.store()
    assert all(x is not None for x in (embedder, reranker, counter, cache, index, store))


# --- HashEmbedder / IdentityReranker / WhitespaceTokenCounter ---------------------------


async def test_hash_embedder_is_deterministic_unit_length() -> None:
    e = HashEmbedder(16)
    a1, a2, b = await e.embed_documents(["alpha", "alpha", "beta"])
    assert a1 == a2 != b
    assert len(a1) == 16
    assert math.isclose(math.fsum(x * x for x in a1), 1.0)
    assert await e.embed_query("alpha") == a1
    assert e.calls == 2


async def test_identity_reranker_keeps_order() -> None:
    assert await IdentityReranker().rerank("q", ["a", "b", "c"]) == [1.0, 0.99, 0.98]
    assert await IdentityReranker().rerank("q", []) == []


@pytest.mark.parametrize("n", [1, 100, 101, 128, 1000])
async def test_identity_reranker_scores_stay_in_range(n: int) -> None:
    # TS§7.2: reranker scores are in [0, 1]; max_rerank_texts is 128.
    scores = await IdentityReranker().rerank("q", ["p"] * n)
    assert len(scores) == n
    assert all(0.0 < s <= 1.0 for s in scores)
    assert all(a > b for a, b in itertools.pairwise(scores))
    if n <= 100:
        assert scores == pytest.approx([1.0 - 0.01 * i for i in range(n)])


def test_whitespace_token_counter() -> None:
    c = WhitespaceTokenCounter()
    text = "  def  f(x):\n    return x  "
    assert c.count(text) == 4
    assert c.truncate(text, 2) == "  def  f(x):"
    assert c.truncate(text, 10) == text
    assert c.truncate(text, 0) == ""
    assert text.startswith(c.truncate(text, 3))


# --- DictCache --------------------------------------------------------------------------


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


async def test_dict_cache_expires_by_ttl() -> None:
    clock = Clock()
    cache = DictCache(clock)
    await cache.set("k", b"v", ttl_s=10)
    assert await cache.get("k") == b"v"
    clock.now += 9.9
    assert await cache.get("k") == b"v"
    clock.now += 0.1
    assert await cache.get("k") is None
    assert await cache.get("missing") is None


async def test_dict_cache_batch_operations() -> None:
    cache = DictCache(Clock())
    await cache.set_many([("a", b"1"), ("b", b"2")], ttl_s=5)
    assert await cache.get_many(["a", "x", "b"]) == [b"1", None, b"2"]


# --- MemoryVectorStore / MemoryIndex ----------------------------------------------------

E = HashEmbedder(8)


def _point(
    source: str, path: str, index: int, terms: tuple[int, ...], *,
    doc_type: DocType = "code", language: str | None = "python",
) -> EmbeddedChunk:  # fmt: skip
    did = doc_id(source, path)
    cid = chunk_id(did, index)
    prefixes = path.split("/")
    payload = ChunkPayload(
        chunk_id=cid, doc_id=did, source_id=source, doc_type=doc_type, path=path,
        path_prefixes=["/".join(prefixes[: i + 1]) for i in range(len(prefixes))],
        language=language, title=None, breadcrumbs=[], symbol=None, start_line=1, end_line=1,
        page_start=None, page_end=None, chunk_index=index, text=f"{path}#{index}",
        content_hash="h", token_count=1, indexed_at="t", index_version=1,
    )  # fmt: skip
    return EmbeddedChunk(
        point_id=cid,
        dense=E.vector(f"{path}#{index}"),
        sparse=SparseVector(terms, tuple(1.0 for _ in terms)),
        payload=payload,
    )


POINTS = [
    _point("repo", "src/rag/a.py", 0, (1, 2)),
    _point("repo", "src/rag/a.py", 1, (2,)),
    _point("repo", "src/other/b.ts", 0, (2,), language="typescript"),
    _point("docs", "manual.pdf", 0, (2, 3), doc_type="pdf", language=None),
]


@pytest.fixture
async def store() -> MemoryVectorStore:
    s = await MemoryVectorStore.create(dim=8)
    await s.upsert(POINTS)
    return s


def _query(**kw: object) -> StoreQuery:
    defaults: dict[str, object] = {
        "dense": None, "sparse": None, "filters": SearchFilters(), "prefetch_limit": 10,
        "limit": 10,
    }  # fmt: skip
    return StoreQuery(**{**defaults, **kw})  # type: ignore[arg-type]


async def test_retrieve_returns_payloads_in_requested_order(store: MemoryVectorStore) -> None:
    ids = [POINTS[2].point_id, "00000000-0000-0000-0000-000000000000", POINTS[0].point_id]
    assert [p["chunk_id"] for p in await store.retrieve(ids)] == [ids[0], ids[2]]


async def test_upsert_with_the_same_ids_overwrites(store: MemoryVectorStore) -> None:
    changed = _point("repo", "src/rag/a.py", 0, (9,))
    await store.upsert([changed])
    (payload,) = await store.retrieve([changed.point_id])
    hits = await store.search(_query(sparse=SparseVector((9,), (1.0,))))
    assert [h.chunk_id for h in hits] == [changed.point_id]
    assert payload["chunk_id"] == changed.point_id


async def test_delete_docs_and_points(store: MemoryVectorStore) -> None:
    await store.delete_points([POINTS[1].point_id])
    assert await store.retrieve([POINTS[1].point_id]) == []
    assert len(await store.retrieve([POINTS[0].point_id])) == 1
    await store.delete_docs([POINTS[0].payload["doc_id"]])
    assert await store.retrieve([POINTS[0].point_id]) == []
    assert len(await store.retrieve([p.point_id for p in POINTS])) == 2
    await store.delete_docs([])
    await store.delete_points([])


async def test_bm25_branch_uses_idf(store: MemoryVectorStore) -> None:
    # Term 1 is in one chunk, term 2 in all four: the rare term must dominate.
    hits = await store.search(_query(sparse=SparseVector((1, 2), (1.0, 1.0))))
    assert hits[0].chunk_id == POINTS[0].point_id
    assert hits[0].score > 2 * hits[1].score


async def test_dense_branch_finds_the_exact_vector(store: MemoryVectorStore) -> None:
    hits = await store.search(_query(dense=E.vector("manual.pdf#0"), limit=1))
    assert [h.chunk_id for h in hits] == [POINTS[3].point_id]
    assert math.isclose(hits[0].score, 1.0, rel_tol=1e-5)


async def test_hybrid_fuses_both_branches(store: MemoryVectorStore) -> None:
    hits = await store.search(
        _query(dense=E.vector("manual.pdf#0"), sparse=SparseVector((1,), (1.0,)))
    )
    top_two = {h.chunk_id for h in hits[:2]}
    assert top_two == {POINTS[3].point_id, POINTS[0].point_id}


@pytest.mark.parametrize(
    ("filters", "expected"),
    [
        (SearchFilters(doc_type=["pdf"]), {3}),
        (SearchFilters(source_id=["repo"]), {0, 1, 2}),
        (SearchFilters(language=["typescript"]), {2}),
        (SearchFilters(path_prefix="src/rag"), {0, 1}),
        (SearchFilters(path_prefix="src/rag/a.py"), {0, 1}),
        (SearchFilters(path_prefix="src/ra"), set[int]()),  # prefixes are whole path segments
        (SearchFilters(source_id=["repo"], language=["python"]), {0, 1}),
    ],
)
async def test_filters_apply_to_every_branch(
    store: MemoryVectorStore, filters: SearchFilters, expected: set[int]
) -> None:
    sparse = SparseVector((1, 2, 3), (1.0, 1.0, 1.0))
    for q in (
        _query(sparse=sparse, filters=filters),
        _query(dense=E.vector("x"), filters=filters),
        _query(dense=E.vector("x"), sparse=sparse, filters=filters),
    ):
        got = {h.chunk_id for h in await store.search(q)}
        assert got == {POINTS[i].point_id for i in expected}


@pytest.mark.parametrize("field", ["doc_type", "source_id", "language"])
async def test_empty_match_any_behaves_like_qdrant(store: MemoryVectorStore, field: str) -> None:
    # SearchFilters turns [] into None, but if [] ever reaches the store (model_construct, a bug
    # in a caller), the fake must do what Qdrant does: match nothing.
    filters = SearchFilters()
    setattr(filters, field, [])  # bypasses validation, which would turn [] into None
    sparse = SparseVector((1, 2, 3), (1.0, 1.0, 1.0))
    raw = await store.client.query_points(
        store.collection,
        query=qm.SparseVector(indices=[1, 2, 3], values=[1.0, 1.0, 1.0]),
        using="bm25",
        query_filter=qm.Filter(must=[qm.FieldCondition(key=field, match=qm.MatchAny(any=[]))]),
    )
    assert raw.points == []
    for q in (
        _query(sparse=sparse, filters=filters),
        _query(dense=E.vector("x"), filters=filters),
        _query(dense=E.vector("x"), sparse=sparse, filters=filters),
    ):
        assert await store.search(q) == []


async def test_search_returns_full_payloads(store: MemoryVectorStore) -> None:
    (hit,) = await store.search(_query(sparse=SparseVector((3,), (1.0,))))
    assert hit.payload == POINTS[3].payload


async def test_index_admin_blue_green() -> None:
    index = MemoryIndex(dim=8)
    assert await index.alias_target() is None
    await index.ensure_collection("kb_v1")
    await index.ensure_collection("kb_v1")  # idempotent
    await index.switch_alias("kb_v1")
    await index.store().upsert(POINTS[:1])

    await index.ensure_collection("kb_v2")
    await index.store("kb_v2").upsert(POINTS)
    assert await index.alias_target() == "kb_v1"
    assert len(await index.store().retrieve([p.point_id for p in POINTS])) == 1

    await index.switch_alias("kb_v2")
    assert await index.alias_target() == "kb_v2"
    assert len(await index.store().retrieve([p.point_id for p in POINTS])) == 4
    await index.drop_collection("kb_v1")
    assert not await index.client.collection_exists("kb_v1")
