"""The Qdrant store (TS§8) on an in-memory Qdrant client, plus the calls it makes."""

import asyncio
import time
import uuid
from collections.abc import AsyncIterator, Callable
from typing import Any

import httpx
import pytest
import respx
from qdrant_client import AsyncQdrantClient
from qdrant_client import models as qm
from qdrant_client.http.exceptions import UnexpectedResponse

from rag.core.api import SearchFilters
from rag.core.config import HnswConfig, QdrantConfig
from rag.core.errors import StoreError
from rag.core.protocols import IndexAdmin, VectorStore
from rag.core.types import ChunkPayload, EmbeddedChunk, SparseVector, StoreQuery
from rag.store import QdrantIndex, QdrantStore, collection_name, search_filter
from rag.store import qdrant as store_module
from rag.store.qdrant import PAYLOAD_INDEXES

DIM = 4
# The in-memory client accepts payload indexes and search params but ignores them; their effect
# is checked on the real server (tests/integration/test_store.py).
pytestmark = [
    pytest.mark.filterwarnings("ignore:Payload indexes have no effect:UserWarning"),
    pytest.mark.filterwarnings("ignore:Local mode performs exact:UserWarning"),
]


class Spy:
    """Records the calls of chosen client methods and passes them through."""

    def __init__(self, client: AsyncQdrantClient, monkeypatch: pytest.MonkeyPatch) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        for name in (
            "create_collection", "create_payload_index", "upsert", "delete", "query_points",
            "update_collection_aliases",
        ):  # fmt: skip
            monkeypatch.setattr(client, name, self._wrap(name, getattr(client, name)))

    def _wrap(self, name: str, method: Callable[..., Any]) -> Callable[..., Any]:
        async def wrapped(*args: Any, **kwargs: Any) -> Any:
            self.calls.append((name, {"args": args, **kwargs}))
            return await method(*args, **kwargs)

        return wrapped

    def of(self, name: str) -> list[dict[str, Any]]:
        return [kwargs for called, kwargs in self.calls if called == name]


@pytest.fixture
async def client() -> AsyncIterator[AsyncQdrantClient]:
    c = AsyncQdrantClient(location=":memory:")
    yield c
    await c.close()


@pytest.fixture
def config() -> QdrantConfig:
    return QdrantConfig(alias="kb", upsert_batch=2, search_ef=77)


@pytest.fixture
def spy(client: AsyncQdrantClient, monkeypatch: pytest.MonkeyPatch) -> Spy:
    return Spy(client, monkeypatch)


@pytest.fixture
async def index(client: AsyncQdrantClient, config: QdrantConfig, spy: Spy) -> QdrantIndex:
    idx = QdrantIndex(config, DIM, client=client)
    await idx.ensure_collection("kb_v1")
    await idx.switch_alias("kb_v1")
    spy.calls.clear()
    return idx


def _payload(doc: str, path: str, **extra: Any) -> ChunkPayload:
    parts = path.split("/")
    base: dict[str, Any] = {
        "chunk_id": "", "doc_id": doc, "source_id": "repo", "doc_type": "code", "path": path,
        "path_prefixes": ["/".join(parts[: i + 1]) for i in range(len(parts))],
        "language": "python", "title": None, "breadcrumbs": [], "symbol": None,
        "start_line": 1, "end_line": 1, "page_start": None, "page_end": None,
        "content_hash": "h", "indexed_at": "2026-11-30T00:00:00Z", "index_version": 1,
        "text": doc,
    }  # fmt: skip
    base.update(extra)
    return ChunkPayload(**base)  # type: ignore[typeddict-item]


def _chunk(
    n: int, dense: list[float], terms: dict[int, float], doc: str = "d", path: str = "src/a.py",
    **extra: Any,
) -> EmbeddedChunk:  # fmt: skip
    point_id = str(uuid.UUID(int=n))
    payload = _payload(doc, path, **extra)
    payload["chunk_id"] = point_id
    indices = sorted(terms)
    return EmbeddedChunk(
        point_id=point_id,
        dense=dense,
        sparse=SparseVector(tuple(indices), tuple(terms[i] for i in indices)),
        payload=payload,
    )


def _query(
    dense: list[float] | None, sparse: dict[int, float] | None, **filters: Any
) -> StoreQuery:
    vector = None
    if sparse is not None:
        indices = sorted(sparse)
        vector = SparseVector(tuple(indices), tuple(sparse[i] for i in indices))
    return StoreQuery(
        dense=dense, sparse=vector, filters=SearchFilters(**filters), prefetch_limit=50, limit=10
    )


def test_the_classes_are_the_protocols(config: QdrantConfig) -> None:
    index: IndexAdmin = QdrantIndex(config, DIM, client=AsyncQdrantClient(location=":memory:"))
    _: VectorStore = index.store()


def test_collection_names_carry_the_version(config: QdrantConfig) -> None:
    assert collection_name(config, 1) == "kb_v1"
    assert collection_name(QdrantConfig(collection_prefix="t_"), 12) == "t_12"


# --- filters (TS§8.2) ------------------------------------------------------------------


def _any(key: str, values: list[str]) -> qm.FieldCondition:
    return qm.FieldCondition(key=key, match=qm.MatchAny(any=values))


@pytest.mark.parametrize(
    ("filters", "must"),
    [
        ({"doc_type": ["code", "pdf"]}, [_any("doc_type", ["code", "pdf"])]),
        ({"source_id": ["repo"]}, [_any("source_id", ["repo"])]),
        ({"language": ["python"]}, [_any("language", ["python"])]),
        (
            {"path_prefix": "src/rag"},
            [qm.FieldCondition(key="path_prefixes", match=qm.MatchValue(value="src/rag"))],
        ),
        (
            {"doc_type": ["code"], "source_id": ["repo", "docs"], "language": ["go"],
             "path_prefix": "src"},
            [_any("doc_type", ["code"]), _any("source_id", ["repo", "docs"]),
             _any("language", ["go"]),
             qm.FieldCondition(key="path_prefixes", match=qm.MatchValue(value="src"))],
        ),
    ],
    ids=["doc_type", "source_id", "language", "path_prefix", "all"],
)  # fmt: skip
def test_each_filter_is_a_must_condition(filters: dict[str, Any], must: list[Any]) -> None:
    assert search_filter(SearchFilters(**filters)) == qm.Filter(must=must)


def test_no_filters_and_empty_lists_mean_no_filter() -> None:
    assert search_filter(SearchFilters()) is None
    assert search_filter(SearchFilters(doc_type=[], source_id=[], language=[])) is None


# --- the collection (TS§8.1) -----------------------------------------------------------


async def test_the_collection_has_the_ts_schema(client: AsyncQdrantClient, spy: Spy) -> None:
    config = QdrantConfig(hnsw=HnswConfig(m=16, ef_construct=128))
    await QdrantIndex(config, 1024, client=client).ensure_collection("kb_v1")
    (create,) = spy.of("create_collection")
    dense = create["vectors_config"]["dense"]
    assert (dense.size, dense.distance) == (1024, qm.Distance.COSINE)
    assert (dense.hnsw_config.m, dense.hnsw_config.ef_construct) == (16, 128)
    assert create["sparse_vectors_config"] == {
        "bm25": qm.SparseVectorParams(modifier=qm.Modifier.IDF)
    }
    assert create["quantization_config"] == qm.ScalarQuantization(
        scalar=qm.ScalarQuantizationConfig(type=qm.ScalarType.INT8, always_ram=True)
    )
    indexes = {(c["args"][1], c["field_schema"]) for c in spy.of("create_payload_index")}
    assert indexes == {(field, qm.PayloadSchemaType.KEYWORD) for field in PAYLOAD_INDEXES}
    assert set(PAYLOAD_INDEXES) == {
        "source_id", "doc_type", "language", "path", "path_prefixes", "doc_id"
    }  # fmt: skip


async def test_ensuring_twice_creates_once_and_keeps_the_points(
    client: AsyncQdrantClient, config: QdrantConfig, spy: Spy
) -> None:
    index = QdrantIndex(config, DIM, client=client)
    await index.ensure_collection("kb_v1")
    await index.store("kb_v1").upsert([_chunk(1, [1, 0, 0, 0], {1: 1.0})])
    await index.ensure_collection("kb_v1")
    assert len(spy.of("create_collection")) == 1
    assert len(await index.store("kb_v1").retrieve([str(uuid.UUID(int=1))])) == 1


def _answers(
    client: AsyncQdrantClient,
    monkeypatch: pytest.MonkeyPatch,
    statuses: list[int],
    seconds: float = 0.0,
) -> list[int]:
    """`get_collection` first answers these HTTP statuses, then reads the collection.

    Every answer after the first one takes `seconds`.
    """
    real = client.get_collection
    left = list(statuses)
    calls: list[int] = []

    async def get_collection(name: str) -> qm.CollectionInfo:
        calls.append(1)
        if len(calls) > 1:
            await asyncio.sleep(seconds)
        if left:
            status = left.pop(0)
            raise UnexpectedResponse(status, "x", b'{"status":{"error":"x"}}', httpx.Headers())
        return await real(name)

    monkeypatch.setattr(client, "get_collection", get_collection)
    return calls


async def test_reading_a_collection_waits_while_another_process_creates_it(
    client: AsyncQdrantClient, config: QdrantConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Qdrant answers 500 "0 of 0 read operations failed" until the creator's shards are ready.
    await QdrantIndex(config, DIM, client=client).ensure_collection("kb_v1")
    calls = _answers(client, monkeypatch, [500, 503, 500])
    await QdrantIndex(config, DIM, client=client).ensure_collection("kb_v1")
    assert len(calls) == 4


@pytest.mark.parametrize("status", [404, 403])
async def test_a_4xx_on_reading_is_a_store_error_at_once(
    client: AsyncQdrantClient, config: QdrantConfig, monkeypatch: pytest.MonkeyPatch, status: int
) -> None:
    await QdrantIndex(config, DIM, client=client).ensure_collection("kb_v1")
    calls = _answers(client, monkeypatch, [status])
    with pytest.raises(StoreError, match=rf"Qdrant at {config.url}: read kb_v1 failed.*{status}"):
        await QdrantIndex(config, DIM, client=client).ensure_collection("kb_v1")
    assert len(calls) == 1


@pytest.mark.parametrize(
    ("ready_s", "seconds"),
    [
        # Reads at 0, 0.02, 0.06, 0.14, 0.30, 0.62, then a pause of 0.5: it must end at the limit,
        # neither run past it (1.12) nor be skipped (giving up at 0.62).
        (0.9, 0.0),
        (0.05, 0.2),  # a slow read that is still running at the limit is not waited for
    ],
)
async def test_a_lasting_5xx_is_a_store_error_within_ready_s(
    client: AsyncQdrantClient,
    config: QdrantConfig,
    monkeypatch: pytest.MonkeyPatch,
    ready_s: float,
    seconds: float,
) -> None:
    await QdrantIndex(config, DIM, client=client).ensure_collection("kb_v1")
    monkeypatch.setattr(store_module, "_READY_S", ready_s)
    calls = _answers(client, monkeypatch, [503] * 1000, seconds)
    started = time.monotonic()
    with pytest.raises(StoreError, match=rf"Qdrant at {config.url}: read kb_v1 failed.*503"):
        await QdrantIndex(config, DIM, client=client).ensure_collection("kb_v1")
    elapsed = time.monotonic() - started
    assert ready_s - 0.01 <= elapsed < ready_s + 0.1
    assert len(calls) >= 2  # retried before giving up


async def test_a_first_read_slower_than_ready_s_is_a_store_error(
    client: AsyncQdrantClient, config: QdrantConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    await QdrantIndex(config, DIM, client=client).ensure_collection("kb_v1")
    monkeypatch.setattr(store_module, "_READY_S", 0.05)

    async def hanging(name: str) -> qm.CollectionInfo:
        await asyncio.sleep(1)
        raise AssertionError("not cancelled")

    monkeypatch.setattr(client, "get_collection", hanging)
    started = time.monotonic()
    with pytest.raises(StoreError, match=rf"Qdrant at {config.url}: read kb_v1 failed: Timeout"):
        await QdrantIndex(config, DIM, client=client).ensure_collection("kb_v1")
    assert time.monotonic() - started < 0.15


async def test_a_collection_of_another_size_is_refused(
    client: AsyncQdrantClient, config: QdrantConfig
) -> None:
    await QdrantIndex(config, DIM, client=client).ensure_collection("kb_v1")
    with pytest.raises(StoreError, match="dense size 4, expected 8"):
        await QdrantIndex(config, 8, client=client).ensure_collection("kb_v1")


COSINE_4 = qm.VectorParams(size=4, distance=qm.Distance.COSINE)
IDF = {"bm25": qm.SparseVectorParams(modifier=qm.Modifier.IDF)}


@pytest.mark.parametrize(
    ("create", "problem"),
    [
        ({"vectors_config": {"dense": qm.VectorParams(size=4, distance=qm.Distance.DOT)},
          "sparse_vectors_config": IDF}, "dense distance Dot, expected Cosine"),
        ({"vectors_config": {"dense": COSINE_4}}, "no sparse vector 'bm25'"),
        ({"vectors_config": {"dense": COSINE_4},
          "sparse_vectors_config": {"bm25": qm.SparseVectorParams()}},
         "bm25 modifier none, expected idf"),
        ({"vectors_config": COSINE_4, "sparse_vectors_config": IDF}, "no named vector 'dense'"),
        ({"vectors_config": {"dense": qm.VectorParams(size=8, distance=qm.Distance.COSINE)},
          "sparse_vectors_config": IDF}, "dense size 8, expected 4"),
        # review of de8ce7b: how the values are stored matters as much
        ({"vectors_config": {"dense": qm.VectorParams(size=4, distance=qm.Distance.COSINE,
                                                      datatype=qm.Datatype.UINT8)},
          "sparse_vectors_config": IDF}, "dense stored as uint8, expected float32"),
        ({"vectors_config": {"dense": COSINE_4},
          "sparse_vectors_config": {"bm25": qm.SparseVectorParams(
              modifier=qm.Modifier.IDF, index=qm.SparseIndexParams(datatype=qm.Datatype.UINT8))}},
         "bm25 stored as uint8, expected float32"),
        ({"vectors_config": {"dense": qm.VectorParams(
            size=4, distance=qm.Distance.COSINE,
            multivector_config=qm.MultiVectorConfig(comparator=qm.MultiVectorComparator.MAX_SIM))},
          "sparse_vectors_config": IDF}, "dense is a multivector"),
    ],
    ids=["dot", "no bm25", "no idf", "unnamed vector", "size", "uint8", "bm25 uint8", "multi"],
)  # fmt: skip
async def test_an_existing_collection_must_match_ts_8_1(
    client: AsyncQdrantClient, config: QdrantConfig, create: dict[str, Any], problem: str
) -> None:
    # Review of b193502: a collection without bm25 or with Dot was accepted, search failed later.
    await client.create_collection("kb_v1", **create)
    with pytest.raises(StoreError) as error:
        await QdrantIndex(config, DIM, client=client).ensure_collection("kb_v1")
    message = str(error.value)
    assert "collection kb_v1 does not match TS§8.1" in message and problem in message
    assert "rag ingest --rebuild" in message


async def test_every_mismatch_is_named_at_once(
    client: AsyncQdrantClient, config: QdrantConfig
) -> None:
    dense = {"dense": qm.VectorParams(size=8, distance=qm.Distance.EUCLID)}
    await client.create_collection("kb_v1", vectors_config=dense)
    with pytest.raises(StoreError) as error:
        await QdrantIndex(config, DIM, client=client).ensure_collection("kb_v1")
    assert "dense size 8, expected 4; dense distance Euclid, expected Cosine; no sparse vector" in (
        str(error.value)
    )


async def test_other_hnsw_settings_are_only_a_warning(
    client: AsyncQdrantClient, config: QdrantConfig, caplog: pytest.LogCaptureFixture
) -> None:
    dense = qm.VectorParams(
        size=4, distance=qm.Distance.COSINE, hnsw_config=qm.HnswConfigDiff(m=8, ef_construct=64)
    )
    await client.create_collection(
        "kb_v1", vectors_config={"dense": dense}, sparse_vectors_config=IDF
    )
    await QdrantIndex(config, DIM, client=client).ensure_collection("kb_v1")
    assert "hnsw m=8 ef_construct=64, expected m=16 ef_construct=128" in caplog.text
    assert "speed, memory or precision only" in caplog.text


# --- points ----------------------------------------------------------------------------


async def test_upsert_goes_in_batches_and_waits(index: QdrantIndex, spy: Spy) -> None:
    chunks = [_chunk(i, [1, 0, 0, 0], {i: 1.0}) for i in range(1, 6)]
    await index.store().upsert(chunks)
    calls = spy.of("upsert")
    assert [len(c["points"]) for c in calls] == [2, 2, 1]  # upsert_batch = 2
    assert all(c["wait"] is True and c["args"][0] == "kb" for c in calls)
    assert len(await index.store().retrieve([c.point_id for c in chunks])) == 5


async def test_upsert_overwrites_by_id(index: QdrantIndex) -> None:
    store = index.store()
    await store.upsert([_chunk(1, [1, 0, 0, 0], {1: 1.0}, doc="old")])
    await store.upsert([_chunk(1, [1, 0, 0, 0], {1: 1.0}, doc="new")])
    (payload,) = await store.retrieve([str(uuid.UUID(int=1))])
    assert payload["doc_id"] == "new"


async def test_retrieve_keeps_the_order_and_skips_unknown_ids(index: QdrantIndex) -> None:
    store = index.store()
    await store.upsert([_chunk(i, [1, 0, 0, 0], {i: 1.0}, doc=f"d{i}") for i in (1, 2, 3)])
    ids = [str(uuid.UUID(int=i)) for i in (3, 9, 1)]
    assert [p["doc_id"] for p in await store.retrieve(ids)] == ["d3", "d1"]
    assert await store.retrieve([]) == []


async def test_retrieve_orders_whatever_order_the_server_answers_in(
    index: QdrantIndex, client: AsyncQdrantClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = index.store()
    await store.upsert([_chunk(i, [1, 0, 0, 0], {i: 1.0}, doc=f"d{i}") for i in (1, 2, 3)])
    original = client.retrieve

    async def reversed_retrieve(*args: Any, **kwargs: Any) -> Any:
        return list(reversed(await original(*args, **kwargs)))

    monkeypatch.setattr(client, "retrieve", reversed_retrieve)
    ids = [str(uuid.UUID(int=i)) for i in (2, 3, 1)]
    assert [p["doc_id"] for p in await store.retrieve(ids)] == ["d2", "d3", "d1"]


async def test_delete_docs_and_the_tail_of_a_document(index: QdrantIndex, spy: Spy) -> None:
    store = index.store()
    await store.upsert([
        _chunk(1, [1, 0, 0, 0], {1: 1.0}, doc="a"), _chunk(2, [1, 0, 0, 0], {1: 1.0}, doc="a"),
        _chunk(3, [1, 0, 0, 0], {1: 1.0}, doc="b"), _chunk(4, [1, 0, 0, 0], {1: 1.0}, doc="c"),
    ])  # fmt: skip
    ids = [str(uuid.UUID(int=i)) for i in (1, 2, 3, 4)]
    await store.delete_points([ids[1], str(uuid.UUID(int=99))])  # tail of "a"; unknown ignored
    assert [p["doc_id"] for p in await store.retrieve(ids)] == ["a", "b", "c"]
    await store.delete_docs(["a", "c"])
    assert [p["doc_id"] for p in await store.retrieve(ids)] == ["b"]
    assert all(c["wait"] is True for c in spy.of("delete"))
    spy.calls.clear()
    await store.delete_docs([])
    await store.delete_points([])
    assert spy.of("delete") == []


# --- search (TS§8.4) -------------------------------------------------------------------


async def _corpus(store: QdrantStore) -> None:
    await store.upsert([
        _chunk(1, [1, 0, 0, 0], {10: 1.0}, doc="near", path="src/rag/a.py"),
        _chunk(2, [0, 1, 0, 0], {20: 1.0}, doc="term", path="docs/b.md", doc_type="markdown",
               language=None),
        _chunk(3, [0, 0, 1, 0], {30: 1.0}, doc="other", path="src/rag/c.go", language="go"),
    ])  # fmt: skip


async def test_hybrid_fuses_both_branches_with_the_filter_in_each(
    index: QdrantIndex, spy: Spy
) -> None:
    store = index.store()
    await _corpus(store)
    hits = await store.search(_query([1, 0, 0, 0], {20: 1.0}, path_prefix="src"))
    assert [h.payload["doc_id"] for h in hits][:1] == ["near"]  # "term" is not under src/
    assert {h.payload["doc_id"] for h in hits} <= {"near", "other"}
    (call,) = spy.of("query_points")
    flt = search_filter(SearchFilters(path_prefix="src"))
    dense, sparse = call["prefetch"]
    assert (dense.using, dense.filter, dense.limit) == ("dense", flt, 50)
    assert (sparse.using, sparse.filter, sparse.limit) == ("bm25", flt, 50)
    assert dense.params == qm.SearchParams(hnsw_ef=77)  # search_ef
    assert call["query"] == qm.FusionQuery(fusion=qm.Fusion.RRF)
    assert (call["limit"], call["with_payload"]) == (10, True)


async def test_hybrid_finds_what_only_one_branch_sees(index: QdrantIndex) -> None:
    store = index.store()
    await _corpus(store)
    hits = await store.search(_query([1, 0, 0, 0], {20: 1.0}))
    assert {h.payload["doc_id"] for h in hits[:2]} == {"near", "term"}
    assert hits[0].score > 0 and hits[0].chunk_id == hits[0].payload["chunk_id"]


async def test_dense_and_bm25_alone_are_single_queries(index: QdrantIndex, spy: Spy) -> None:
    store = index.store()
    await _corpus(store)
    dense = await store.search(_query([0, 0, 1, 0], None, language=["go"]))
    bm25 = await store.search(_query(None, {20: 1.0}, doc_type=["markdown"]))
    assert [h.payload["doc_id"] for h in dense] == ["other"]
    assert [h.payload["doc_id"] for h in bm25] == ["term"]
    first, second = spy.of("query_points")
    assert first.get("prefetch") is None and first["using"] == "dense"
    assert first["query_filter"] == search_filter(SearchFilters(language=["go"]))
    assert first["search_params"] == qm.SearchParams(hnsw_ef=77)
    assert second.get("prefetch") is None and second["using"] == "bm25"


def test_a_query_without_vectors_is_a_value_error() -> None:
    with pytest.raises(ValueError, match="dense or a sparse"):
        _query(None, None)


# --- aliases (TS§8.3) ------------------------------------------------------------------


async def test_the_alias_switches_in_one_request(
    client: AsyncQdrantClient, config: QdrantConfig, spy: Spy
) -> None:
    index = QdrantIndex(config, DIM, client=client)
    for name in ("kb_v1", "kb_v2"):
        await index.ensure_collection(name)
    assert await index.alias_target() is None
    await index.switch_alias("kb_v1")
    await index.switch_alias("kb_v2")
    first, second = (c["change_aliases_operations"] for c in spy.of("update_collection_aliases"))
    assert [type(a).__name__ for a in first] == ["CreateAliasOperation"]
    assert [type(a).__name__ for a in second] == ["DeleteAliasOperation", "CreateAliasOperation"]
    assert await index.alias_target() == "kb_v2"
    assert index.store().collection == "kb" and index.store("kb_v1").collection == "kb_v1"


async def test_only_a_collection_behind_no_alias_can_be_dropped(
    client: AsyncQdrantClient, config: QdrantConfig
) -> None:
    index = QdrantIndex(config, DIM, client=client)
    for name in ("kb_v1", "kb_v2"):
        await index.ensure_collection(name)
    await index.switch_alias("kb_v2")
    with pytest.raises(StoreError, match="kb_v2 is behind the alias kb"):
        await index.drop_collection("kb_v2")
    await index.drop_collection("kb_v1")
    assert not await client.collection_exists("kb_v1")


# --- failures --------------------------------------------------------------------------

URL = "http://qdrant.test:6333"


def _operations(index: QdrantIndex) -> dict[str, Callable[[], Any]]:
    store = index.store("kb_v1")
    chunk = _chunk(1, [1, 0, 0, 0], {1: 1.0})
    return {
        "ensure_collection": lambda: index.ensure_collection("kb_v1"),
        "alias_target": index.alias_target,
        "switch_alias": lambda: index.switch_alias("kb_v1"),
        "drop_collection": lambda: index.drop_collection("kb_v1"),
        "upsert": lambda: store.upsert([chunk]),
        "delete_docs": lambda: store.delete_docs(["d"]),
        "delete_points": lambda: store.delete_points([chunk.point_id]),
        "retrieve": lambda: store.retrieve([chunk.point_id]),
        "search": lambda: store.search(_query([1, 0, 0, 0], {1: 1.0})),
    }


OPERATIONS = list(_operations(QdrantIndex(QdrantConfig(url=URL), DIM)))


@pytest.mark.parametrize("operation", OPERATIONS)
@pytest.mark.parametrize(
    "failure",
    [httpx.ConnectError("refused"), httpx.Response(500, json={"status": {"error": "boom"}})],
    ids=["unreachable", "http 500"],
)
@respx.mock
async def test_any_failure_is_a_store_error_naming_the_url(operation: str, failure: Any) -> None:
    respx.route(host="qdrant.test").mock(side_effect=[failure] * 5)
    index = QdrantIndex(QdrantConfig(url=URL), DIM)
    with pytest.raises(StoreError, match=r"Qdrant at http://qdrant\.test:6333: "):
        await _operations(index)[operation]()
    await index.aclose()
