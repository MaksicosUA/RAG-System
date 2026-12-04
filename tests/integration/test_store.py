"""The Qdrant store on the real server (`make up`), in collections of its own."""

import asyncio
import json
import math
import random
import socket
import subprocess
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from typing import Any

import pytest
from qdrant_client import models as qm

from rag.core.api import SearchFilters
from rag.core.config import QdrantConfig, load_settings, project_root
from rag.core.errors import StoreError
from rag.core.ids import path_prefixes
from rag.core.types import ChunkPayload, EmbeddedChunk, StoreQuery
from rag.sparse import Bm25Encoder
from rag.store import QdrantIndex

pytestmark = pytest.mark.integration
DIM = 8
BM25 = Bm25Encoder(avgdl=10, k1=1.2, b=0.75)


@pytest.fixture
async def index() -> AsyncIterator[QdrantIndex]:
    """An index with its own alias (test_<random>) and collections <alias>_v1, _v2, ..."""
    alias = f"test_{uuid.uuid4().hex[:10]}"
    config = load_settings().qdrant.model_copy(update={"alias": alias})
    idx = QdrantIndex(config, DIM)
    yield idx
    collections = (await idx.client.get_collections()).collections
    if await idx.alias_target() is not None:
        await idx.client.update_collection_aliases(
            change_aliases_operations=[
                {"delete_alias": {"alias_name": alias}}  # type: ignore[list-item]
            ]
        )
    for c in collections:
        if c.name.startswith(alias):
            await idx.client.delete_collection(c.name)
    await idx.aclose()


def _unit(rng: random.Random) -> list[float]:
    v = [rng.gauss(0, 1) for _ in range(DIM)]
    n = math.sqrt(sum(x * x for x in v))
    return [x / n for x in v]


def _chunk(n: int, text: str, dense: list[float], **fields: Any) -> EmbeddedChunk:
    point_id = str(uuid.UUID(int=n))
    path = fields.pop("path", f"src/rag/f{n}.py")
    doc_type = fields.pop("doc_type", "code")
    payload: dict[str, Any] = {
        "chunk_id": point_id, "doc_id": fields.pop("doc_id", f"doc{n}"), "source_id": "repo",
        "doc_type": doc_type, "path": path, "path_prefixes": path_prefixes(path),
        "language": "python", "title": None, "breadcrumbs": [], "symbol": None,
        "start_line": 1, "end_line": 1, "page_start": None, "page_end": None,
        "content_hash": "h", "indexed_at": "2026-11-30T00:00:00Z", "index_version": 1,
        "text": text, **fields,
    }  # fmt: skip
    (sparse,) = BM25.encode_documents([text], [doc_type])
    return EmbeddedChunk(point_id, dense, sparse, ChunkPayload(**payload))  # type: ignore[typeddict-item]


def _rest(config: QdrantConfig, path: str) -> dict[str, Any]:
    with urllib.request.urlopen(f"{config.url}{path}") as response:
        return json.load(response)["result"]


async def test_the_collection_matches_ts_8_1_and_ensuring_is_idempotent(
    index: QdrantIndex,
) -> None:
    settings = load_settings()
    real = QdrantIndex(index._config, settings.models.embed_dim)  # pyright: ignore[reportPrivateUsage]
    name = f"{index.alias}_v1"
    await asyncio.gather(*(real.ensure_collection(name) for _ in range(3)))  # concurrently
    await real.ensure_collection(name)  # and again
    info = _rest(index._config, f"/collections/{name}")  # pyright: ignore[reportPrivateUsage]
    params = info["config"]["params"]
    assert params["vectors"] == {
        "dense": {"size": 1024, "distance": "Cosine", "hnsw_config": {"m": 16, "ef_construct": 128}}
    }
    assert params["sparse_vectors"] == {"bm25": {"modifier": "idf"}}
    assert info["config"]["quantization_config"] == {"scalar": {"type": "int8", "always_ram": True}}
    assert {k: v["data_type"] for k, v in info["payload_schema"].items()} == {
        field: "keyword"
        for field in ("source_id", "doc_type", "language", "path", "path_prefixes", "doc_id")
    }
    await real.aclose()


async def test_hybrid_finds_the_exact_identifier_and_the_paraphrase(index: QdrantIndex) -> None:
    rng = random.Random(1)
    name = f"{index.alias}_v1"
    await index.ensure_collection(name)
    await index.switch_alias(name)
    query_vector = _unit(rng)
    far = [-x for x in query_vector]  # opposite: dense never ranks it high
    chunks = [
        # only BM25 can see it: the exact identifier, a dense vector far from the query
        _chunk(1, "def getUserById(user_id): return db.get(user_id)", far),
        # only dense can see it: no shared term, the dense vector of the query (a paraphrase)
        _chunk(2, "fetch a person record with its key", query_vector),
        *(_chunk(n, f"unrelated text number {n} about bananas", _unit(rng)) for n in range(3, 40)),
    ]
    store = index.store()
    await store.upsert(chunks)
    sparse = BM25.encode_query("getUserById")
    q = {"filters": SearchFilters(), "prefetch_limit": 50, "limit": 5}
    hybrid = await store.search(StoreQuery(dense=query_vector, sparse=sparse, **q))
    dense = await store.search(StoreQuery(dense=query_vector, sparse=None, **q))
    bm25 = await store.search(StoreQuery(dense=None, sparse=sparse, **q))
    top = [h.payload["doc_id"] for h in hybrid[:2]]
    assert set(top) == {"doc1", "doc2"}
    assert "doc1" not in [h.payload["doc_id"] for h in dense]
    assert [h.payload["doc_id"] for h in bm25] == ["doc1"]


async def test_filters_use_the_payload_indexes(index: QdrantIndex) -> None:
    rng = random.Random(2)
    name = f"{index.alias}_v1"
    await index.ensure_collection(name)
    store = index.store(name)
    await store.upsert([
        _chunk(1, "hybrid search", _unit(rng), path="src/rag/retrieval/hybrid.py"),
        _chunk(2, "hybrid search", _unit(rng), path="docs/search.md", doc_type="markdown",
               language=None),
        _chunk(3, "hybrid search", _unit(rng), path="src/rag/store/q.go", language="go",
               source_id="other"),
    ])  # fmt: skip
    sparse = BM25.encode_query("hybrid search")

    async def found(**filters: Any) -> set[str]:
        q = StoreQuery(None, sparse, SearchFilters(**filters), prefetch_limit=50, limit=10)
        return {h.payload["doc_id"] for h in await store.search(q)}

    assert await found() == {"doc1", "doc2", "doc3"}
    assert await found(path_prefix="src/rag") == {"doc1", "doc3"}
    assert await found(path_prefix="src/rag/retrieval/hybrid.py") == {"doc1"}
    assert await found(path_prefix="src/ra") == set()  # whole path components only
    assert await found(doc_type=["markdown"]) == {"doc2"}
    assert await found(language=["go", "python"]) == {"doc1", "doc3"}
    assert await found(source_id=["other"]) == {"doc3"}
    assert await found(path_prefix="src", language=["python"], doc_type=["code"]) == {"doc1"}


async def test_searching_while_the_alias_switches_never_fails(index: QdrantIndex) -> None:
    rng = random.Random(3)
    names = [f"{index.alias}_v1", f"{index.alias}_v2"]
    chunks = [_chunk(n, f"alpha beta {n}", _unit(rng)) for n in range(1, 30)]
    for name in names:
        await index.ensure_collection(name)
        await index.store(name).upsert(chunks)
    await index.switch_alias(names[0])
    store = index.store()
    q = StoreQuery(_unit(rng), BM25.encode_query("alpha"), SearchFilters(), 50, 10)
    stop = asyncio.Event()
    results: list[int] = []

    async def search() -> None:
        while not stop.is_set():
            results.append(len(await store.search(q)))

    searchers = [asyncio.create_task(search()) for _ in range(4)]
    for i in range(20):
        await index.switch_alias(names[(i + 1) % 2])
        await asyncio.sleep(0.01)
    stop.set()
    await asyncio.gather(*searchers)  # any StoreError would surface here
    assert results and all(n == 10 for n in results)
    assert await index.alias_target() == names[0]


async def test_a_document_tail_and_whole_documents_are_deleted(index: QdrantIndex) -> None:
    rng = random.Random(4)
    name = f"{index.alias}_v1"
    await index.ensure_collection(name)
    store = index.store(name)
    chunks = [_chunk(n, "text", _unit(rng), doc_id="a" if n < 4 else "b") for n in range(1, 6)]
    await store.upsert(chunks)
    ids = [c.point_id for c in chunks]
    await store.delete_points(ids[2:3])  # the tail of "a" after it shrank to 2 chunks
    assert [p["doc_id"] for p in await store.retrieve(ids)] == ["a", "a", "b", "b"]
    await store.delete_docs(["b"])
    assert [p["chunk_id"] for p in await store.retrieve(ids)] == ids[:2]


@pytest.mark.parametrize(
    ("distance", "sparse", "problem"),
    [
        (qm.Distance.COSINE, None, "no sparse vector 'bm25'"),
        (qm.Distance.DOT, {"bm25": qm.SparseVectorParams(modifier=qm.Modifier.IDF)},
         "dense distance Dot, expected Cosine"),
        # review of de8ce7b: uint8 storage turns the normalized vectors into zeros
        ((qm.Distance.COSINE, qm.Datatype.UINT8),
         {"bm25": qm.SparseVectorParams(modifier=qm.Modifier.IDF)},
         "dense stored as uint8, expected float32"),
    ],
    ids=["no bm25", "dot", "uint8"],
)  # fmt: skip
async def test_an_incompatible_collection_of_the_right_size_is_refused(
    index: QdrantIndex, distance: Any, sparse: dict[str, Any] | None, problem: str
) -> None:
    # Review of b193502: such a collection was accepted, and bm25 search failed with HTTP 400.
    name = f"{index.alias}_v1"
    metric, datatype = distance if isinstance(distance, tuple) else (distance, None)
    await index.client.create_collection(
        name,
        vectors_config={"dense": qm.VectorParams(size=DIM, distance=metric, datatype=datatype)},
        sparse_vectors_config=sparse,
    )
    with pytest.raises(StoreError, match=f"{name} does not match TS§8.1: .*{problem}"):
        await index.ensure_collection(name)


async def test_our_own_collection_gives_no_warning(
    index: QdrantIndex, caplog: pytest.LogCaptureFixture
) -> None:
    name = f"{index.alias}_v1"
    await index.ensure_collection(name)
    await index.ensure_collection(name)  # now it checks the existing one
    assert "differs from TS§8.1" not in caplog.text


INT8_IN_RAM = qm.ScalarQuantization(
    scalar=qm.ScalarQuantizationConfig(type=qm.ScalarType.INT8, always_ram=True)
)


@pytest.mark.parametrize(
    ("datatype", "quantization", "note"),
    [
        (None, None, "quantization None"),
        (None, qm.ScalarQuantization(scalar=qm.ScalarQuantizationConfig(
            type=qm.ScalarType.INT8, always_ram=False)), "always_ram=False"),
        (qm.Datatype.FLOAT16, INT8_IN_RAM, "dense stored as float16"),
    ],
    ids=["no quantization", "int8 on disk", "float16"],
)  # fmt: skip
async def test_speed_memory_and_precision_differences_are_warnings(
    index: QdrantIndex, caplog: pytest.LogCaptureFixture, datatype: qm.Datatype | None,
    quantization: qm.ScalarQuantization | None, note: str,
) -> None:  # fmt: skip
    # Review of de8ce7b: int8 with always_ram=false gave no warning (only presence was checked).
    name = f"{index.alias}_v1"
    await index.client.create_collection(
        name,
        vectors_config={"dense": qm.VectorParams(size=DIM, distance=qm.Distance.COSINE,
                                                 datatype=datatype)},
        sparse_vectors_config={"bm25": qm.SparseVectorParams(modifier=qm.Modifier.IDF)},
        hnsw_config=qm.HnswConfigDiff(m=16, ef_construct=128),
        quantization_config=quantization,
    )  # fmt: skip
    await index.ensure_collection(name)  # accepted: only a warning
    assert f"collection {name} differs from TS§8.1" in caplog.text and note in caplog.text
    assert "hnsw" not in caplog.text  # collection-level 16/128 counts when the vector sets none


async def test_an_unreachable_qdrant_is_a_store_error_with_its_url() -> None:
    index = QdrantIndex(QdrantConfig(url="http://127.0.0.1:1"), DIM)
    with pytest.raises(StoreError, match=r"Qdrant at http://127\.0\.0\.1:1: "):
        await index.ensure_collection("x")
    await index.aclose()


# --- a throwaway Qdrant on fresh storage --------------------------------------------------


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def fresh_qdrant(tmp_path: Path) -> Iterator[str]:
    """A second Qdrant with empty storage in tmp_path, on free ports; yields its URL.

    It logs to a file like `make up` does: with its output thrown away the race below hid.
    """
    binary = project_root() / "tools" / "qdrant"
    if not binary.is_file():
        pytest.skip("tools/qdrant is missing (make tools)")
    http, grpc = _free_port(), _free_port()
    env = {
        "QDRANT__STORAGE__STORAGE_PATH": str(tmp_path / "storage"),
        "QDRANT__STORAGE__SNAPSHOTS_PATH": str(tmp_path / "snapshots"),
        "QDRANT__SERVICE__HTTP_PORT": str(http),
        "QDRANT__SERVICE__GRPC_PORT": str(grpc),
        "QDRANT__TELEMETRY_DISABLED": "true",
    }
    config = project_root() / "config" / "qdrant.yaml"
    log = (tmp_path / "qdrant.log").open("wb")
    proc = subprocess.Popen(
        [str(binary), "--config-path", str(config)],
        cwd=tmp_path,
        env=env,
        stdout=log,
        stderr=subprocess.STDOUT,
    )
    url = f"http://127.0.0.1:{http}"
    try:
        deadline = time.monotonic() + 30
        while True:
            try:
                with urllib.request.urlopen(f"{url}/readyz", timeout=1) as r:
                    if r.status == 200:
                        break
            except (urllib.error.URLError, OSError):
                if time.monotonic() > deadline or proc.poll() is not None:
                    raise
                time.sleep(0.1)
        yield url
    finally:
        proc.terminate()
        proc.wait(30)
        log.close()


async def test_concurrent_ensuring_waits_for_a_collection_still_being_created(
    fresh_qdrant: str,
) -> None:
    # The losers get 409, then reading the schema answered HTTP 500 for ~20 ms
    # ("0 of 0 read operations failed") until the winner's shards were ready.
    index = QdrantIndex(QdrantConfig(url=fresh_qdrant), 1024)
    for round_ in range(3):
        name = f"race_v{round_}"
        await asyncio.gather(*(index.ensure_collection(name) for _ in range(3)))
        info = await index.client.get_collection(name)
        assert info.payload_schema.keys() == {
            "source_id", "doc_type", "language", "path", "path_prefixes", "doc_id"
        }  # fmt: skip
    await index.aclose()
