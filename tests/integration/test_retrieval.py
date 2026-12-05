"""Search end to end on the running services (`make up`): the fixture corpus is ingested into
its own alias, then searched with the real model server (embeddings and reranker), Qdrant and
tokenizer. L2/L3 use an in-process cache, so the project's Redis is not touched."""

import asyncio
import shutil
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import pytest
from typer.testing import CliRunner

from rag.cli import app
from rag.core.api import SearchRequest, SearchResponse
from rag.core.config import Settings, SourceConfig, load_settings, load_sources
from rag.core.fakes import DictCache
from rag.core.types import SearchMode
from rag.ingest.chunkers import Chunker, Grammars, grammar_dir
from rag.ingest.loaders import load_file
from rag.ingest.scanner import scan
from rag.ingest.tokens import HfTokenCounter, tokenizer_dir
from rag.providers import HttpEmbedder, HttpReranker
from rag.retrieval import ManifestText, ManifestVersion, Retriever, embed_text
from rag.sparse.encoder import Bm25Encoder
from rag.store import QdrantIndex

pytestmark = pytest.mark.integration

CORPUS = Path(__file__).parents[1] / "fixtures" / "corpus"
DOWN = "http://127.0.0.1:9"  # nothing listens on the discard port


@dataclass(frozen=True)
class Indexed:
    settings: Settings
    sources: list[SourceConfig]


@pytest.fixture(scope="module")
def indexed(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Indexed]:
    """The corpus ingested with `rag ingest` into a throwaway alias."""
    tmp = tmp_path_factory.mktemp("retrieval")
    real = load_settings()
    alias = f"test_search_{uuid.uuid4().hex[:8]}"
    data = tmp / "data"
    data.mkdir()
    for name in ("models", "cache"):
        (data / name).symlink_to(real.data_dir / name)
    root = tmp / "corpus"
    shutil.copytree(CORPUS, root)
    (tmp / "rag.yaml").write_text(
        f"data_dir: {data}\nqdrant:\n  alias: {alias}\n  collection_prefix: {alias}_v\n"
    )
    (tmp / "sources.yaml").write_text(
        "sources:\n"
        f"  - id: repo\n    kind: repo\n    path: {root / 'repo'}\n"
        f"  - id: docs\n    kind: files\n    path: {root / 'docs'}\n"
        f"  - id: memory\n    kind: memory\n    path: {root / 'memory'}\n"
    )
    env = {"RAG_CONFIG": str(tmp / "rag.yaml"), "RAG_SOURCES": str(tmp / "sources.yaml")}
    with pytest.MonkeyPatch.context() as mp:
        for key, value in env.items():
            mp.setenv(key, value)
        result = CliRunner().invoke(app, ["ingest"])
        assert result.exit_code == 0, result.output
        settings = load_settings()
        sources = load_sources()
    try:
        yield Indexed(settings, sources)
    finally:
        url = settings.qdrant.url.rstrip("/")
        httpx.post(f"{url}/collections/aliases", json={
            "actions": [{"delete_alias": {"alias_name": alias}}]
        }, timeout=10)  # fmt: skip
        names = httpx.get(f"{url}/collections", timeout=10).json()["result"]["collections"]
        for c in names:
            if c["name"].startswith(alias):
                httpx.delete(f"{url}/collections/{c['name']}", timeout=10)


async def _search(settings: Settings, request: SearchRequest, **models: Any) -> SearchResponse:
    responses = await _searches(settings, [request], **models)
    return responses[0]


async def _searches(
    settings: Settings, requests: list[SearchRequest], **models: Any
) -> list[SearchResponse]:
    config = settings.models.model_copy(update={"retries": 0, **models})
    embedder, reranker = HttpEmbedder(config), HttpReranker(config)
    index = QdrantIndex(settings.qdrant, settings.models.embed_dim)
    tokens = HfTokenCounter.from_cache(config.embed_model, tokenizer_dir(settings.data_dir))
    retriever = Retriever(
        settings=settings,
        store=index.store(),
        embedder=embedder,
        reranker=reranker,
        bm25=Bm25Encoder(avgdl=1.0, k1=settings.bm25.k1, b=settings.bm25.b),
        tokens=tokens,
        index_version=ManifestVersion(settings.data_dir / "state.db"),
        doc_text=ManifestText(settings.data_dir / "state.db"),
        cache=DictCache(),
    )
    try:
        return [await retriever.search(r) for r in requests]
    finally:
        await embedder.aclose()
        await reranker.aclose()
        await index.aclose()


def test_hybrid_search_with_rerank_finds_the_identifier(indexed: Indexed) -> None:
    response = asyncio.run(_search(indexed.settings, SearchRequest(query="UserStore")))
    assert (response.reranked, response.degraded, response.index_version) == (True, [], 1)
    top = response.hits[0]
    assert (top.path, top.doc_type, top.language) == ("src/app.py", "code", "python")
    assert "class UserStore" in top.text
    assert all(0 <= h.score <= 1 for h in response.hits)
    assert [h.rank for h in response.hits] == list(range(1, len(response.hits) + 1))


def test_a_repeated_search_is_served_from_l2(indexed: Indexed) -> None:
    request = SearchRequest(query="how are orders paid")
    first, second = asyncio.run(_searches(indexed.settings, [request, request]))
    assert (first.cache_hit, second.cache_hit) == (False, True)
    assert second.hits == first.hits
    assert second.took_ms < first.took_ms


@pytest.mark.parametrize("mode", ["dense", "bm25"])
def test_single_branch_modes(indexed: Indexed, mode: SearchMode) -> None:
    response = asyncio.run(_search(indexed.settings, SearchRequest(query="UserStore", mode=mode)))
    assert response.mode == mode and response.hits
    assert response.hits[0].path == "src/app.py"


def test_a_reranker_that_is_down_degrades_to_the_rrf_order(indexed: Indexed) -> None:
    response = asyncio.run(
        _search(indexed.settings, SearchRequest(query="UserStore"), rerank_url=DOWN)
    )
    assert (response.reranked, response.degraded) == (False, ["reranker_unavailable"])
    assert response.hits and response.hits[0].path == "src/app.py"


def test_an_embedder_that_is_down_degrades_hybrid_to_bm25(indexed: Indexed) -> None:
    response = asyncio.run(
        _search(indexed.settings, SearchRequest(query="UserStore"), embed_url=DOWN)
    )
    assert response.degraded == ["embedder_unavailable"]
    assert response.hits[0].path == "src/app.py"


def test_the_rerank_passage_is_the_embed_text_of_ingest(indexed: Indexed) -> None:
    """Every point's rebuilt `embed_text` equals what the chunker made, with the real tokenizer."""
    settings = indexed.settings
    tokens = HfTokenCounter.from_cache(
        settings.models.embed_model, tokenizer_dir(settings.data_dir)
    )
    chunker = Chunker(settings.chunking, tokens, Grammars(grammar_dir(settings.data_dir)))
    expected: dict[str, str] = {}
    for source in indexed.sources:
        for file in scan(source).files:
            for chunk in chunker.chunk(load_file(file.abs_path, source)):
                expected[chunk.chunk_id] = chunk.embed_text
    url = settings.qdrant.url.rstrip("/")
    points = httpx.post(
        f"{url}/collections/{settings.qdrant.alias}/points/scroll",
        json={"limit": 1000, "with_payload": True},
        timeout=10,
    ).json()["result"]["points"]
    assert len(points) == len(expected) > 9
    for point in points:
        payload = point["payload"]
        assert embed_text(payload, tokens, settings.chunking) == expected[payload["chunk_id"]]
