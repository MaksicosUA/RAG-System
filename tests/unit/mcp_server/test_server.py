"""The MCP tools (TS§11.1) through a real MCP client connected in-process, and `rag search` /
`rag serve`. The index is built by the real ingest pipeline over fakes."""

import asyncio
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest
from mcp import Client
from mcp_types import TextContent
from typer.testing import CliRunner

from rag import cli
from rag.core.api import SearchFilters, SearchResponse
from rag.core.config import Settings, SourceConfig
from rag.core.errors import ProviderUnavailable, StoreError
from rag.core.fakes import (
    DictCache,
    HashEmbedder,
    IdentityReranker,
    MemoryIndex,
    WhitespaceTokenCounter,
)
from rag.core.types import Candidate, StoreQuery
from rag.ingest.chunkers import Chunker
from rag.ingest.manifest import Manifest
from rag.ingest.pipeline import Ingester, IngestOptions, Planner, ingest_lock
from rag.mcp_server import tools
from rag.mcp_server.server import build_server
from rag.mcp_server.text import format_response
from rag.mcp_server.wiring import Services
from rag.retrieval import ManifestText, ManifestVersion, Retriever
from rag.sparse.encoder import Bm25Encoder

TOKENS = WhitespaceTokenCounter()
APP = (
    "class UserStore:\n    def get_user_by_id(self, user_id):\n"
    "        return self.users.get(user_id)\n"
)


class Embedder(HashEmbedder):
    def __init__(self) -> None:
        super().__init__(dim=8)
        self.down = False
        self.gate: asyncio.Event | None = None

    async def embed_query(self, text: str) -> list[float]:
        if self.down:
            raise ProviderUnavailable("model server at http://127.0.0.1:8081: refused")
        return await super().embed_query(text)

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if self.gate is not None:
            await self.gate.wait()
        return await super().embed_documents(texts)


class World:
    def __init__(self, tmp: Path) -> None:
        self.tmp = tmp
        self.settings = Settings.model_validate(
            {"data_dir": str(tmp / "data"), "models": {"embed_dim": 8}}
        )
        self.sources: list[SourceConfig] = []
        self.index = MemoryIndex(dim=8)
        self.embedder = Embedder()
        self.store_error: Exception | None = None
        self.states = [("qdrant", "127.0.0.1:6333", "ok"), ("redis", "127.0.0.1:6380", "ok")]

    def source(self, source_id: str, files: dict[str, str]) -> SourceConfig:
        root = self.tmp / "sources" / source_id
        for rel, text in files.items():
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            (root / rel).write_text(text)
        source = SourceConfig(id=source_id, kind="files", path=root, respect_gitignore=False)
        self.sources.append(source)
        return source

    @property
    def state(self) -> Path:
        return self.tmp / "data" / "state.db"

    @asynccontextmanager
    async def ingester(self, planner: Planner) -> AsyncIterator[Ingester]:
        yield Ingester(
            planner=planner,
            index=self.index,
            embedder=self.embedder,
            chunker=Chunker(self.settings.chunking, TOKENS),
            encoder=lambda avgdl: Bm25Encoder(avgdl=avgdl, k1=1.2, b=0.75),
            lock_path=self.tmp / "data" / "run" / "ingest.lock",
            collection_prefix="kb_v",
            embed_batch_size=32,
        )

    async def ingest(self, sources: list[SourceConfig] | None = None, status: str = "ok") -> None:
        with Manifest.open(self.state) as manifest:
            async with self.ingester(Planner(sources or self.sources, manifest)) as ingester:
                assert (await ingester.run(IngestOptions())).status == status

    def services(self) -> Services:
        world = self
        inner = self.index.store()

        class Store(type(inner)):  # type: ignore[misc]
            async def search(self, q: StoreQuery) -> list[Candidate]:
                if world.store_error is not None:
                    raise world.store_error
                return await super().search(q)

        store = Store(inner.client, inner.collection)
        retriever = Retriever(
            settings=self.settings,
            store=store,
            embedder=self.embedder,
            reranker=IdentityReranker(),
            bm25=Bm25Encoder(avgdl=1.0, k1=1.2, b=0.75),
            tokens=TOKENS,
            index_version=ManifestVersion(self.state),
            doc_text=ManifestText(self.state),
            cache=DictCache(),
        )
        return Services(self.settings, self.sources, retriever, store)

    def server(self, **kwargs: Any) -> Any:
        async def probe(settings: Settings) -> list[tuple[str, str, str]]:
            return self.states

        return build_server(self.services(), probe=probe, **kwargs)


@pytest.fixture
async def world(tmp_path: Path) -> World:
    w = World(tmp_path)
    w.source("repo", {"src/app.py": APP, "docs/guide.md": "# Guide\n\n## Users\n\nFind users.\n"})
    w.source("notes", {"docs/guide.md": "# Other guide\n\nNot the same.\n"})
    await w.ingest()
    return w


def text_of(result: Any) -> str:
    """The text block of a tool result."""
    (block,) = result.content
    assert isinstance(block, TextContent)
    return block.text


async def call(server: Any, tool: str, **arguments: Any) -> Any:
    async with Client(server) as client:
        return await client.call_tool(tool, arguments)


async def test_the_four_tools_and_reindex_only_when_allowed(world: World) -> None:
    async with Client(world.server()) as client:
        names = {t.name for t in (await client.list_tools()).tools}
    assert names == {"search", "get_chunk", "get_document", "list_sources"}
    async with Client(world.server(allow_reindex=True)) as client:
        listed = (await client.list_tools()).tools
    assert {t.name for t in listed} == names | {"reindex"}
    search = next(t for t in listed if t.name == "search")
    assert set(search.input_schema["properties"]) == {
        "query", "top_k", "filters", "mode", "rerank", "max_chars",
    }  # fmt: skip
    assert search.input_schema["required"] == ["query"]
    assert search.output_schema is not None
    assert set(search.output_schema["properties"]) == set(SearchResponse.model_fields)
    assert search.description is not None and search.description.startswith("Hybrid (BM25")


async def test_search_returns_the_text_and_the_structured_response(world: World) -> None:
    result = await call(world.server(), "search", query="UserStore", rerank=False)
    assert not result.is_error
    response = SearchResponse.model_validate(result.structured_content)
    assert response.hits[0].path == "src/app.py"
    assert result.content[0].text == format_response(response, SearchFilters())
    assert result.content[0].text.startswith("[1] src/app.py:L1-3 · code/python · ")


async def test_search_takes_filters_and_reports_no_results(world: World) -> None:
    result = await call(
        world.server(), "search", query="UserStore", filters={"source_id": ["nobody"]}
    )
    assert result.content[0].text.startswith("No results. Filters: source_id=nobody\n\n(mode=")
    result = await call(world.server(), "search", query="guide", filters={"source_id": ["notes"]})
    response = SearchResponse.model_validate(result.structured_content)
    assert response.hits and {h.source_id for h in response.hits} == {"notes"}


async def test_search_uses_the_configured_defaults(tmp_path: Path) -> None:
    w = World(tmp_path)
    w.settings = Settings.model_validate(
        {
            "data_dir": str(tmp_path / "data"),
            "models": {"embed_dim": 8},
            "retrieval": {"default_top_k": 1, "default_max_chars": 700},
        }
    )
    w.source("repo", {"a.py": APP, "b.md": "# B\n\nuser\n", "c.md": "# C\n\nuser id\n"})
    await w.ingest()
    async with Client(w.server()) as client:
        tool = next(t for t in (await client.list_tools()).tools if t.name == "search")
        result = await client.call_tool("search", {"query": "user"})
    assert tool.input_schema["properties"]["top_k"]["default"] == 1
    assert tool.input_schema["properties"]["max_chars"]["default"] == 700
    assert len(result.structured_content["hits"]) == 1


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"query": "   "}, "the query is empty"),
        ({"query": "q", "top_k": 0}, "top_k"),
        ({"query": "q", "mode": "fuzzy"}, "mode"),
        ({"query": "x" * 2001}, "query"),
    ],
)
async def test_bad_search_arguments_are_tool_errors(
    world: World, arguments: dict[str, Any], message: str
) -> None:
    result = await call(world.server(), "search", **arguments)
    assert result.is_error and message in result.content[0].text


async def test_service_failures_are_short_tool_errors(world: World) -> None:
    world.embedder.down = True
    result = await call(world.server(), "search", query="UserStore", mode="dense")
    assert result.is_error
    assert "model server at http://127.0.0.1:8081: refused" in result.content[0].text
    result = await call(world.server(), "search", query="UserStore")  # hybrid degrades
    assert not result.is_error
    assert "⚠ embedder unavailable — BM25 only" in result.content[0].text
    world.embedder.down = False
    world.store_error = StoreError("Qdrant at http://127.0.0.1:6333: connection refused")
    result = await call(world.server(), "search", query="UserStore")
    assert result.is_error and "Qdrant at http://127.0.0.1:6333" in result.content[0].text
    assert "Traceback" not in result.content[0].text


async def test_an_unexpected_failure_shows_no_stack_trace(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def boom(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("internal detail at /secret/path")

    services = world.services()
    monkeypatch.setattr(services.retriever, "search", boom)
    result = await call(build_server(services), "search", query="UserStore")
    assert result.is_error
    assert "Traceback" not in result.content[0].text
    assert "/secret/path" not in result.content[0].text


async def test_get_chunk_with_neighbours(world: World) -> None:
    w = World(world.tmp / "big")
    rows = "\n\n".join(f"## Part {i}\n\n" + " ".join(["word"] * 300) for i in range(6))
    w.source("repo", {"long.md": "# Long\n\n" + rows + "\n"})
    await w.ingest()
    points, _ = await w.index.client.scroll("kb", limit=100, with_payload=True)
    by_index = {p.payload["chunk_index"]: str(p.id) for p in points if p.payload}
    assert len(by_index) >= 4
    wanted = by_index[2]
    result = await call(w.server(), "get_chunk", chunk_id=wanted, neighbors=1)
    chunks = tools.ChunkResult.model_validate(result.structured_content).chunks
    center = next(c for c in chunks if c.chunk_id == wanted)
    assert [c.chunk_index for c in chunks] == [
        center.chunk_index - 1, center.chunk_index, center.chunk_index + 1,
    ]  # fmt: skip
    assert result.content[0].text.count("\n---\n") == 2
    assert " · requested\n" in result.content[0].text
    alone = await call(w.server(), "get_chunk", chunk_id=wanted)
    assert len(alone.structured_content["chunks"]) == 1
    first = await call(w.server(), "get_chunk", chunk_id=chunks[0].chunk_id, neighbors=3)
    assert first.structured_content["chunks"][0]["chunk_index"] == 0  # stops at the start


async def test_get_chunk_errors(world: World) -> None:
    result = await call(world.server(), "get_chunk", chunk_id="nope")
    assert result.is_error and "no chunk nope" in result.content[0].text
    result = await call(world.server(), "get_chunk", chunk_id="nope", neighbors=4)
    assert result.is_error and "neighbors" in result.content[0].text


async def test_get_document_by_path_id_and_lines(world: World) -> None:
    server = world.server()
    result = await call(server, "get_document", path="src/app.py")
    page = tools.DocumentPage.model_validate(result.structured_content)
    assert (page.source_id, page.start_line, page.end_line, page.total_lines) == ("repo", 1, 4, 4)
    assert page.text == APP and not page.truncated
    assert result.content[0].text == f"repo/src/app.py:L1-4 of 4 lines\n{APP}"
    by_id = await call(server, "get_document", doc_id=page.doc_id, start_line=2, end_line=2)
    assert by_id.structured_content["text"] == "    def get_user_by_id(self, user_id):"
    (world.sources[0].path / "src/app.py").unlink()  # only doc_text is read, never the disk
    again = await call(server, "get_document", path="./src/app.py")
    assert again.structured_content["text"] == APP


async def test_an_ambiguous_path_lists_its_sources(world: World) -> None:
    result = await call(world.server(), "get_document", path="docs/guide.md")
    assert result.is_error
    assert "docs/guide.md is in several sources (notes, repo); give source_id" in (
        result.content[0].text
    )
    result = await call(world.server(), "get_document", path="docs/guide.md", source_id="notes")
    assert result.structured_content["text"].startswith("# Other guide")


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({}, "give doc_id, or path"),
        ({"doc_id": "x", "path": "a"}, "give doc_id, or path"),
        ({"path": "missing.py"}, "no document missing.py"),
        ({"path": "src/app.py", "source_id": "notes"}, "no document notes/src/app.py"),
        ({"path": "../etc/passwd"}, "not a relative path inside a source"),
        ({"path": "src/app.py", "start_line": 9}, "start_line 9 is past line 4"),
        ({"path": "src/app.py", "start_line": 0}, "start_line"),
    ],
)
async def test_get_document_errors(world: World, arguments: dict[str, Any], message: str) -> None:
    result = await call(world.server(), "get_document", **arguments)
    assert result.is_error and message in result.content[0].text


@pytest.mark.parametrize(
    ("start_line", "end_line", "message"),
    [
        (0, None, "start_line must be >= 1, got 0"),
        (-2, None, "start_line must be >= 1, got -2"),
        (None, 0, "end_line must be >= 1, got 0"),
        (1, -1, "end_line must be >= 1, got -1"),
    ],
)
async def test_get_document_refuses_line_numbers_below_one_without_the_tool_schema(
    world: World, start_line: int | None, end_line: int | None, message: str
) -> None:
    """The tool schema refuses them first; a direct call must not read 0 as "not given"."""
    with Manifest.read_only(world.state) as manifest, pytest.raises(ValueError, match=message):
        tools.get_document(manifest, path="src/app.py", start_line=start_line, end_line=end_line)


async def test_get_document_returns_at_most_2000_lines(tmp_path: Path) -> None:
    w = World(tmp_path)
    w.source("repo", {"big.txt": "\n".join(f"line {i}" for i in range(1, 4501))})
    await w.ingest()
    server = w.server()
    first = (await call(server, "get_document", path="big.txt")).structured_content
    assert (first["start_line"], first["end_line"], first["truncated"]) == (1, 2000, True)
    assert first["next_start_line"] == 2001 and first["text"].endswith("line 2000")
    last = (await call(server, "get_document", path="big.txt", start_line=4001)).structured_content
    assert (last["end_line"], last["truncated"], last["next_start_line"]) == (4500, False, None)
    part = await call(server, "get_document", path="big.txt", start_line=10, end_line=12)
    assert part.structured_content["text"] == "line 10\nline 11\nline 12"
    tail = await call(server, "get_document", path="big.txt", start_line=4499, end_line=9999)
    assert (tail.structured_content["end_line"], tail.structured_content["truncated"]) == (
        4500,
        False,
    )


async def test_list_sources(world: World) -> None:
    removed = world.source("old", {"x.md": "# X\n\nold text\n"})
    (world.sources[0].path / "broken.pdf").write_bytes(b"%PDF-1.4 not really")
    await world.ingest(status="partial")
    world.sources.remove(removed)  # no longer in sources.yaml
    result = await call(world.server(), "list_sources")
    info = tools.SourcesInfo.model_validate(result.structured_content)
    by_id = {s.id: s for s in info.sources}
    assert list(by_id) == ["repo", "notes", "old"]
    assert (by_id["repo"].documents_ok, by_id["repo"].configured) == (2, True)
    assert (by_id["repo"].documents_error, by_id["notes"].documents_error) == (1, 0)
    assert (by_id["old"].kind, by_id["old"].configured) == (None, False)
    assert by_id["repo"].chunks >= 2 and by_id["repo"].last_indexed_at is not None
    assert (info.index_version, info.collection) == (2, "kb_v1")
    assert [s.name for s in info.services] == ["qdrant", "redis"]
    assert info.last_job is not None and info.last_job.status == "partial"
    assert result.content[0].text.startswith("index v2 · collection kb_v1\nsources:\n")


async def test_reindex_returns_the_job_id_and_runs_one_job_at_a_time(world: World) -> None:
    reindexer = tools.Reindexer(world.state, world.sources, world.ingester)
    server = world.server(allow_reindex=True, reindexer=reindexer)
    (world.sources[0].path / "src/new.py").write_text("def added(): pass\n")
    world.embedder.gate = asyncio.Event()  # the job waits in embedding
    async with Client(server) as client:
        started = await client.call_tool("reindex", {"source_id": "repo"})
        job_id = started.structured_content["job_id"]
        assert text_of(started) == f"reindex started: job {job_id}"
        with Manifest.read_only(world.state) as manifest:
            job = manifest.last_job()
        assert job is not None and (job.job_id, job.status, job.source_id) == (
            job_id, "running", "repo",
        )  # fmt: skip
        busy = await client.call_tool("reindex", {})
        assert busy.is_error and "a reindex job is already running" in text_of(busy)
        world.embedder.gate.set()
        assert reindexer._task is not None
        await reindexer._task
    with Manifest.read_only(world.state) as manifest:
        job = manifest.last_job()
        paths = [r.path for r in manifest.documents()]
    assert job is not None and (job.job_id, job.status) == (job_id, "ok")
    assert "src/new.py" in paths


async def test_reindex_errors(world: World) -> None:
    reindexer = tools.Reindexer(world.state, world.sources, world.ingester)
    server = world.server(allow_reindex=True, reindexer=reindexer)
    result = await call(server, "reindex", source_id="nope")
    assert result.is_error and "unknown source 'nope'" in result.content[0].text
    result = await call(server, "reindex", path="relative/dir")
    assert result.is_error and "a relative path needs source_id" in result.content[0].text
    with ingest_lock(world.tmp / "data" / "run" / "ingest.lock"):  # `rag ingest` is running
        result = await call(server, "reindex")
    assert result.is_error and "another ingest is running" in result.content[0].text
    result = await call(server, "reindex", source_id="repo", path="src")  # free again
    assert not result.is_error


# --- rag search / rag serve --------------------------------------------------------------

runner = CliRunner()


@pytest.fixture
def cli_world(world: World, monkeypatch: pytest.MonkeyPatch) -> World:
    (world.tmp / "rag.yaml").write_text(f"data_dir: {world.tmp / 'data'}\n")
    monkeypatch.setenv("RAG_CONFIG", str(world.tmp / "rag.yaml"))
    monkeypatch.setenv("RAG__MODELS__EMBED_DIM", "8")
    calls: list[bool] = []
    services = world.services()
    original = services.retriever.search

    async def spy(request: Any, *, use_cache: bool = True) -> SearchResponse:
        calls.append(use_cache)
        return await original(request, use_cache=use_cache)

    monkeypatch.setattr(services.retriever, "search", spy)

    @asynccontextmanager
    async def searcher(settings: Settings) -> AsyncIterator[Services]:
        yield services

    monkeypatch.setattr(cli, "_searcher", searcher)
    world.cli_calls = calls  # type: ignore[attr-defined]
    return world


def test_rag_search_prints_the_tool_text(cli_world: World) -> None:
    result = runner.invoke(cli.app, ["search", "UserStore", "--no-rerank"])
    assert result.exit_code == 0, result.output
    lines = result.stdout.rstrip("\n").splitlines()
    assert lines[0].startswith("[1] src/app.py:L1-3 · code/python · ")
    assert lines[-1].startswith("(mode=hybrid · index v1 · ")
    assert cli_world.cli_calls == [True]  # type: ignore[attr-defined]


def test_rag_search_json_and_no_cache(cli_world: World) -> None:
    result = runner.invoke(
        cli.app,
        ["search", "guide", "--json", "--no-cache", "--mode", "bm25", "--doc-type", "markdown",
         "--source", "notes", "--top-k", "3"],
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    response = SearchResponse.model_validate_json(result.stdout)
    assert response.mode == "bm25" and response.hits
    assert {(h.doc_type, h.source_id) for h in response.hits} == {("markdown", "notes")}
    assert cli_world.cli_calls == [False]  # type: ignore[attr-defined]


def test_rag_search_rejects_a_bad_filter_and_reports_errors(cli_world: World) -> None:
    result = runner.invoke(cli.app, ["search", "user", "--doc-type", "video"])
    assert result.exit_code == 2 and "doc_type" in result.output
    result = runner.invoke(cli.app, ["search", "   "])
    assert result.exit_code == 1 and "the query is empty" in result.stderr
    cli_world.embedder.down = True
    result = runner.invoke(cli.app, ["search", "user", "--mode", "dense"])
    assert result.exit_code == 1 and "model server" in result.stderr


def test_rag_serve_refuses_a_remote_address(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "src"
    root.mkdir()
    (tmp_path / "rag.yaml").write_text(
        f"data_dir: {tmp_path / 'data'}\nmcp:\n  host: 0.0.0.0\n  port: 18765\n"
    )
    (tmp_path / "sources.yaml").write_text(
        f"sources:\n  - id: s\n    kind: files\n    path: {root}\n"
    )
    monkeypatch.setenv("RAG_CONFIG", str(tmp_path / "rag.yaml"))
    monkeypatch.setenv("RAG_SOURCES", str(tmp_path / "sources.yaml"))
    started: list[bool] = []

    async def fake_open(settings: Settings, sources: list[SourceConfig]) -> Any:
        started.append(True)
        raise asyncio.CancelledError

    from rag.mcp_server import server as server_module

    monkeypatch.setattr(server_module, "open_services", fake_open)
    result = runner.invoke(cli.app, ["serve"])
    assert result.exit_code == 1
    assert "binds only to 127.0.0.1; pass --allow-remote" in result.stderr
    assert started == []  # refused before anything was opened
