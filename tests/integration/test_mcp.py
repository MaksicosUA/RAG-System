"""The MCP server end to end (`make up`): the fixture corpus is ingested into its own alias, then
a real `rag serve` process is searched through the MCP SDK client over streamable HTTP."""

import asyncio
import os
import shutil
import socket
import subprocess
import sys
import time
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import pytest
import redis
from mcp import Client
from mcp.client.streamable_http import streamable_http_client
from mcp.shared._httpx_utils import create_mcp_http_client
from mcp_types import TextContent
from typer.testing import CliRunner

from rag.cli import app
from rag.core.api import SearchResponse
from rag.core.config import load_settings
from rag.mcp_server import tools

pytestmark = pytest.mark.integration

CORPUS = Path(__file__).parents[1] / "fixtures" / "corpus"
RAG = Path(sys.executable).parent / "rag"
TOKEN = "integration-token"
TEST_REDIS = "redis://127.0.0.1:6380/15"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@dataclass(frozen=True)
class Served:
    url: str
    secured_url: str  # a second server that wants `Authorization: Bearer TOKEN`


def _start(env: dict[str, str], port: int, log: Path) -> subprocess.Popen[bytes]:
    proc = subprocess.Popen(
        [str(RAG), "serve"],
        env={**env, "RAG__MCP__PORT": str(port)},
        stdout=log.open("wb"),
        stderr=subprocess.STDOUT,
    )
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            pytest.fail(f"rag serve exited: {log.read_text()[-2000:]}")
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                return proc
        time.sleep(0.2)
    proc.kill()
    pytest.fail(f"rag serve did not listen on {port}: {log.read_text()[-2000:]}")


@pytest.fixture(scope="module")
def served(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Served]:
    tmp = tmp_path_factory.mktemp("mcp")
    real = load_settings()
    alias = f"test_mcp_{uuid.uuid4().hex[:8]}"
    data = tmp / "data"
    data.mkdir()
    for name in ("models", "cache"):
        (data / name).symlink_to(real.data_dir / name)
    root = tmp / "corpus"
    shutil.copytree(CORPUS, root)
    # Redis DB 15, not 0: an L2 key names the index version, not the collection, so answers of
    # this test index must not reach the real index's keyspace.
    (tmp / "rag.yaml").write_text(
        f"data_dir: {data}\nqdrant:\n  alias: {alias}\n  collection_prefix: {alias}_v\n"
        f"redis:\n  url: {TEST_REDIS}\n"
    )
    (tmp / "sources.yaml").write_text(
        "sources:\n"
        f"  - id: repo\n    kind: repo\n    path: {root / 'repo'}\n"
        f"  - id: docs\n    kind: files\n    path: {root / 'docs'}\n"
        f"  - id: memory\n    kind: memory\n    path: {root / 'memory'}\n"
    )
    env = {
        **os.environ,
        "RAG_CONFIG": str(tmp / "rag.yaml"),
        "RAG_SOURCES": str(tmp / "sources.yaml"),
    }
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("RAG_CONFIG", env["RAG_CONFIG"])
        mp.setenv("RAG_SOURCES", env["RAG_SOURCES"])
        result = CliRunner().invoke(app, ["ingest"])
        assert result.exit_code == 0, result.output
    plain, secured = _free_port(), _free_port()
    servers = [
        _start(env, plain, tmp / "serve.log"),
        _start({**env, "RAG_MCP_TOKEN": TOKEN}, secured, tmp / "serve-secured.log"),
    ]
    try:
        yield Served(f"http://127.0.0.1:{plain}/mcp", f"http://127.0.0.1:{secured}/mcp")
    finally:
        for proc in servers:
            proc.terminate()
            proc.wait(timeout=30)
        url = real.qdrant.url.rstrip("/")
        httpx.post(f"{url}/collections/aliases", json={
            "actions": [{"delete_alias": {"alias_name": alias}}]
        }, timeout=10)  # fmt: skip
        for c in httpx.get(f"{url}/collections", timeout=10).json()["result"]["collections"]:
            if c["name"].startswith(alias):
                httpx.delete(f"{url}/collections/{c['name']}", timeout=10)
        test_db = redis.Redis.from_url(TEST_REDIS)
        test_db.flushdb()
        test_db.close()


def _text(result: Any) -> str:
    (block,) = result.content
    assert isinstance(block, TextContent)
    return block.text


async def _calls(server: Any, *calls: tuple[str, dict[str, Any]]) -> list[Any]:
    async with Client(server) as client:
        return [await client.call_tool(name, arguments) for name, arguments in calls]


def test_search_through_the_mcp_client_finds_the_file_first(served: Served) -> None:
    (result,) = asyncio.run(_calls(served.url, ("search", {"query": "UserStore"})))
    assert not result.is_error, _text(result)
    response = SearchResponse.model_validate(result.structured_content)
    assert response.hits[0].path == "src/app.py"
    assert response.reranked and response.degraded == []
    assert _text(result).startswith("[1] src/app.py:L")
    assert "(mode=hybrid · reranked · index v1 · " in _text(result)


def test_chunk_document_and_sources_through_the_mcp_client(served: Served) -> None:
    (found,) = asyncio.run(_calls(served.url, ("search", {"query": "UserStore"})))
    chunk_id = found.structured_content["hits"][0]["chunk_ids"][0]
    chunk, document, sources = asyncio.run(
        _calls(
            served.url,
            ("get_chunk", {"chunk_id": chunk_id, "neighbors": 1}),
            ("get_document", {"path": "src/app.py", "source_id": "repo"}),
            ("list_sources", {}),
        )
    )
    chunks = tools.ChunkResult.model_validate(chunk.structured_content).chunks
    assert any(c.chunk_id == chunk_id for c in chunks)
    page = tools.DocumentPage.model_validate(document.structured_content)
    assert page.text.startswith('"""Tiny app used as an ingest fixture."""')
    info = tools.SourcesInfo.model_validate(sources.structured_content)
    counts = {s.id: s.documents_ok for s in info.sources}
    assert counts == {"repo": 4, "docs": 4, "memory": 1}
    assert info.index_version == 1


def test_a_server_with_a_token_refuses_requests_without_it(served: Served) -> None:
    response = httpx.post(served.secured_url, json={"jsonrpc": "2.0", "id": 1, "method": "ping"})
    assert response.status_code == 401
    secured = streamable_http_client(
        served.secured_url,
        http_client=create_mcp_http_client(headers={"Authorization": f"Bearer {TOKEN}"}),
    )
    (result,) = asyncio.run(_calls(secured, ("search", {"query": "UserStore", "top_k": 1})))
    assert result.structured_content["hits"][0]["path"] == "src/app.py"
