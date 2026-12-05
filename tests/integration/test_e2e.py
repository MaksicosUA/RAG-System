"""The whole system on the configured sources (`make up`, A§1, T-202): `rag ingest` of this repo
and the shared memory into a separate alias, `rag serve`, then the MCP client finds code, a
document and a memory record. The project's index and Redis keyspace are not touched."""

import asyncio
import os
import socket
import subprocess
import sys
import time
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
import redis
from mcp import Client
from typer.testing import CliRunner

from rag.cli import app
from rag.core.config import load_settings, load_sources
from rag.ingest.manifest import Manifest
from rag.mcp_server import tools

pytestmark = pytest.mark.integration

RAG = Path(sys.executable).parent / "rag"
TEST_REDIS = "redis://127.0.0.1:6380/15"  # an L2 key names the index version, not the collection
MEMORY = "agent-memory"
WIDE = {"top_k": 10, "max_chars": 50000}  # the default budget may cut hits before the third


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def system(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[str, Path]]:
    sources = {s.id for s in load_sources()}
    if not {"rag-system", MEMORY} <= sources:
        pytest.skip(f"config/sources.yaml has {sorted(sources)}, not rag-system and {MEMORY}")
    tmp = tmp_path_factory.mktemp("e2e")
    real = load_settings()
    alias = f"test_e2e_{uuid.uuid4().hex[:8]}"
    data = tmp / "data"
    data.mkdir()
    for name in ("models", "cache"):
        (data / name).symlink_to(real.data_dir / name)
    (tmp / "rag.yaml").write_text(
        f"data_dir: {data}\nqdrant:\n  alias: {alias}\n  collection_prefix: {alias}_v\n"
        f"redis:\n  url: {TEST_REDIS}\n"
    )
    env = {**os.environ, "RAG_CONFIG": str(tmp / "rag.yaml")}
    env.pop("RAG_SOURCES", None)  # the configured sources, not a test's
    port = _free_port()
    proc: subprocess.Popen[bytes] | None = None
    try:
        with pytest.MonkeyPatch.context() as mp:
            mp.setenv("RAG_CONFIG", env["RAG_CONFIG"])
            mp.delenv("RAG_SOURCES", raising=False)
            result = CliRunner().invoke(app, ["ingest"])
        assert result.exit_code in (0, 3), result.output  # 3: some document failed to load
        log = tmp / "serve.log"
        proc = subprocess.Popen(
            [str(RAG), "serve"],
            env={**env, "RAG__MCP__PORT": str(port)},
            stdout=log.open("wb"),
            stderr=subprocess.STDOUT,
        )
        deadline = time.monotonic() + 60
        while not _listening(port):
            if proc.poll() is not None or time.monotonic() > deadline:
                pytest.fail(f"rag serve did not start: {log.read_text()[-2000:]}")
            time.sleep(0.2)
        yield f"http://127.0.0.1:{port}/mcp", data / "state.db"
    finally:
        if proc is not None:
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


def _listening(port: int) -> bool:
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", port)) == 0


async def _calls(url: str, *calls: tuple[str, dict[str, Any]]) -> list[Any]:
    async with Client(url) as client:
        return [await client.call_tool(name, arguments) for name, arguments in calls]


def _top(result: Any, n: int = 3) -> list[tuple[str, str]]:
    assert not result.is_error, result.content
    return [(h["source_id"], h["path"]) for h in result.structured_content["hits"][:n]]


def test_mcp_search_finds_code_a_document_and_a_memory_record(system: tuple[str, Path]) -> None:
    url, _ = system
    code, document, memory, sources = asyncio.run(
        _calls(
            url,
            ("search", {"query": "BearerGuard compare_digest", **WIDE}),
            ("search", {"query": "Коли MVP вважається готовим?", **WIDE}),
            ("search", {"query": "чому ключ L3 кешу рахується за хешем пасажу", **WIDE}),
            ("list_sources", {}),
        )
    )
    assert ("rag-system", "src/rag/mcp_server/server.py") in _top(code)
    assert ("rag-system", "docs/ARCHITECTURE.md") in _top(document)
    assert (MEMORY, "decisions/ADR-007-cache-keys-follow-what-results-depend-on.md") in _top(memory)
    info = tools.SourcesInfo.model_validate(sources.structured_content)
    counts = {s.id: s.documents_ok for s in info.sources if s.configured}
    assert counts["rag-system"] > 50 and counts[MEMORY] > 10, counts
    assert [s.state for s in info.services] == ["ok"] * len(info.services)


def test_every_kind_of_source_is_indexed(system: tuple[str, Path]) -> None:
    """MVP 1: code, Markdown/HTML, PDF/DOCX and the agents' memory."""
    _, state = system
    with Manifest.read_only(state) as manifest:
        kinds = {row.doc_type for row in manifest.documents() if row.status == "ok"}
    assert {"code", "markdown", "html", "pdf", "docx", "memory"} <= kinds, kinds
