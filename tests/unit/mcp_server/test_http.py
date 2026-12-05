"""TS§11.3 over HTTP: bind address, bearer token, the streamable HTTP app; light imports."""

import subprocess
import sys
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
import pytest

from rag.core.config import Settings
from rag.core.errors import ConfigError
from rag.core.fakes import (
    DictCache,
    HashEmbedder,
    IdentityReranker,
    MemoryVectorStore,
    WhitespaceTokenCounter,
)
from rag.mcp_server.server import build_server, check_bind, http_app, serve
from rag.mcp_server.wiring import Services
from rag.retrieval import Retriever
from rag.sparse.encoder import Bm25Encoder

INITIALIZE = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {
        "protocolVersion": "2025-06-18",
        "capabilities": {},
        "clientInfo": {"name": "test", "version": "0"},
    },
}
HEADERS = {"accept": "application/json, text/event-stream", "content-type": "application/json"}


async def _server(tmp_path: Path) -> Any:
    settings = Settings.model_validate({"data_dir": str(tmp_path), "models": {"embed_dim": 8}})
    store = await MemoryVectorStore.create(dim=8)
    retriever = Retriever(
        settings=settings,
        store=store,
        embedder=HashEmbedder(8),
        reranker=IdentityReranker(),
        bm25=Bm25Encoder(avgdl=1.0, k1=1.2, b=0.75),
        tokens=WhitespaceTokenCounter(),
        index_version=lambda: 0,
        cache=DictCache(),
    )
    return settings, build_server(Services(settings, [], retriever, store))


@asynccontextmanager
async def _client(app: Any, inner: Any) -> AsyncIterator[Callable[..., Awaitable[httpx.Response]]]:
    """POST `initialize` through `app`; `inner` is the SDK app whose lifespan runs once."""
    transport = httpx.ASGITransport(app=app)
    async with (
        inner.router.lifespan_context(inner),
        httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8765") as client,
    ):

        async def post(**headers: str) -> httpx.Response:
            return await client.post("/mcp", json=INITIALIZE, headers={**HEADERS, **headers})

        yield post


async def test_without_a_token_the_server_answers(tmp_path: Path) -> None:
    settings, server = await _server(tmp_path)
    app = http_app(server, settings, None)
    async with _client(app, app) as post:
        response = await post()
    assert response.status_code == 200
    assert response.json()["result"]["serverInfo"]["name"] == "rag"


async def test_with_a_token_every_request_needs_it(tmp_path: Path) -> None:
    settings, server = await _server(tmp_path)
    app = http_app(server, settings, "s3cret")
    inner = app._app  # type: ignore[attr-defined]  # behind the guard
    async with _client(app, inner) as post:
        for headers in ({}, {"authorization": "Bearer wrong"}, {"authorization": "s3cret"},
                        {"authorization": "bearer s3cret"}):  # fmt: skip
            response = await post(**headers)
            assert response.status_code == 401, headers
            assert response.json() == {"error": "unauthorized"}
            assert response.headers["www-authenticate"] == "Bearer"
        response = await post(authorization="Bearer s3cret")
    assert response.status_code == 200


async def test_a_foreign_host_header_is_refused(tmp_path: Path) -> None:
    """DNS rebinding protection of the SDK, on for a local bind."""
    settings, server = await _server(tmp_path)
    app = http_app(server, settings, None)
    async with _client(app, app) as post:
        response = await post(host="evil.example:8765")
    assert response.status_code in (403, 421)


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "::1"])
def test_local_addresses_need_no_flag(host: str) -> None:
    check_bind(host, allow_remote=False)


@pytest.mark.parametrize("host", ["0.0.0.0", "192.168.1.5", "example.org"])
def test_other_addresses_need_allow_remote(host: str) -> None:
    with pytest.raises(ConfigError, match="pass --allow-remote"):
        check_bind(host, allow_remote=False)
    check_bind(host, allow_remote=True)


async def test_serve_refuses_before_opening_anything(tmp_path: Path) -> None:
    settings = Settings.model_validate({"data_dir": str(tmp_path), "mcp": {"host": "0.0.0.0"}})
    with pytest.raises(ConfigError, match=r"binds only to 127\.0\.0\.1"):
        await serve(settings, [], allow_remote=False)


@pytest.mark.parametrize(
    ("module", "absent"),
    [("rag.mcp_server", "mcp"), ("rag.mcp_server.server", "torch"), ("rag.cli", "mcp")],
)
def test_imports_stay_light(module: str, absent: str) -> None:
    code = f"import sys, {module}; sys.exit(1 if {absent!r} in sys.modules else 0)"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr or f"{module} imported {absent}"
