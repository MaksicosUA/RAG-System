"""TS§11.3 over HTTP: bind address, bearer token, the streamable HTTP app; light imports."""

import subprocess
import sys
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import anyio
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
from rag.mcp_server.server import StreamCloser, build_server, check_bind, http_app, serve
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


SSE_START = {
    "type": "http.response.start",
    "status": 200,
    "headers": [(b"content-type", b"text/event-stream")],
}
JSON_START = {
    "type": "http.response.start",
    "status": 200,
    "headers": [(b"content-type", b"application/json")],
}


async def _stream_forever(scope: Any, receive: Any, send: Any) -> None:
    """Like a `subscriptions/listen` response: an event, then pings until the client leaves."""
    await send(SSE_START)
    await send({"type": "http.response.body", "body": b"event: 1\r\n\r\n", "more_body": True})
    while True:
        await anyio.sleep(0.01)
        await send({"type": "http.response.body", "body": b": ping\r\n\r\n", "more_body": True})


async def _call(app: Any, sent: list[dict[str, Any]], pinged: anyio.Event | None = None) -> None:
    """Run `app` for one request; `pinged` is set once a ping has gone out."""

    async def receive() -> dict[str, Any]:
        await anyio.sleep_forever()
        raise AssertionError  # pragma: no cover

    async def send(message: dict[str, Any]) -> None:
        sent.append(message)
        if pinged is not None and message.get("body") == b": ping\r\n\r\n":
            pinged.set()

    await app({"type": "http"}, receive, send)


async def test_close_ends_an_open_event_stream_with_a_complete_response() -> None:
    closer = StreamCloser(_stream_forever)
    sent: list[dict[str, Any]] = []
    pinged = anyio.Event()
    with anyio.fail_after(5):
        async with anyio.create_task_group() as tg:
            tg.start_soon(_call, closer, sent, pinged)
            await pinged.wait()
            closer.close()
    assert sent[0] == SSE_START
    assert sent[-1] == {"type": "http.response.body", "body": b"", "more_body": False}


async def test_a_stream_that_starts_after_close_ends_at_once() -> None:
    closer = StreamCloser(_stream_forever)
    closer.close()
    sent: list[dict[str, Any]] = []
    with anyio.fail_after(5):
        await _call(closer, sent)
    assert sent[0] == SSE_START
    assert sent[-1] == {"type": "http.response.body", "body": b"", "more_body": False}
    assert len(sent) == 3  # the first event, then the end


async def test_close_lets_a_plain_response_finish() -> None:
    """A search answer is never cut, even when close() comes between its start and its body."""
    started, release = anyio.Event(), anyio.Event()

    async def search(scope: Any, receive: Any, send: Any) -> None:
        await send(JSON_START)
        started.set()
        await release.wait()
        await send({"type": "http.response.body", "body": b"{}"})

    closer = StreamCloser(search)
    sent: list[dict[str, Any]] = []
    with anyio.fail_after(5):
        async with anyio.create_task_group() as tg:
            tg.start_soon(_call, closer, sent)
            await started.wait()
            closer.close()
            await anyio.sleep(0.05)
            release.set()
    assert sent == [JSON_START, {"type": "http.response.body", "body": b"{}"}]


async def test_a_stream_the_app_has_finished_gets_nothing_more() -> None:
    finished = anyio.Event()

    async def short_stream(scope: Any, receive: Any, send: Any) -> None:
        await send(SSE_START)
        await send({"type": "http.response.body", "body": b"event: 1\r\n\r\n"})
        finished.set()
        await anyio.sleep_forever()  # cleanup that close() cuts

    closer = StreamCloser(short_stream)
    sent: list[dict[str, Any]] = []
    with anyio.fail_after(5):
        async with anyio.create_task_group() as tg:
            tg.start_soon(_call, closer, sent)
            await finished.wait()
            closer.close()
    assert sent == [SSE_START, {"type": "http.response.body", "body": b"event: 1\r\n\r\n"}]


async def test_a_stream_the_client_left_gets_nothing_more() -> None:
    """The SDK ends a listen stream itself when the client disconnects; that is not a cut."""

    async def left(scope: Any, receive: Any, send: Any) -> None:
        await send(SSE_START)
        await send({"type": "http.response.body", "body": b": ping\r\n\r\n", "more_body": True})

    sent: list[dict[str, Any]] = []
    await _call(StreamCloser(left), sent)
    assert len(sent) == 2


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


# --- the REST API next to MCP (ADR-014) ----------------------------------------------------

API_TOKEN = "api-token-0123456789"


async def _api(tmp_path: Path) -> Any:
    from rag.api.app import ApiContext, build_api
    from rag.api.db import ApiDb

    settings = Settings.model_validate({"data_dir": str(tmp_path)})

    async def probe(settings: Settings) -> list[tuple[str, str, str]]:
        return []

    return build_api(ApiContext(settings, [], ApiDb.open(tmp_path / "api.db"), API_TOKEN, probe))


async def test_api_and_mcp_share_the_port_each_with_its_own_token(tmp_path: Path) -> None:
    settings, server = await _server(tmp_path)
    app = http_app(server, settings, "mcp-s3cret", await _api(tmp_path))
    inner = app._default._app  # type: ignore[attr-defined]  # dispatcher → guard → SDK app
    async with _client(app, inner) as post:
        assert (await post(authorization="Bearer mcp-s3cret")).status_code == 200
        assert (await post(authorization=f"Bearer {API_TOKEN}")).status_code == 401
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8765") as client:
        ok = await client.get("/api/sources", headers={"authorization": f"Bearer {API_TOKEN}"})
        mcp_token = await client.get("/api/sources", headers={"authorization": "Bearer mcp-s3cret"})
        assert (ok.status_code, mcp_token.status_code) == (200, 401)
        assert mcp_token.json()["error"]["code"] == "unauthorized"  # the API's own format
        # Only /api and below go to the API; a path that merely starts alike goes to MCP.
        other = await client.get("/apix", headers={"authorization": "Bearer mcp-s3cret"})
        assert other.status_code == 404 and "error" not in other.text[:20]


async def test_the_api_keeps_its_house_while_it_serves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio

    from rag.api import tracking
    from rag.api.callbacks import SECRET_ENV, Courier
    from rag.mcp_server import server

    started = asyncio.Event()
    stopped: list[bool] = []
    secrets: list[str | None] = []

    async def housekeeping(tracker: Any, courier: Any) -> None:
        assert isinstance(courier, Courier)  # callbacks are sent by the same round
        secrets.append(tracker._ctx.callback_secret)
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            stopped.append(True)
            raise

    monkeypatch.setattr(tracking, "housekeeping", housekeeping)
    monkeypatch.setenv(SECRET_ENV, "callback-secret")
    settings = Settings.model_validate({"data_dir": str(tmp_path)})
    async with server._api(settings, [], API_TOKEN) as app:  # pyright: ignore[reportPrivateUsage]
        assert app is not None
        await asyncio.wait_for(started.wait(), 5)
        assert stopped == []
    assert stopped == [True]  # stopped with the server
    assert secrets == ["callback-secret"]  # read from the environment of rag serve


async def test_without_the_api_nothing_answers_under_api(tmp_path: Path) -> None:
    settings, server = await _server(tmp_path)
    app = http_app(server, settings, None)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8765") as client:
        response = await client.get("/api/status", headers={"authorization": f"Bearer {API_TOKEN}"})
    assert response.status_code == 404


async def test_the_lifespan_reaches_mcp_and_not_the_api() -> None:
    from rag.mcp_server.server import PathDispatch

    seen: list[tuple[str, str]] = []

    def app(name: str) -> Any:
        async def call(scope: Any, receive: Any, send: Any) -> None:
            seen.append((name, scope["type"]))

        return call

    dispatch = PathDispatch("/api", app("api"), app("mcp"))
    for scope in (
        {"type": "lifespan"},
        {"type": "http", "path": "/api"},
        {"type": "http", "path": "/api/status"},
        {"type": "http", "path": "/mcp"},
        {"type": "http", "path": "/apis"},
    ):
        await dispatch(scope, None, None)  # type: ignore[arg-type]
    assert seen == [("mcp", "lifespan"), ("api", "http"), ("api", "http"), ("mcp", "http"),
                    ("mcp", "http")]  # fmt: skip


def test_the_api_token_is_checked_only_when_the_api_is_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rag.mcp_server.server import check_api_token

    monkeypatch.setenv("RAG_API_TOKEN_FILE", str(tmp_path / "none"))
    monkeypatch.delenv("RAG_API_TOKEN", raising=False)
    monkeypatch.delenv("RAG_MCP_TOKEN", raising=False)
    off = Settings.model_validate({"data_dir": str(tmp_path)})
    on = Settings.model_validate({"data_dir": str(tmp_path), "api": {"enabled": True}})
    assert check_api_token(off) is None
    with pytest.raises(ConfigError, match=r"no API token: run `rag api-token`"):
        check_api_token(on)
    monkeypatch.setenv("RAG_API_TOKEN", API_TOKEN)
    assert check_api_token(on) == API_TOKEN
    monkeypatch.setenv("RAG_MCP_TOKEN", API_TOKEN)
    with pytest.raises(ConfigError, match="must differ from RAG_MCP_TOKEN"):
        check_api_token(on)


async def test_serve_with_the_api_but_no_token_refuses_before_opening_anything(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RAG_API_TOKEN_FILE", str(tmp_path / "none"))
    monkeypatch.delenv("RAG_API_TOKEN", raising=False)
    settings = Settings.model_validate({"data_dir": str(tmp_path), "api": {"enabled": True}})
    with pytest.raises(ConfigError, match="no API token"):
        await serve(settings, [], allow_remote=False)
    assert not (tmp_path / "api.db").exists()
