"""The MCP server (TS§11): tools over streamable HTTP, `rag serve`.

Binds 127.0.0.1 unless `--allow-remote`; with `RAG_MCP_TOKEN` every request needs
`Authorization: Bearer <token>`. A tool error is `isError` with a short message; a stack trace
goes only to the log (TS§11.3).
"""

import asyncio
import contextlib
import hmac
import logging
import os
import socket
from collections.abc import AsyncIterator, Awaitable, Callable, MutableMapping
from contextlib import asynccontextmanager
from typing import Annotated, Any

import anyio
import uvicorn
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp_types import CallToolResult, TextContent
from pydantic import Field

from rag.core.api import SearchFilters, SearchRequest, SearchResponse
from rag.core.config import Settings, SourceConfig, api_token, mcp_token
from rag.core.errors import ConfigError, RagError
from rag.core.types import SearchMode
from rag.ingest.manifest import Manifest
from rag.mcp_server import tools
from rag.mcp_server.health import services as probe_services
from rag.mcp_server.text import format_chunks, format_response
from rag.mcp_server.wiring import Services, open_ingester, open_services, state_db

log = logging.getLogger(__name__)

LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
API_PREFIX = "/api"  # the REST API of documents (ADR-014)
# How long a stop waits for requests in flight before cancelling them; below the 10 s after
# which `proc.sh stop` kills the process.
SHUTDOWN_GRACE_S = 5
SEARCH_DESCRIPTION = (
    "Hybrid (BM25 + dense) search over indexed code, technical docs and shared agent memory. "
    "Returns ranked passages with exact references (path:lines, page, section). Narrow "
    "results with filters: doc_type, source_id, language, path_prefix. Use get_chunk with "
    "neighbors to expand context."
)

Scope = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[MutableMapping[str, Any]]]
Send = Callable[[MutableMapping[str, Any]], Awaitable[None]]
App = Callable[[Scope, Receive, Send], Awaitable[None]]


def _text(text: str, structured: dict[str, Any]) -> CallToolResult:
    return CallToolResult(
        content=[TextContent(type="text", text=text)], structured_content=structured
    )


def build_server(
    services: Services,
    *,
    allow_reindex: bool = False,
    reindexer: tools.Reindexer | None = None,
    probe: Callable[[Settings], Awaitable[list[tuple[str, str, str]]]] = probe_services,
) -> MCPServer:
    """The MCP server with its tools; `reindex` only when `allow_reindex` (TS§11.1)."""
    settings = services.settings
    defaults = settings.retrieval
    server = MCPServer("rag", instructions=SEARCH_DESCRIPTION)
    state = state_db(settings)

    @server.tool(description=SEARCH_DESCRIPTION)
    async def search(
        query: Annotated[str, Field(min_length=1, max_length=2000, description="What to find.")],
        top_k: Annotated[int, Field(ge=1, le=50)] = defaults.default_top_k,
        filters: SearchFilters | None = None,
        mode: SearchMode = "hybrid",
        rerank: bool = True,
        max_chars: Annotated[int, Field(ge=500, le=50000)] = defaults.default_max_chars,
    ) -> Annotated[CallToolResult, SearchResponse]:
        request = SearchRequest(
            query=query,
            top_k=top_k,
            filters=filters or SearchFilters(),
            mode=mode,
            rerank=rerank,
            max_chars=max_chars,
        )
        try:
            response = await services.retriever.search(request)
        except (RagError, ValueError) as exc:
            raise ToolError(str(exc)) from None
        return _text(format_response(response, request.filters), response.model_dump(mode="json"))

    @server.tool(
        description="A chunk by its chunk_id, with up to 3 neighbouring chunks on each side."
    )
    async def get_chunk(
        chunk_id: str,
        neighbors: Annotated[int, Field(ge=0, le=tools.MAX_NEIGHBORS)] = 0,
    ) -> Annotated[CallToolResult, tools.ChunkResult]:
        try:
            result = await tools.get_chunk(services.store, chunk_id, neighbors)
        except (RagError, ValueError) as exc:
            raise ToolError(str(exc)) from None
        text = format_chunks(tools.chunk_hits(result), chunk_id)
        return _text(text, result.model_dump(mode="json"))

    @server.tool(
        description=(
            "Lines of an indexed document, by doc_id or by path (with source_id when several "
            f"sources have that path); at most {tools.MAX_LINES} lines per call."
        )
    )
    async def get_document(
        doc_id: str | None = None,
        source_id: str | None = None,
        path: str | None = None,
        start_line: Annotated[int, Field(ge=1)] | None = None,
        end_line: Annotated[int, Field(ge=1)] | None = None,
    ) -> Annotated[CallToolResult, tools.DocumentPage]:
        try:
            with Manifest.read_only(state) as manifest:
                page = tools.get_document(
                    manifest,
                    doc_id=doc_id,
                    source_id=source_id,
                    path=path,
                    start_line=start_line,
                    end_line=end_line,
                )
        except (RagError, ValueError) as exc:
            raise ToolError(str(exc)) from None
        return _text(tools.format_document(page), page.model_dump(mode="json"))

    @server.tool(
        description="Indexed sources with document counts, the index version and service state."
    )
    async def list_sources() -> Annotated[CallToolResult, tools.SourcesInfo]:
        states = await probe(settings)
        try:
            with Manifest.read_only(state) as manifest:
                info = tools.list_sources(manifest, services.sources, states)
        except RagError as exc:
            raise ToolError(str(exc)) from None
        return _text(tools.format_sources(info), info.model_dump(mode="json"))

    if allow_reindex:
        runner = reindexer or tools.Reindexer(
            state, services.sources, lambda planner: open_ingester(settings, planner)
        )

        @server.tool(
            description=(
                "Re-index changed files (incrementally) of a source or a path; returns a job_id "
                "to find in list_sources. One job at a time."
            )
        )
        async def reindex(
            source_id: str | None = None, path: str | None = None
        ) -> Annotated[CallToolResult, tools.ReindexStarted]:
            try:
                job_id = await runner.start(source_id, path)
            except (RagError, ValueError) as exc:
                raise ToolError(str(exc)) from None
            started = tools.ReindexStarted(job_id=job_id)
            return _text(f"reindex started: job {job_id}", started.model_dump(mode="json"))

    return server


class BearerGuard:
    """ASGI middleware: HTTP requests without `Authorization: Bearer <token>` get 401."""

    def __init__(self, app: App, token: str) -> None:
        self._app = app
        self._expected = f"Bearer {token}".encode()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            headers = dict(scope.get("headers") or [])
            given = headers.get(b"authorization", b"")
            if not hmac.compare_digest(given, self._expected):
                await send(
                    {
                        "type": "http.response.start",
                        "status": 401,
                        "headers": [
                            (b"content-type", b"application/json"),
                            (b"www-authenticate", b"Bearer"),
                        ],
                    }
                )
                await send({"type": "http.response.body", "body": b'{"error":"unauthorized"}'})
                return
        await self._app(scope, receive, send)


class StreamCloser:
    """ASGI middleware: `close()` ends the open event streams so that the server can stop.

    A client keeps a `subscriptions/listen` stream (MCP 2026-07-28) open for as long as it is
    connected, and uvicorn waits for every response to finish before it stops. After `close()`
    each event stream, open or started later, ends with a complete response; other requests
    run to their end.
    """

    def __init__(self, app: App) -> None:
        self._app = app
        self._streams: set[anyio.CancelScope] = set()
        self._closed = False

    def close(self) -> None:
        """End the open event streams and every one that starts from now on."""
        self._closed = True
        for stream in self._streams:
            stream.cancel()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        cancel = anyio.CancelScope()
        open_stream = False

        async def watch(message: MutableMapping[str, Any]) -> None:
            nonlocal open_stream
            await send(message)  # first: a cancelled send has written nothing
            if message["type"] == "http.response.start":
                content_type = dict(message.get("headers") or []).get(b"content-type", b"")
                if content_type.startswith(b"text/event-stream"):
                    open_stream = True
                    self._streams.add(cancel)
                    if self._closed:
                        cancel.cancel()
            elif message["type"] == "http.response.body" and not message.get("more_body"):
                open_stream = False

        try:
            with cancel:
                await self._app(scope, receive, watch)
        finally:
            self._streams.discard(cancel)
        if cancel.cancelled_caught and open_stream:
            # Cut by close(): finish the response, so the connection can close.
            await send({"type": "http.response.body", "body": b"", "more_body": False})


class _Server(uvicorn.Server):
    """uvicorn that ends the event streams before it waits for responses to finish."""

    def __init__(self, config: uvicorn.Config, streams: StreamCloser) -> None:
        super().__init__(config)
        self._streams = streams

    async def shutdown(self, sockets: list[socket.socket] | None = None) -> None:
        self._streams.close()
        await super().shutdown(sockets)


def check_bind(host: str, *, allow_remote: bool) -> None:
    """TS§11.3: only 127.0.0.1 (or localhost, ::1) unless `--allow-remote` is given."""
    if host not in LOCAL_HOSTS and not allow_remote:
        raise ConfigError(
            f"mcp.host is {host!r}: the server binds only to 127.0.0.1; "
            "pass --allow-remote to listen on another address"
        )


class PathDispatch:
    """ASGI: HTTP requests under `prefix` go to `routed`; everything else, the lifespan
    included, to `default` (ADR-014: the REST API next to MCP on one port)."""

    def __init__(self, prefix: str, routed: App, default: App) -> None:
        self._prefix = prefix.rstrip("/")
        self._routed = routed
        self._default = default

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        path: str = scope.get("path", "")
        under = path == self._prefix or path.startswith(self._prefix + "/")
        if scope["type"] == "http" and under:
            await self._routed(scope, receive, send)
        else:
            await self._default(scope, receive, send)


def http_app(
    server: MCPServer, settings: Settings, token: str | None, api: App | None = None
) -> App:
    """The streamable HTTP app at `mcp.path`, behind the bearer check if a token is set, and
    the REST API at `/api` if given (it checks its own token).

    Stateless with JSON responses: no session state, any client can call any time.
    """
    app: App = server.streamable_http_app(
        streamable_http_path=settings.mcp.path,
        stateless_http=True,
        json_response=True,
        host=settings.mcp.host,
    )
    mcp = BearerGuard(app, token) if token else app
    return mcp if api is None else PathDispatch(API_PREFIX, api, mcp)


def check_api_token(settings: Settings) -> str | None:
    """The REST API token if `api.enabled` (ADR-014), else None. `ConfigError` if the API is
    on without a token, or with the MCP token: MCP clients must not reach the API."""
    if not settings.api.enabled:
        return None
    secret = api_token()
    if secret is None:
        raise ConfigError(
            "api.enabled is true but there is no API token: run `rag api-token` "
            "(or set RAG_API_TOKEN)"
        )
    value = secret.get_secret_value()
    mcp = mcp_token()
    if mcp is not None and hmac.compare_digest(value, mcp.get_secret_value()):
        raise ConfigError("the API token must differ from RAG_MCP_TOKEN")
    return value


async def serve(settings: Settings, sources: list[SourceConfig], *, allow_remote: bool) -> None:
    """Run the server until it is stopped (SIGTERM / Ctrl+C)."""
    check_bind(settings.mcp.host, allow_remote=allow_remote)
    secret = mcp_token()
    if settings.mcp.host not in LOCAL_HOSTS and secret is None:
        log.warning("mcp: listening on %s without RAG_MCP_TOKEN", settings.mcp.host)
    api_secret = check_api_token(settings)
    async with (
        open_services(settings, sources) as services,
        _api(settings, sources, api_secret) as api,
    ):
        server = build_server(services, allow_reindex=settings.mcp.allow_reindex)
        token = secret.get_secret_value() if secret else None
        app = StreamCloser(http_app(server, settings, token, api))
        config = uvicorn.Config(
            app,
            host=settings.mcp.host,
            port=settings.mcp.port,
            log_level=settings.log_level.lower(),
            log_config=None,  # keep the root format of TS§14
            lifespan="on",
            timeout_graceful_shutdown=SHUTDOWN_GRACE_S,
        )
        log.info(
            "mcp: serving on http://%s:%d%s",
            settings.mcp.host,
            settings.mcp.port,
            settings.mcp.path,
        )
        if api is not None:
            log.info(
                "api: serving on http://%s:%d%s", settings.mcp.host, settings.mcp.port, API_PREFIX
            )
        await _Server(config, app).serve()


@asynccontextmanager
async def _api(
    settings: Settings, sources: list[SourceConfig], token: str | None
) -> AsyncIterator[App | None]:
    """The REST API over `data/api.db`, or None if it is off; its housekeeping (operations
    followed, expired versions removed, callbacks sent) runs next to it."""
    if token is None:
        yield None
        return
    from rag.api.app import ApiContext, build_api, operation_info
    from rag.api.callbacks import SECRET_ENV, Courier
    from rag.api.db import ApiDb
    from rag.api.tracking import Tracker, housekeeping
    from rag.api.unindex import ingest_unindex

    db = ApiDb.open(settings.data_dir / "api.db")
    try:
        ctx = ApiContext(
            settings,
            sources,
            db,
            token,
            unindex=ingest_unindex(settings, sources),
            callback_secret=os.environ.get(SECRET_ENV) or None,
        )
        tracker = Tracker(ctx)
        courier = Courier(
            db,
            settings.api.callbacks.allow,
            ctx.callback_secret,
            lambda op: operation_info(ctx, op).model_dump(mode="json"),
        )
        task = asyncio.create_task(housekeeping(tracker, courier), name="api-housekeeping")
        try:
            yield build_api(ctx, tracker)
        finally:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
    finally:
        db.close()
