"""The MCP server (TS§11): tools over streamable HTTP, `rag serve`.

Binds 127.0.0.1 unless `--allow-remote`; with `RAG_MCP_TOKEN` every request needs
`Authorization: Bearer <token>`. A tool error is `isError` with a short message; a stack trace
goes only to the log (TS§11.3).
"""

import hmac
import logging
from collections.abc import Awaitable, Callable, MutableMapping
from typing import Annotated, Any

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp_types import CallToolResult, TextContent
from pydantic import Field

from rag.core.api import SearchFilters, SearchRequest, SearchResponse
from rag.core.config import Settings, SourceConfig, mcp_token
from rag.core.errors import ConfigError, RagError
from rag.core.types import SearchMode
from rag.ingest.manifest import Manifest
from rag.mcp_server import tools
from rag.mcp_server.health import services as probe_services
from rag.mcp_server.text import format_chunks, format_response
from rag.mcp_server.wiring import Services, open_ingester, open_services, state_db

log = logging.getLogger(__name__)

LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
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


def check_bind(host: str, *, allow_remote: bool) -> None:
    """TS§11.3: only 127.0.0.1 (or localhost, ::1) unless `--allow-remote` is given."""
    if host not in LOCAL_HOSTS and not allow_remote:
        raise ConfigError(
            f"mcp.host is {host!r}: the server binds only to 127.0.0.1; "
            "pass --allow-remote to listen on another address"
        )


def http_app(server: MCPServer, settings: Settings, token: str | None) -> App:
    """The streamable HTTP app at `mcp.path`, behind the bearer check if a token is set.

    Stateless with JSON responses: no session state, any client can call any time.
    """
    app: App = server.streamable_http_app(
        streamable_http_path=settings.mcp.path,
        stateless_http=True,
        json_response=True,
        host=settings.mcp.host,
    )
    return BearerGuard(app, token) if token else app


async def serve(settings: Settings, sources: list[SourceConfig], *, allow_remote: bool) -> None:
    """Run the server until it is stopped (SIGTERM / Ctrl+C)."""
    import uvicorn

    check_bind(settings.mcp.host, allow_remote=allow_remote)
    secret = mcp_token()
    if settings.mcp.host not in LOCAL_HOSTS and secret is None:
        log.warning("mcp: listening on %s without RAG_MCP_TOKEN", settings.mcp.host)
    async with open_services(settings, sources) as services:
        server = build_server(services, allow_reindex=settings.mcp.allow_reindex)
        app = http_app(server, settings, secret.get_secret_value() if secret else None)
        config = uvicorn.Config(
            app,
            host=settings.mcp.host,
            port=settings.mcp.port,
            log_level=settings.log_level.lower(),
            log_config=None,  # keep the root format of TS§14
            lifespan="on",
        )
        log.info(
            "mcp: serving on http://%s:%d%s",
            settings.mcp.host,
            settings.mcp.port,
            settings.mcp.path,
        )
        await uvicorn.Server(config).serve()
