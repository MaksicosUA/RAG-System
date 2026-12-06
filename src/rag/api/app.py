"""The REST API of documents (ADR-014, TS§11.5): FastAPI routes under `/api`, served by
`rag serve` on the MCP port.

Every route needs `Authorization: Bearer <API token>`; the token is not the MCP one. Errors
are `{"error": {"code", "message"}}`. Requests that change something, and every refused one,
go to the audit log in `api.db`. The schema is public at `/api/openapi.json` and `/api/docs`.
"""

import hmac
import logging
import sqlite3
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Annotated, Any

from fastapi import APIRouter, Depends, FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from starlette.exceptions import HTTPException as StarletteHTTPException

from rag.api.db import ApiDb
from rag.api.models import ErrorResponse, SourceItem, SourcesList, StatusInfo, WatchInfo
from rag.core.config import Settings, SourceConfig
from rag.core.errors import RagError
from rag.ingest.manifest import Manifest
from rag.ingest.watch import ready_file, running_pid
from rag.mcp_server.health import services as probe_services
from rag.mcp_server.tools import list_sources
from rag.mcp_server.wiring import state_db

log = logging.getLogger(__name__)

PREFIX = "/api"
_READS = frozenset({"GET", "HEAD", "OPTIONS"})
_CODES = {401: "unauthorized", 403: "forbidden", 404: "not_found", 405: "method_not_allowed"}

Probe = Callable[[Settings], Awaitable[list[tuple[str, str, str]]]]


class ApiError(Exception):
    """An error answer: HTTP status, a stable code and a message."""

    def __init__(
        self, status: int, code: str, message: str, headers: dict[str, str] | None = None
    ) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.headers = headers


@dataclass(frozen=True)
class ApiContext:
    """Everything the routes use; tests pass their own."""

    settings: Settings
    sources: Sequence[SourceConfig]
    db: ApiDb
    token: str
    probe: Probe = probe_services


def build_api(ctx: ApiContext) -> FastAPI:
    """The API application; mount it at the root, its routes start with `/api`."""
    app = FastAPI(
        title="RAG-System documents API",
        version="1",
        description="Documents of the RAG index for automation (n8n): ADR-014.",
        openapi_url=f"{PREFIX}/openapi.json",
        docs_url=f"{PREFIX}/docs",
        redoc_url=None,
    )
    _errors(app)
    _audit(app, ctx.db)
    bearer = HTTPBearer(auto_error=False, description="The API token (`rag api-token`).")
    expected = ctx.token.encode()

    async def authorized(
        credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
    ) -> None:
        given = credentials.credentials.encode() if credentials is not None else b""
        if not hmac.compare_digest(given, expected):
            raise ApiError(
                401,
                "unauthorized",
                "send `Authorization: Bearer <API token>`; the token is printed by `rag api-token`",
                {"WWW-Authenticate": "Bearer"},
            )

    router = APIRouter(
        prefix=PREFIX,
        dependencies=[Depends(authorized)],
        responses={401: {"model": ErrorResponse}},
    )

    @router.get("/status", summary="The index, the services, the indexer and the API queue")
    async def status() -> StatusInfo:
        states = await ctx.probe(ctx.settings)
        with Manifest.read_only(state_db(ctx.settings)) as manifest:
            info = list_sources(manifest, ctx.sources, states)
        pid = running_pid(ready_file(ctx.settings.data_dir))
        return StatusInfo(
            index_version=info.index_version,
            collection=info.collection,
            services=info.services,
            watch=WatchInfo(state="stopped" if pid is None else "running", pid=pid),
            last_job=info.last_job,
            operations_pending=ctx.db.pending_operations(),
        )

    @router.get("/sources", summary="Sources: what the API may do with them, what is indexed")
    async def sources() -> SourcesList:
        with Manifest.read_only(state_db(ctx.settings)) as manifest:
            info = list_sources(manifest, ctx.sources, [])
        configured = {s.id: s for s in ctx.sources}
        items: list[SourceItem] = []
        for s in info.sources:
            source = configured.get(s.id)
            items.append(
                SourceItem(
                    id=s.id,
                    kind=source.kind if source else None,
                    configured=source is not None,
                    path=str(source.path) if source else None,
                    write=source.api.write if source else False,
                    delete=source.api.delete if source else None,
                    documents_ok=s.documents_ok,
                    documents_error=s.documents_error,
                    chunks=s.chunks,
                    last_indexed_at=s.last_indexed_at,
                )
            )
        return SourcesList(sources=items)

    app.include_router(router)
    return app


def _error(status: int, code: str, message: str, headers: Mapping[str, str] | None = None) -> Any:
    body = ErrorResponse.model_validate({"error": {"code": code, "message": message}})
    return JSONResponse(body.model_dump(), status_code=status, headers=headers)


def _errors(app: FastAPI) -> None:
    async def api_error(request: Request, exc: Exception) -> Response:
        assert isinstance(exc, ApiError)
        return _error(exc.status, exc.code, exc.message, exc.headers)

    async def http_error(request: Request, exc: Exception) -> Response:
        assert isinstance(exc, StarletteHTTPException)
        code = _CODES.get(exc.status_code, f"http_{exc.status_code}")
        return _error(exc.status_code, code, str(exc.detail), exc.headers)

    async def invalid(request: Request, exc: Exception) -> Response:
        assert isinstance(exc, RequestValidationError)
        problems = [
            f"{'.'.join(str(p) for p in e.get('loc', ()))}: {e.get('msg', '')}"
            for e in exc.errors()
        ]
        return _error(422, "invalid_request", "; ".join(problems) or "invalid request")

    async def unavailable(request: Request, exc: Exception) -> Response:
        log.warning("api: %s %s: %s", request.method, request.url.path, exc)
        return _error(503, "unavailable", str(exc))

    app.add_exception_handler(ApiError, api_error)
    app.add_exception_handler(StarletteHTTPException, http_error)
    app.add_exception_handler(RequestValidationError, invalid)
    app.add_exception_handler(RagError, unavailable)
    app.add_exception_handler(sqlite3.Error, unavailable)


def _audit(app: FastAPI, db: ApiDb) -> None:
    @app.middleware("http")
    async def audit(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        response = await call_next(request)
        if request.method in _READS and response.status_code < 400:
            return response
        try:
            db.audit(
                method=request.method,
                path=request.url.path,
                status=response.status_code,
                client=request.headers.get("user-agent"),
                remote=request.client.host if request.client else None,
                op_id=response.headers.get("x-operation-id"),
            )
        except sqlite3.Error as exc:  # the answer matters more than its record
            log.warning("api: could not write the audit log: %s", exc)
        return response
