"""The REST API of documents (ADR-014, TS§11.5): FastAPI routes under `/api`, served by
`rag serve` on the MCP port.

Every route needs `Authorization: Bearer <API token>`; the token is not the MCP one. Errors
are `{"error": {"code", "message"}}`. Requests that change something, and every refused one,
go to the audit log in `api.db`. The schema is public at `/api/openapi.json` and `/api/docs`.

Routes that scan sources or hash files are plain functions: FastAPI runs them in its thread
pool, so MCP searches on the same event loop do not wait for the disk.
"""

import base64
import binascii
import hmac
import json
import logging
import sqlite3
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Annotated, Any, get_args

from fastapi import APIRouter, Depends, FastAPI, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from starlette.exceptions import HTTPException as StarletteHTTPException

from rag.api.db import ApiDb
from rag.api.documents import (
    Scanner,
    describe,
    disk_entry,
    last_run,
    source_documents,
    source_ids,
)
from rag.api.models import (
    AuditItem,
    AuditList,
    DocumentInfo,
    DocumentList,
    DocumentStatus,
    ErrorResponse,
    SourceItem,
    SourcesList,
    StatusInfo,
    WatchInfo,
)
from rag.api.paths import PathRefused, check_no_symlink, document_path
from rag.core.config import Settings, SourceConfig
from rag.core.errors import RagError
from rag.ingest.manifest import Manifest
from rag.ingest.scanner import scan
from rag.ingest.watch import ready_file, running_pid
from rag.mcp_server.health import services as probe_services
from rag.mcp_server.tools import list_sources
from rag.mcp_server.wiring import state_db

log = logging.getLogger(__name__)

PREFIX = "/api"
_READS = frozenset({"GET", "HEAD", "OPTIONS"})
_CODES = {401: "unauthorized", 403: "forbidden", 404: "not_found", 405: "method_not_allowed"}
DEFAULT_PAGE = 100
MAX_PAGE = 1000
_LISTED: frozenset[DocumentStatus] = frozenset(get_args(DocumentStatus)) - {"skipped"}
_REFUSED: dict[int | str, dict[str, Any]] = {
    400: {"model": ErrorResponse},
    404: {"model": ErrorResponse},
}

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
    scanner: Scanner = scan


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

    @router.get(
        "/documents", summary="Documents and their status, page by page", responses=_REFUSED
    )
    def documents(
        source: Annotated[
            str | None, Query(description="One source; every one if left out")
        ] = None,
        prefix: Annotated[
            str | None, Query(description="A folder or a file inside the source")
        ] = None,
        status: Annotated[
            list[DocumentStatus] | None,
            Query(description="Repeat for several; all but `skipped` if left out"),
        ] = None,
        limit: Annotated[int, Query(ge=1, le=MAX_PAGE)] = DEFAULT_PAGE,
        cursor: Annotated[
            str | None, Query(description="`next_cursor` of the previous page")
        ] = None,
    ) -> DocumentList:
        after = _document_cursor(cursor) if cursor is not None else None
        under = _path(prefix) if prefix is not None else None
        wanted = frozenset(status) if status else _LISTED
        with Manifest.read_only(state_db(ctx.settings)) as manifest:
            rows = manifest.documents()
            seen = last_run(manifest.last_job())
        ids = source_ids(ctx.sources, rows)
        if source is not None:
            if source not in ids:
                raise _no_source(source)
            ids = [source]
        configured = {s.id: s for s in ctx.sources}
        found = [
            d
            for sid in ids
            for d in source_documents(sid, configured.get(sid), rows, seen, ctx.scanner, under)
            if d.status in wanted
        ]
        rest = [d for d in found if after is None or (d.source, d.path) > after]
        page = rest[:limit]
        more = len(rest) > limit
        return DocumentList(
            documents=page,
            total=len(found),
            next_cursor=_encode_cursor(page[-1]) if more else None,
        )

    @router.get(
        "/documents/{source}/{path:path}",
        summary="One document: its status; the ETag is the sha256 of the file",
        responses=_REFUSED,
    )
    def document(source: str, path: str, response: Response) -> DocumentInfo:
        rel = _path(path)
        with Manifest.read_only(state_db(ctx.settings)) as manifest:
            rows = manifest.documents()
            seen = last_run(manifest.last_job())
        row = next((r for r in rows if (r.source_id, r.path) == (source, rel)), None)
        configured = next((s for s in ctx.sources if s.id == source), None)
        if configured is None:
            if not any(r.source_id == source for r in rows):
                raise _no_source(source)
            info = describe(source, rel, None, row, seen, configured=False)
        else:
            try:
                check_no_symlink(configured.path, rel)
            except PathRefused as exc:
                raise ApiError(400, "invalid_path", str(exc)) from None
            disk = disk_entry(configured, ctx.scanner(configured), rel)
            info = describe(source, rel, disk, row, seen, hash_new=True)
        if info.content_hash is not None:
            response.headers["ETag"] = f'"{info.content_hash}"'
        return info

    @router.get(
        "/audit",
        summary="The audit log: changes and refusals, oldest first",
        responses={400: {"model": ErrorResponse}},
    )
    async def audit(
        since: Annotated[
            datetime | None, Query(description="ISO-8601, inclusive; UTC if it has no zone")
        ] = None,
        cursor: Annotated[
            str | None, Query(description="`next_cursor` of the previous answer")
        ] = None,
        limit: Annotated[int, Query(ge=1, le=MAX_PAGE)] = DEFAULT_PAGE,
    ) -> AuditList:
        after = _audit_cursor(cursor) if cursor is not None else 0
        entries = ctx.db.audit_entries(
            since=_db_time(since) if since is not None else None, after=after, limit=limit + 1
        )
        page = entries[:limit]
        return AuditList(
            entries=[
                AuditItem(
                    id=e.id,
                    at=e.at,
                    method=e.method,
                    path=e.path,
                    status=e.status,
                    client=e.client,
                    remote=e.remote,
                    operation_id=e.op_id,
                    detail=e.detail,
                )
                for e in page
            ],
            next_cursor=str(page[-1].id) if page else cursor,
            more=len(entries) > limit,
        )

    app.include_router(router)
    return app


def _path(raw: str) -> str:
    try:
        return document_path(raw)
    except PathRefused as exc:
        raise ApiError(400, "invalid_path", str(exc)) from None


def _no_source(source: str) -> ApiError:
    return ApiError(404, "not_found", f"no source {source!r}; see GET {PREFIX}/sources")


def _encode_cursor(doc: DocumentInfo) -> str:
    raw = json.dumps([doc.source, doc.path], ensure_ascii=False).encode()
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")


def _document_cursor(cursor: str) -> tuple[str, str]:
    try:
        decoded = json.loads(base64.urlsafe_b64decode(cursor + "=" * (-len(cursor) % 4)))
    except (binascii.Error, ValueError):
        decoded = None
    match decoded:
        case [str(source), str(path)]:
            return source, path
        case _:
            raise ApiError(400, "invalid_cursor", "the cursor is not one this API gave out")


def _audit_cursor(cursor: str) -> int:
    if not cursor.isascii() or not cursor.isdigit():
        raise ApiError(400, "invalid_cursor", "the cursor is not one this API gave out")
    return int(cursor)


def _db_time(at: datetime) -> str:
    """`at` as `api.db` writes times, so that they compare as text."""
    if at.tzinfo is None:
        at = at.replace(tzinfo=UTC)
    return at.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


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
    app.add_exception_handler(OSError, unavailable)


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
