"""The REST API of documents (ADR-014, TS§11.5): FastAPI routes under `/api`, served by
`rag serve` on the MCP port.

Every route needs `Authorization: Bearer <API token>`; the token is not the MCP one. Errors
are `{"error": {"code", "message"}}`. Requests that change something, and every refused one,
go to the audit log in `api.db`. The schema is public at `/api/openapi.json` and `/api/docs`.

Routes that scan sources or hash files are plain functions: FastAPI runs them in its thread
pool, so MCP searches on the same event loop do not wait for the disk. Writes and the progress
of operations go to the thread pool the same way.

The API only writes files into sources with `api.write: true`; `rag watch` indexes them and the
operation follows the manifest (`rag.api.operations`). Deletions (`rag.api.deletes`) archive
the files and drop the documents from the index themselves; a locked document is neither
changed nor deleted (423). With `?callback_url=` the result of an operation is POSTed there once
it finishes (`rag.api.callbacks`, ADR-015).
"""

import base64
import binascii
import hmac
import json
import logging
import sqlite3
import time
from collections.abc import Awaitable, Callable, Mapping
from datetime import datetime
from typing import Annotated, Any, get_args

from fastapi import APIRouter, Depends, FastAPI, Header, Query, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from starlette.exceptions import HTTPException as StarletteHTTPException

from rag.api import deletes
from rag.api.callbacks import check_url
from rag.api.context import PREFIX, ApiContext, Probe
from rag.api.db import PENDING, ApiDb, Operation, OperationStatus, Version, db_time
from rag.api.documents import (
    describe,
    disk_entry,
    last_run,
    source_documents,
    source_ids,
)
from rag.api.models import (
    AuditItem,
    AuditList,
    CallbackInfo,
    ConfirmationInfo,
    DeletionItem,
    DocumentInfo,
    DocumentList,
    DocumentStatus,
    ErrorResponse,
    LockInfo,
    OperationInfo,
    OperationList,
    ReplacedBy,
    RestoreRequest,
    SourceItem,
    SourcesList,
    StatusInfo,
    VersionInfo,
    VersionList,
    WatchInfo,
)
from rag.api.operations import FOLLOWED
from rag.api.paths import PathRefused, check_no_symlink, document_path
from rag.api.tracking import Tracker
from rag.api.writes import (
    WriteRefused,
    check_content,
    check_writable,
    current_hash,
    parse_etags,
    too_large,
    touch_document,
    write_document,
)
from rag.core.config import SourceConfig
from rag.core.errors import RagError
from rag.ingest.manifest import Manifest
from rag.ingest.watch import ready_file, running_pid
from rag.mcp_server.tools import list_sources
from rag.mcp_server.wiring import state_db

__all__ = ["PREFIX", "ApiContext", "ApiError", "Probe", "build_api", "operation_info"]

log = logging.getLogger(__name__)

_READS = frozenset({"GET", "HEAD", "OPTIONS"})
_CODES = {401: "unauthorized", 403: "forbidden", 404: "not_found", 405: "method_not_allowed"}
DEFAULT_PAGE = 100
MAX_PAGE = 1000
_LISTED: frozenset[DocumentStatus] = frozenset(get_args(DocumentStatus)) - {"skipped"}
_REFUSED: dict[int | str, dict[str, Any]] = {
    400: {"model": ErrorResponse},
    404: {"model": ErrorResponse},
}
_WRITE_REFUSED: dict[int | str, dict[str, Any]] = {
    code: {"model": ErrorResponse} for code in (400, 403, 404, 409, 412, 413, 415, 422, 423)
}
_CONFIRM_REFUSED: dict[int | str, dict[str, Any]] = {
    code: {"model": ErrorResponse} for code in (403, 404, 409, 410, 423)
}
_BINARY_BODY: dict[str, Any] = {
    "requestBody": {
        "required": True,
        "description": "the bytes of the file",
        "content": {"application/octet-stream": {"schema": {"type": "string", "format": "binary"}}},
    }
}


CallbackUrl = Annotated[
    str | None,
    Query(
        description="http(s) address on a host in `api.callbacks.allow`: the result is POSTed "
        "there once the operation finishes, signed with `RAG_API_CALLBACK_SECRET` (ADR-015)"
    ),
]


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


def build_api(ctx: ApiContext, tracker: Tracker | None = None) -> FastAPI:
    """The API application; mount it at the root, its routes start with `/api`. `tracker`:
    the one `housekeeping` uses next to it, if any (they share the archive)."""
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
    tracker = tracker or Tracker(ctx)
    archive = tracker.archive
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
        locked = {(lk.source_id, lk.path) for sid in ids for lk in ctx.db.locks(sid)}
        return DocumentList(
            documents=[
                d.model_copy(update={"locked": True}) if (d.source, d.path) in locked else d
                for d in page
            ],
            total=len(found),
            next_cursor=_encode_cursor(page[-1]) if more else None,
        )

    # Before the document route, whose `{path:path}` would take `…/history` as a file name.
    @router.get(
        "/documents/{source}/{path:path}/history",
        summary="Versions of a document kept in the archive, newest first",
        responses=_REFUSED,
    )
    def history(source: str, path: str) -> VersionList:
        rel = _path(path)
        versions = ctx.db.versions(source, rel)
        if not versions and all(s.id != source for s in ctx.sources):
            raise _no_source(source)
        return VersionList(source=source, path=rel, versions=[_version_info(v) for v in versions])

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
        if ctx.db.lock_of(source, rel) is not None:
            info = info.model_copy(update={"locked": True})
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
            since=db_time(since) if since is not None else None, after=after, limit=limit + 1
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

    # The lock routes come before the deletion of a document, whose `{path:path}` would take
    # `…/lock` as a file name.
    @router.post(
        "/documents/{source}/{path:path}/lock",
        summary="Lock a document: the API may neither change nor delete it",
        responses=_REFUSED,
    )
    def lock(source: str, path: str) -> LockInfo:
        rel = _path(path)
        target = _source(source)
        with ctx.write_lock:
            if _checked(lambda: current_hash(target.path, rel)) is None:
                raise ApiError(404, "not_found", f"`{rel}` is not there; only a file is locked")
            held = ctx.db.add_lock(source, rel)
        return LockInfo(source=source, path=rel, locked=True, locked_at=held.locked_at)

    @router.delete(
        "/documents/{source}/{path:path}/lock",
        summary="Unlock a document",
        responses=_REFUSED,
    )
    def unlock(source: str, path: str) -> LockInfo:
        rel = _path(path)
        if all(s.id != source for s in ctx.sources) and ctx.db.lock_of(source, rel) is None:
            raise _no_source(source)
        with ctx.write_lock:
            ctx.db.remove_lock(source, rel)
        return LockInfo(source=source, path=rel, locked=False, locked_at=None)

    @router.delete(
        "/documents/{source}/{path:path}",
        summary=(
            "Delete a document: its file goes to the archive and the document leaves the "
            "index; `api.delete: confirm` waits for `POST /api/confirmations/{id}`"
        ),
        status_code=202,
        responses=_WRITE_REFUSED,
    )
    async def delete(
        source: str,
        path: str,
        request: Request,
        response: Response,
        wait: Annotated[
            float, Query(ge=0, description="seconds to wait for it to leave the index")
        ] = 0,
        if_match: Annotated[
            str | None, Header(description="the ETag the file must still have")
        ] = None,
        callback_url: CallbackUrl = None,
    ) -> OperationInfo:
        rel = _path(path)
        target = _source(source)
        _check(lambda: deletes.check_deletable(target))
        _check(lambda: check_writable(target, rel, None))
        callback = _callback(callback_url)
        op = await run_in_threadpool(_ask_one, target, rel, parse_etags(if_match), callback)
        if target.api.delete == "allow":
            op = await run_in_threadpool(_carry_out, op, request)
            op = await tracker.follow(op, wait)
        _operation_headers(response, op)
        return _operation_info(op)

    @router.delete(
        "/documents",
        summary=(
            "Delete the documents of a folder or of a whole source: answers with what would "
            "go and a confirmation to carry it out (`POST /api/confirmations/{id}`)"
        ),
        status_code=202,
        responses=_WRITE_REFUSED,
    )
    def delete_many(
        source: Annotated[str, Query(description="The source")],
        response: Response,
        prefix: Annotated[
            str | None, Query(description="A folder or a file; the whole source if left out")
        ] = None,
        callback_url: CallbackUrl = None,
    ) -> ConfirmationInfo:
        target = _source(source)
        _check(lambda: deletes.check_deletable(target))
        callback = _callback(callback_url)
        under = _path(prefix) if prefix is not None else None
        found = deletes.documents_under(target, ctx.scanner, under)
        if not found:
            where = f"`{under}`" if under is not None else f"source {source!r}"
            raise ApiError(404, "not_found", f"no documents in {where}; nothing to delete")
        _check(lambda: deletes.refuse_locked(ctx, target.id, [d["path"] for d in found]))
        op = deletes.ask(ctx, target, under, found)
        if callback is not None:
            ctx.db.add_callback(op.op_id, callback)
        _operation_headers(response, op)
        return _confirmation_info(op)

    @router.get(
        "/confirmations/{confirmation_id}",
        summary="A deletion waiting for its confirmation, or what became of it",
        responses={404: {"model": ErrorResponse}},
    )
    async def confirmation(confirmation_id: str) -> ConfirmationInfo:
        return _confirmation_info(await tracker.follow(_confirmation(confirmation_id), 0))

    @router.post(
        "/confirmations/{confirmation_id}",
        summary="Carry out a deletion (within 10 minutes of asking for it)",
        status_code=202,
        responses=_CONFIRM_REFUSED,
    )
    async def confirm(
        confirmation_id: str,
        request: Request,
        response: Response,
        wait: Annotated[
            float, Query(ge=0, description="seconds to wait for it to leave the index")
        ] = 0,
    ) -> OperationInfo:
        op = _waiting(await tracker.follow(_confirmation(confirmation_id), 0))
        op = await run_in_threadpool(_carry_out, op, request)
        op = await tracker.follow(op, wait)
        _operation_headers(response, op)
        return _operation_info(op)

    @router.delete(
        "/confirmations/{confirmation_id}",
        summary="Cancel a deletion that waits for its confirmation",
        responses=_CONFIRM_REFUSED,
    )
    async def cancel(confirmation_id: str) -> ConfirmationInfo:
        op = _waiting(await tracker.follow(_confirmation(confirmation_id), 0))
        with ctx.write_lock:
            fresh = _waiting(_confirmation(confirmation_id))
            op = ctx.db.set_status(fresh.op_id, "cancelled", error="cancelled by the client")
        return _confirmation_info(op)

    @router.put(
        "/documents/{source}/{path:path}",
        summary=(
            "Create or overwrite a document (the body is the file), or put a new version next "
            "to an old one (`replaces`); `rag watch` indexes it"
        ),
        status_code=202,
        responses=_WRITE_REFUSED,
        openapi_extra=_BINARY_BODY,
    )
    async def write(
        source: str,
        path: str,
        request: Request,
        response: Response,
        wait: Annotated[
            float, Query(ge=0, description="seconds to wait for the indexing, up to api.max_wait_s")
        ] = 0,
        if_match: Annotated[
            str | None, Header(description="the ETag the file must still have")
        ] = None,
        if_none_match: Annotated[
            str | None, Header(description="`*`: only create, never replace")
        ] = None,
        replaces: Annotated[
            str | None,
            Query(
                description="the path of the old version in the same source: it goes to the "
                "archive and out of the index once this one is indexed"
            ),
        ] = None,
        callback_url: CallbackUrl = None,
    ) -> OperationInfo:
        rel = _path(path)
        target = next((s for s in ctx.sources if s.id == source), None)
        if target is None:
            raise _no_source(source)
        old = _path(replaces) if replaces is not None else None
        if old == rel:
            raise ApiError(422, "invalid_request", "a document cannot replace itself")
        _check(lambda: check_writable(target, rel, _declared(request)))
        if old is not None:
            _check(lambda: check_writable(target, old, None))
        callback = _callback(callback_url)
        body = await _body(request, target)
        _check(lambda: check_content(target, rel, body))
        tags = (parse_etags(if_match), parse_etags(if_none_match))
        op = await run_in_threadpool(_write, target, rel, body, *tags, old, callback=callback)
        op = await tracker.follow(op, wait)
        response.headers["X-Operation-Id"] = op.op_id
        response.headers["Location"] = f"{PREFIX}/operations/{op.op_id}"
        response.headers["ETag"] = f'"{op.content_hash}"'
        return _operation_info(op)

    @router.post(
        "/documents/{source}/{path:path}/retry",
        summary="Index a document that failed again (`rag watch` waits for a change otherwise)",
        status_code=202,
        responses=_WRITE_REFUSED,
    )
    async def retry(
        source: str,
        path: str,
        response: Response,
        wait: Annotated[
            float, Query(ge=0, description="seconds to wait for the indexing, up to api.max_wait_s")
        ] = 0,
        callback_url: CallbackUrl = None,
    ) -> OperationInfo:
        rel = _path(path)
        target = next((s for s in ctx.sources if s.id == source), None)
        if target is None:
            raise _no_source(source)
        _check(lambda: check_writable(target, rel, None))
        callback = _callback(callback_url)
        op = await run_in_threadpool(_retry, target, rel, callback)
        op = await tracker.follow(op, wait)
        response.headers["X-Operation-Id"] = op.op_id
        response.headers["Location"] = f"{PREFIX}/operations/{op.op_id}"
        return _operation_info(op)

    @router.post(
        "/documents/{source}/{path:path}/restore",
        summary=(
            "Write a version from the archive back as the document; the current file goes to "
            "the archive in its place and `rag watch` indexes the restored one"
        ),
        status_code=202,
        responses=_WRITE_REFUSED,
    )
    async def restore(
        source: str,
        path: str,
        restoring: RestoreRequest,
        response: Response,
        wait: Annotated[
            float, Query(ge=0, description="seconds to wait for the indexing, up to api.max_wait_s")
        ] = 0,
        if_match: Annotated[
            str | None, Header(description="the ETag the file must still have")
        ] = None,
        callback_url: CallbackUrl = None,
    ) -> OperationInfo:
        rel = _path(path)
        target = next((s for s in ctx.sources if s.id == source), None)
        if target is None:
            raise _no_source(source)
        callback = _callback(callback_url)
        version = ctx.db.version(restoring.version)
        if version is None or (version.source_id, version.path) != (source, rel):
            raise ApiError(
                404, "not_found", f"`{rel}` has no version {restoring.version} in the archive"
            )
        _check(lambda: check_writable(target, rel, version.size))
        body = await run_in_threadpool(_archived_bytes, target, version)
        _check(lambda: check_content(target, rel, body))
        op = await run_in_threadpool(
            _write,
            target,
            rel,
            body,
            parse_etags(if_match),
            None,
            kind="restore",
            extra={"version": version.id},
            callback=callback,
        )
        op = await tracker.follow(op, wait)
        response.headers["X-Operation-Id"] = op.op_id
        response.headers["Location"] = f"{PREFIX}/operations/{op.op_id}"
        response.headers["ETag"] = f'"{op.content_hash}"'
        return _operation_info(op)

    @router.get(
        "/operations",
        summary="Operations, oldest first; poll with the cursor",
        responses={400: {"model": ErrorResponse}},
    )
    async def operations(
        since: Annotated[
            datetime | None, Query(description="ISO-8601, inclusive; UTC if it has no zone")
        ] = None,
        status: Annotated[
            list[OperationStatus] | None,
            Query(description="Repeat for several; all if left out"),
        ] = None,
        cursor: Annotated[
            str | None, Query(description="`next_cursor` of the previous answer")
        ] = None,
        limit: Annotated[int, Query(ge=1, le=MAX_PAGE)] = DEFAULT_PAGE,
    ) -> OperationList:
        after = _audit_cursor(cursor) if cursor is not None else 0
        if status:  # filtered by the stored status: bring unfinished ones up to date first
            for _, op in ctx.db.operations(statuses=sorted(FOLLOWED), limit=MAX_PAGE):
                await tracker.follow(op, 0)
        rows = ctx.db.operations(
            since=db_time(since) if since is not None else None,
            statuses=status,
            after=after,
            limit=limit + 1,
        )
        page = rows[:limit]
        followed = [await tracker.follow(op, 0) for _, op in page]
        return OperationList(
            operations=[_operation_info(op) for op in followed],
            next_cursor=str(page[-1][0]) if page else cursor,
            more=len(rows) > limit,
        )

    @router.get(
        "/operations/{operation_id}",
        summary="How far an operation has got",
        responses={404: {"model": ErrorResponse}},
    )
    async def operation(
        operation_id: str,
        wait: Annotated[
            float, Query(ge=0, description="seconds to wait for it to finish, up to api.max_wait_s")
        ] = 0,
    ) -> OperationInfo:
        op = ctx.db.operation(operation_id)
        if op is None:
            raise ApiError(404, "not_found", f"no operation {operation_id!r}")
        return _operation_info(await tracker.follow(op, wait))

    def _write(
        source: SourceConfig,
        path: str,
        body: bytes,
        if_match: frozenset[str] | None,
        if_none_match: frozenset[str] | None,
        replaces: str | None = None,
        *,
        kind: str = "write",
        extra: dict[str, Any] | None = None,
        callback: str | None = None,
    ) -> Operation:
        detail = dict(extra or {})
        with ctx.write_lock:  # one write at a time: If-Match compares with the file it replaces
            _refuse_locked(source.id, path)
            if replaces is not None:
                _refuse_locked(source.id, replaces)
                old_hash = _checked(lambda: current_hash(source.path, replaces))
                if old_hash is None:
                    raise ApiError(
                        404, "not_found", f"`{replaces}` is not there; nothing to replace"
                    )
                kind = "replace"
                detail |= {"replaces": replaces, "replaces_hash": old_hash}
            try:
                result = write_document(
                    source.path,
                    path,
                    body,
                    archive=archive,
                    if_match=if_match,
                    if_none_match=if_none_match,
                )
            except WriteRefused as exc:
                raise _refused(exc) from None
            op = ctx.db.record_write(
                source_id=source.id,
                path=path,
                content_hash=result.content_hash,
                previous=result.previous,
                keep_days=ctx.settings.api.archive_days,
                detail={
                    "size": result.size,
                    "created": result.created,
                    "unchanged": result.unchanged,
                    **detail,
                },
                kind=kind,
            )
            if callback is not None:
                ctx.db.add_callback(op.op_id, callback)
            return op

    def _archived_bytes(source: SourceConfig, version: Version) -> bytes:
        try:
            body = _checked(lambda: archive.read(version.content_hash, limit=source.max_file_bytes))
        except ValueError:  # not a sha256: the row was not written by the archive
            body = None
        if body is None:
            raise ApiError(
                409,
                "version_unavailable",
                f"the archived bytes of version {version.id} are gone or damaged",
            )
        return body

    def _version_info(version: Version) -> VersionInfo:
        op = ctx.db.operation(version.op_id) if version.op_id is not None else None
        replaced_by = (
            ReplacedBy(path=op.path, content_hash=op.content_hash)
            if op is not None and op.path is not None
            else None
        )
        return VersionInfo(
            version=version.id,
            content_hash=version.content_hash,
            size=version.size,
            modified_at=version.modified_at,
            archived_at=version.archived_at,
            expires_at=version.expires_at,
            reason=version.reason,
            operation_id=version.op_id,
            replaced_by=replaced_by,
        )

    def _retry(source: SourceConfig, path: str, callback: str | None) -> Operation:
        with ctx.write_lock:
            try:
                check_no_symlink(source.path, path)
            except PathRefused as exc:
                raise ApiError(400, "invalid_path", str(exc)) from None
            with Manifest.read_only(state_db(ctx.settings)) as manifest:
                row = next(
                    (r for r in manifest.documents() if (r.source_id, r.path) == (source.id, path)),
                    None,
                )
                seen = last_run(manifest.last_job())
            disk = disk_entry(source, ctx.scanner(source), path)
            doc = describe(source.id, path, disk, row, seen, hash_new=True)
            if doc.status != "error":
                raise ApiError(
                    409,
                    "not_failed",
                    f"the document is {doc.status}; only one whose indexing failed is retried",
                )
            # Later than the last run saw, so the document reads as changed (`describe`) and
            # `rag watch`, which skips a failure until its file changes, takes it again.
            at = max(time.time(), seen or 0.0) + 0.001
            _check(lambda: touch_document(source.path, path, at))
            op = ctx.db.add_operation(
                "retry",
                status="written",
                source_id=source.id,
                path=path,
                content_hash=doc.content_hash,
                detail={"error": doc.error},
            )
            if callback is not None:
                ctx.db.add_callback(op.op_id, callback)
            return op

    def _callback(url: str | None) -> str | None:
        if url is None:
            return None
        allow = ctx.settings.api.callbacks.allow
        return _checked(lambda: check_url(url, allow, ctx.callback_secret))

    def _refuse_locked(source_id: str, path: str) -> None:
        if ctx.db.lock_of(source_id, path) is not None:
            raise ApiError(
                423, "locked", f"`{path}` is locked; unlock it first (DELETE …/{path}/lock)"
            )

    def _source(source_id: str) -> SourceConfig:
        target = next((s for s in ctx.sources if s.id == source_id), None)
        if target is None:
            raise _no_source(source_id)
        return target

    def _ask_one(
        source: SourceConfig, path: str, if_match: frozenset[str] | None, callback: str | None
    ) -> Operation:
        with ctx.write_lock:
            found = _checked(lambda: current_hash(source.path, path))
            if found is None:
                raise ApiError(404, "not_found", f"`{path}` is not there; nothing to delete")
            if if_match is not None and "*" not in if_match and found not in if_match:
                etag = f'"{found}"'
                raise ApiError(
                    412,
                    "precondition_failed",
                    f"If-Match does not hold: the file's ETag is {etag}",
                    {"ETag": etag},
                )
            _refuse_locked(source.id, path)
            size = (source.path / path).stat().st_size
            item = {"path": path, "content_hash": found, "size": size}
            op = deletes.ask(ctx, source, path, [item])
            if callback is not None:
                ctx.db.add_callback(op.op_id, callback)
            return op

    def _carry_out(op: Operation, request: Request) -> Operation:
        return _checked(
            lambda: deletes.carry_out(
                ctx,
                archive,
                op,
                client=request.headers.get("user-agent"),
                remote=request.client.host if request.client else None,
            )
        )

    def _confirmation(confirmation_id: str) -> Operation:
        op = ctx.db.operation(confirmation_id)
        if op is None or op.kind != "delete":
            raise ApiError(404, "not_found", f"no confirmation {confirmation_id!r}")
        return op

    def _waiting(op: Operation) -> Operation:
        if op.status == "expired":
            raise ApiError(410, "expired", "the confirmation ran out; ask for the deletion again")
        if op.status != "awaiting_confirmation":
            raise ApiError(409, "not_pending", f"the deletion is already {op.status}")
        return op

    def _confirmation_info(op: Operation) -> ConfirmationInfo:
        documents: list[dict[str, Any]] = op.detail.get("documents") or []
        return ConfirmationInfo(
            confirmation_id=op.op_id,
            operation_id=op.op_id,
            status=op.status,
            source=op.source_id or "",
            prefix=op.detail.get("prefix"),
            total=len(documents),
            documents=[DeletionItem.model_validate(d) for d in documents[: deletes.SHOWN]],
            created_at=op.created_at,
            expires_at=deletes.expires_at(op),
        )

    def _operation_info(op: Operation) -> OperationInfo:
        return operation_info(ctx, op)

    app.include_router(router)
    return app


def operation_info(ctx: ApiContext, op: Operation) -> OperationInfo:
    """An operation as the API shows it (`GET /api/operations/{id}`); callbacks send the same."""
    waiting = None
    if op.status == "written":
        if running_pid(ready_file(ctx.settings.data_dir)) is None:
            waiting = "`rag watch` is not running; the document is indexed once it starts"
        elif op.error is not None:
            waiting = "a service failed the last attempt (`error`); `rag watch` retries it"
        else:
            waiting = "`rag watch` has not taken the file yet"
    elif op.status == "indexing" and op.kind == "replace" and "old" in op.detail:
        waiting = f"`rag watch` is removing `{op.detail.get('replaces')}` from the index"
    elif op.status == "awaiting_confirmation":
        waiting = (
            f"a confirmation: POST {PREFIX}/confirmations/{op.op_id} until {deletes.expires_at(op)}"
        )
    elif op.status == "indexing" and op.kind == "delete":
        waiting = "the deleted documents are leaving the index"
    detail = op.detail
    if op.kind == "delete":  # long lists only as their length; see the confirmation
        detail = {
            k: len(v) if k in ("documents", "removed") and isinstance(v, list) else v
            for k, v in detail.items()
        }
    held = ctx.db.callback_of(op.op_id)
    callback = (
        CallbackInfo(
            url=held.url,
            status=held.status,
            attempts=held.attempts,
            next_attempt_at=held.next_at,
            last_error=held.last_error,
        )
        if held is not None
        else None
    )
    return OperationInfo(
        operation_id=op.op_id,
        kind=op.kind,
        source=op.source_id,
        path=op.path,
        status=op.status,
        finished=op.status not in PENDING,
        content_hash=op.content_hash,
        created_at=op.created_at,
        updated_at=op.updated_at,
        error=op.error,
        waiting_for=waiting,
        detail=detail,
        callback=callback,
    )


def _operation_headers(response: Response, op: Operation) -> None:
    response.headers["X-Operation-Id"] = op.op_id
    waits = op.status == "awaiting_confirmation"
    where = "confirmations" if waits else "operations"
    response.headers["Location"] = f"{PREFIX}/{where}/{op.op_id}"


def _check(check: Callable[[], None]) -> None:
    _checked(check)


def _checked[T](call: Callable[[], T]) -> T:
    try:
        return call()
    except WriteRefused as exc:
        raise _refused(exc) from None


def _refused(exc: WriteRefused) -> ApiError:
    headers = {"ETag": exc.etag} if exc.etag is not None else None
    return ApiError(exc.status, exc.code, exc.message, headers)


def _declared(request: Request) -> int | None:
    raw = request.headers.get("content-length")
    return int(raw) if raw is not None and raw.isascii() and raw.isdigit() else None


async def _body(request: Request, source: SourceConfig) -> bytes:
    """The request body, refused as soon as it passes the source's `max_file_bytes`."""
    chunks: list[bytes] = []
    size = 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > source.max_file_bytes:
            raise _refused(too_large(source))
        chunks.append(chunk)
    return b"".join(chunks)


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
