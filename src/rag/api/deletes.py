"""Deleting documents through the REST API (ADR-014 §4, TS§11.5).

A deletion is an operation of kind `delete`. It lists the documents it removes, each with the
sha256 its file had when the deletion was asked for, and waits in `awaiting_confirmation`
(`POST /api/confirmations/{id}`) for `CONFIRM_TTL_S`; a source with `api.delete: allow` has one
document deleted at once. Carried out, every file still having its listed bytes is copied into
the archive (a version with reason `deleted`), deleted and written to the audit log; the
operation then waits in `indexing` until the documents are out of the index
(`rag.api.tracking`).

Nothing is deleted when a listed document is locked or changed since it was listed: the
confirmation is cancelled and has to be asked for again. Only sources with `api.write: true`
delete, and never one with `api.delete: never`.
"""

from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

from rag.api.context import PREFIX, ApiContext
from rag.api.db import Operation, db_time
from rag.api.documents import Scanner
from rag.api.writes import Archive, WriteRefused, current_hash, remove_document
from rag.core.config import SourceConfig

CONFIRM_TTL_S = 600  # ADR-014: a confirmation is carried out within 10 minutes
SHOWN = 1000  # documents listed in an answer; `total` counts all of them

_TIME_FORMAT = "%Y-%m-%dT%H:%M:%S.%f"


def check_deletable(source: SourceConfig) -> None:
    """Refuse a source the API may not delete from: no `api.write`, or `api.delete: never`."""
    if not source.api.write:
        raise WriteRefused(
            403,
            "write_not_allowed",
            f"source {source.id!r} does not allow writes (api.write), so nor deletions",
        )
    if source.api.delete == "never":
        raise WriteRefused(
            403, "delete_not_allowed", f"source {source.id!r} never deletes (api.delete: never)"
        )


def documents_under(
    source: SourceConfig, scanner: Scanner, prefix: str | None
) -> list[dict[str, Any]]:
    """The files the source indexes in the file or folder `prefix` (None: all of them), by
    path, each with its sha256 and size. A source folder that is not there raises."""
    found: list[dict[str, Any]] = []
    for file in scanner(source).files:
        if prefix is not None and file.path != prefix and not file.path.startswith(prefix + "/"):
            continue
        try:
            content_hash = current_hash(source.path, file.path)
        except WriteRefused:  # a link put there since the scan: not a document
            continue
        if content_hash is not None:
            found.append({"path": file.path, "content_hash": content_hash, "size": file.size})
    return found


def locked_among(ctx: ApiContext, source_id: str, paths: list[str]) -> list[str]:
    """The paths among `paths` that are locked, by path."""
    wanted = set(paths)
    return [lock.path for lock in ctx.db.locks(source_id) if lock.path in wanted]


def refuse_locked(ctx: ApiContext, source_id: str, paths: list[str]) -> None:
    """`WriteRefused` 423 naming the locked documents among `paths`, if any."""
    locked = locked_among(ctx, source_id, paths)
    if locked:
        raise WriteRefused(
            423, "locked", f"{len(locked)} locked: {_listed(locked)}; unlock them first"
        )


def ask(
    ctx: ApiContext, source: SourceConfig, prefix: str | None, documents: list[Any]
) -> Operation:
    """Record a deletion of `documents` waiting for its confirmation."""
    return ctx.db.add_operation(
        "delete",
        status="awaiting_confirmation",
        source_id=source.id,
        path=prefix,
        detail={"prefix": prefix, "total": len(documents), "documents": documents},
    )


def expires_at(op: Operation) -> str:
    """When the confirmation of deletion `op` runs out."""
    created = datetime.strptime(op.created_at[:-1], _TIME_FORMAT).replace(tzinfo=UTC)
    return db_time(created + timedelta(seconds=CONFIRM_TTL_S))


def carry_out(
    ctx: ApiContext,
    archive: Archive,
    op: Operation,
    *,
    client: str | None,
    remote: str | None,
) -> Operation:
    """Delete the documents of `op` (still in the status it has) and leave it `indexing`.
    `WriteRefused` and nothing deleted if it is no longer waiting, its source may not delete,
    a document is locked or changed since it was listed; the operation is then cancelled,
    except when it was not waiting any more."""
    with ctx.write_lock:  # no write, lock or other deletion in between
        fresh = ctx.db.operation(op.op_id)
        if fresh is None or fresh.status != op.status:
            raise WriteRefused(
                409,
                "not_pending",
                f"the deletion is {fresh.status if fresh else 'gone'}; nothing was done",
            )
        try:
            return _carry_out(ctx, archive, fresh, client=client, remote=remote)
        except WriteRefused as exc:
            ctx.db.set_status(op.op_id, "cancelled", error=exc.message)
            raise


def _carry_out(
    ctx: ApiContext,
    archive: Archive,
    op: Operation,
    *,
    client: str | None,
    remote: str | None,
) -> Operation:
    source = next((s for s in ctx.sources if s.id == op.source_id), None)
    if source is None:
        raise WriteRefused(404, "not_found", f"no source {op.source_id!r} any more")
    check_deletable(source)
    documents: list[dict[str, Any]] = op.detail["documents"]
    paths = [d["path"] for d in documents]
    refuse_locked(ctx, source.id, paths)
    changed = [
        d["path"]
        for d in documents
        if (now := current_hash(source.path, d["path"])) is not None and now != d["content_hash"]
    ]
    if changed:
        raise WriteRefused(
            409,
            "changed_since_confirmation",
            f"{len(changed)} changed since the deletion was asked for: {_listed(changed)}; "
            "nothing was deleted, ask again",
        )
    removed: list[str] = []
    gone: list[str] = []
    kept: list[str] = []
    for doc in documents:
        path = doc["path"]
        version: list[int] = []
        try:
            archived = remove_document(
                source.path,
                path,
                archive=archive,
                expected=doc["content_hash"],
                record=_recorder(ctx, op, source.id, path, version),
            )
        except WriteRefused:  # changed by someone else in the last moment: kept
            kept.append(path)
            continue
        if archived is None:
            gone.append(path)
            continue
        removed.append(path)
        ctx.db.audit(
            method="DELETE",
            path=f"{PREFIX}/documents/{source.id}/{path}",
            status=200,
            client=client,
            remote=remote,
            op_id=op.op_id,
            detail=f"moved into the archive as version {version[0]}",
        )
    error = f"{len(kept)} changed meanwhile and were kept: {_listed(kept)}" if kept else None
    return ctx.db.set_status(
        op.op_id,
        "indexing",
        error=error,
        detail={**op.detail, "removed": removed, "gone": gone, "kept": kept},
    )


def _recorder(
    ctx: ApiContext, op: Operation, source_id: str, path: str, version: list[int]
) -> Callable[[Any], None]:
    def record(previous: Any) -> None:
        version.append(
            ctx.db.record_deleted(
                op.op_id,
                source_id=source_id,
                path=path,
                previous=previous,
                keep_days=ctx.settings.api.archive_days,
            )
        )

    return record


def _listed(paths: list[str], shown: int = 10) -> str:
    head = ", ".join(f"`{p}`" for p in paths[:shown])
    return head + (f" and {len(paths) - shown} more" if len(paths) > shown else "")
