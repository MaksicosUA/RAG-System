"""Operations brought up to date from the manifest, the old path of a replace moved into the
archive, and archived versions removed once they expire (ADR-014, TS§11.5).

The routes call `Tracker.follow` for one operation. `housekeeping` runs next to the server and
does the same for every unfinished operation, so a replace ends even if nobody asks about it,
removes the versions older than `api.archive_days` and sends the callbacks that are due
(`rag.api.callbacks`).

A replace (`PUT …/{new}?replaces={old}`) follows the new path like a write. Once the new one is
indexed, the old file goes into the archive (its version and `detail.old = "archived"` are
recorded first) and is deleted; the operation is `done` when `rag watch` has dropped it from the
index. A new version that fails or is cancelled leaves the old one alone; an old file that
changed since the request is kept and the operation `failed`; so is a locked one.

A deletion (`rag.api.deletes`) waiting for its confirmation expires after `CONFIRM_TTL_S`. Once
carried out, its documents are dropped from the index by an ingest of only their path
(`ApiContext.unindex`), tried again every round while the ingest is busy or a service is down;
it is `done` when the manifest has none of them left.
"""

import asyncio
import logging
from contextlib import suppress
from typing import Any

from rag.api.callbacks import Courier
from rag.api.context import PREFIX, ApiContext
from rag.api.db import Operation, OperationStatus, utc_now
from rag.api.deletes import expires_at
from rag.api.documents import describe, disk_entry, last_run
from rag.api.models import DocumentInfo
from rag.api.operations import FOLLOWED, Progress, progress
from rag.api.writes import Archive, WriteRefused, remove_document
from rag.core.config import SourceConfig
from rag.ingest.manifest import DocRow, JobRow, Manifest
from rag.ingest.scanner import ScanResult
from rag.mcp_server.wiring import state_db

log = logging.getLogger(__name__)

FOLLOW_EVERY_S = 5.0
EXPIRE_EVERY_S = 3600.0
_KEPT_UP: tuple[OperationStatus, ...] = (*sorted(FOLLOWED), "awaiting_confirmation")


class _Snapshot:
    """The manifest read once, each source scanned at most once: one sweep over many
    operations costs one scan per source, not one per operation."""

    def __init__(self, ctx: ApiContext) -> None:
        self._ctx = ctx
        with Manifest.read_only(state_db(ctx.settings)) as manifest:
            self.rows: dict[tuple[str, str], DocRow] = {
                (r.source_id, r.path): r for r in manifest.documents()
            }
            self.job: JobRow | None = manifest.last_job()
        self._scans: dict[str, ScanResult] = {}

    def document(self, source_id: str, path: str) -> DocumentInfo:
        row = self.rows.get((source_id, path))
        source = self.source(source_id)
        if source is None:
            return describe(source_id, path, None, row, None, configured=False)
        if source_id not in self._scans:
            self._scans[source_id] = self._ctx.scanner(source)
        disk = disk_entry(source, self._scans[source_id], path)
        return describe(source_id, path, disk, row, last_run(self.job), hash_new=True)

    def source(self, source_id: str) -> SourceConfig | None:
        return next((s for s in self._ctx.sources if s.id == source_id), None)


class Tracker:
    """Brings operations up to date and keeps the archive (module docstring)."""

    def __init__(self, ctx: ApiContext) -> None:
        self._ctx = ctx
        self.archive = Archive(ctx.settings.data_dir / "archive")

    async def follow(self, op: Operation, wait: float) -> Operation:
        """`op` brought up to date, then again every `poll_s` until it finishes or `wait`
        (at most `api.max_wait_s`) runs out."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + min(wait, self._ctx.settings.api.max_wait_s)
        op = await asyncio.to_thread(self.refresh, op)
        while op.status in FOLLOWED and (left := deadline - loop.time()) > 0:
            await asyncio.sleep(min(self._ctx.poll_s, left))
            op = await asyncio.to_thread(self.refresh, op)
        return op

    def refresh(self, op: Operation, snapshot: _Snapshot | None = None) -> Operation:
        """`op` with the status the manifest gives it now (stored if it changed); a replace
        whose new path is indexed also moves its old path into the archive; a deletion leaves
        the index or its confirmation expires."""
        if op.kind == "delete":
            if op.status not in _KEPT_UP or op.source_id is None:
                return op
            now = self._deletion(op, snapshot)
        elif op.status not in FOLLOWED or op.source_id is None or op.path is None:
            return op
        else:
            snap = snapshot or _Snapshot(self._ctx)
            now = progress(op, snap.document(op.source_id, op.path), snap.job)
            if op.kind == "replace" and (now.status == "done" or "old" in op.detail):
                # once the old path is archived, only its leaving the index is waited for
                op, now = self._finish_replace(op, snap)
        if (now.status, now.error) == (op.status, op.error):
            return op
        return self._ctx.db.set_status(op.op_id, now.status, error=now.error)

    def follow_pending(self) -> int:
        """Bring every unfinished operation up to date; how many there were."""
        ops = [op for _, op in self._ctx.db.operations(statuses=list(_KEPT_UP), limit=1000)]
        if ops:
            snap = _Snapshot(self._ctx)
            for op in ops:
                self.refresh(op, snap)
        return len(ops)

    def expire(self, now: str | None = None) -> int:
        """Remove the versions whose time in the archive is over (and their bytes once no
        version needs them); each one goes to the audit log. How many were removed."""
        at = now or utc_now()
        removed = 0
        with self._ctx.write_lock:  # no version is written down meanwhile
            while batch := self._ctx.db.expired_versions(at, limit=500):
                for version in batch:
                    self._ctx.db.delete_version(version.id)
                    if self._ctx.db.hash_in_use(version.content_hash):
                        fate = "its bytes are kept: still used"
                    elif self.archive.remove(version.content_hash):
                        fate = "its bytes were removed"
                    else:
                        fate = "its bytes were already gone"
                    what = f"archived version {version.id} ({version.content_hash})"
                    detail = f"{what} expired; {fate}"
                    self._ctx.db.audit(
                        method="EXPIRE",
                        path=f"{PREFIX}/documents/{version.source_id}/{version.path}",
                        status=200,
                        client="rag serve",
                        op_id=version.op_id,
                        detail=detail,
                    )
                    log.info("api: %s/%s: %s", version.source_id, version.path, detail)
                    removed += 1
        return removed

    def _deletion(self, op: Operation, snapshot: _Snapshot | None) -> Progress:
        if op.status == "awaiting_confirmation":
            if self._ctx.db.now() >= expires_at(op):
                return Progress("expired", "not confirmed in time; nothing was deleted")
            return Progress(op.status)
        snap = snapshot or _Snapshot(self._ctx)
        source = snap.source(op.source_id or "")
        left = self._in_index(op, snap, source)
        if left and source is not None and self._ctx.unindex is not None:
            try:
                self._ctx.unindex(source, op.detail.get("prefix"))
            except Exception as exc:  # busy, or a service is down: the next round tries again
                return Progress("indexing", f"leaving the index: {type(exc).__name__}: {exc}")
            left = self._in_index(op, _Snapshot(self._ctx), source)
        if left:
            return Progress("indexing", op.error)
        kept = op.detail.get("kept") or []
        return Progress("done", f"{len(kept)} changed meanwhile and were kept" if kept else None)

    def _in_index(self, op: Operation, snap: _Snapshot, source: SourceConfig | None) -> list[str]:
        """Deleted paths the manifest still has, unless written again since."""
        removed: list[str] = op.detail.get("removed") or []
        return [
            p
            for p in removed
            if (op.source_id, p) in snap.rows and (source is None or not (source.path / p).exists())
        ]

    def _finish_replace(self, op: Operation, snap: _Snapshot) -> tuple[Operation, Progress]:
        """The new path is indexed: archive and delete the old one, then wait for `rag watch`
        to drop it from the index."""
        old = str(op.detail.get("replaces"))
        state = op.detail.get("old")
        source = snap.source(op.source_id or "")
        if source is None:
            return op, Progress("failed", f"the source {op.source_id!r} is not configured")
        if state is None:
            try:
                op = self._archive_old(op, source, old)
            except WriteRefused as exc:
                return op, Progress("failed", f"`{old}` was kept: {exc.message}")
            snap = _Snapshot(self._ctx)  # the old file is gone now
        elif state == "archived":  # written down, but the file may still be there (a crash)
            with self._ctx.write_lock, suppress(WriteRefused):  # other bytes: a later change
                if remove_document(
                    source.path,
                    old,
                    archive=self.archive,
                    expected=str(op.detail.get("replaces_hash")),
                    record=lambda _: None,
                ):
                    snap = _Snapshot(self._ctx)
        doc = snap.document(source.id, old)
        if doc.status == "missing" or doc.size is not None:  # dropped, or written again since
            return op, Progress("done")
        return op, Progress("indexing", op.error)

    def _archive_old(self, op: Operation, source: SourceConfig, old: str) -> Operation:
        recorded = op

        def record(previous: Any) -> None:
            nonlocal recorded
            recorded = self._ctx.db.record_replaced(
                op.op_id,
                path=old,
                previous=previous,
                keep_days=self._ctx.settings.api.archive_days,
                detail=_with(op.detail, old="archived"),
            )

        with self._ctx.write_lock:
            fresh = self._ctx.db.operation(op.op_id)
            if fresh is not None and "old" in fresh.detail:  # the other caller was first
                return fresh
            if self._ctx.db.lock_of(source.id, old) is not None:  # locked after the request
                raise WriteRefused(423, "locked", f"`{old}` is locked")
            removed = remove_document(
                source.path,
                old,
                archive=self.archive,
                expected=str(op.detail.get("replaces_hash")),
                record=record,
            )
            if removed is None and recorded is op:  # nothing to archive: it went away
                recorded = self._ctx.db.set_status(
                    op.op_id, op.status, error=op.error, detail=_with(op.detail, old="gone")
                )
        return recorded


async def housekeeping(
    tracker: Tracker,
    courier: Courier | None = None,
    *,
    follow_every_s: float = FOLLOW_EVERY_S,
    expire_every_s: float = EXPIRE_EVERY_S,
) -> None:
    """Until cancelled: unfinished operations every `follow_every_s`, then the callbacks that
    are due; expired versions at the start and every `expire_every_s`. A failure is logged and
    tried again next round."""
    loop = asyncio.get_running_loop()
    next_expiry = loop.time()
    while True:
        try:
            if loop.time() >= next_expiry:
                await asyncio.to_thread(tracker.expire)
                next_expiry = loop.time() + expire_every_s
            await asyncio.to_thread(tracker.follow_pending)
            if courier is not None:
                await courier.deliver_due()
        except Exception as exc:  # the disk, api.db or the manifest: try again next round
            log.warning("api: housekeeping failed: %s", exc)
        await asyncio.sleep(follow_every_s)


def _with(detail: dict[str, Any], **changes: Any) -> dict[str, Any]:
    return {**detail, **changes}
