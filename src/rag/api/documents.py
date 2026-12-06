"""The status of documents for the REST API (ADR-014, TS§11.5): the files of a source compared
with the manifest the way the ingest plan does it (TS§5.5).

- `indexed`: the manifest holds this content (same mtime and size, or the same sha256);
- `pending`: `rag watch` has yet to index it. A new or changed file, a failed one changed
  after the last ingest run, or a document whose file is gone or no longer indexable;
- `error`: the last ingest run failed on this file and it has not changed since;
- `skipped`: the file is there but the source does not index it (`skip_reason`, TS§5.1);
- `missing`: neither a file nor a document.

A source that is no longer in `sources.yaml` keeps its documents in the index until a rebuild:
they are reported from the manifest alone (`indexed` or `error`, no file).
"""

import hashlib
import os
import stat
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from rag.api.models import DocumentInfo
from rag.core.config import SourceConfig
from rag.ingest.manifest import DocRow, JobRow
from rag.ingest.scanner import ScanResult, SkipReason

Scanner = Callable[[SourceConfig], ScanResult]

# The times of `jobs` have whole seconds; a file changed in the second a run ended counts as
# seen by it, so a failure it settled is not shown as pending forever.
_JOB_TIME_RESOLUTION_S = 1.0


@dataclass(frozen=True, slots=True)
class OnDisk:
    """A file of a source; `skipped` says why the source does not index it, if it does not."""

    abs_path: Path
    size: int
    mtime: float
    skipped: SkipReason | None = None


def file_hash(path: Path) -> str | None:
    """sha256 of the file's bytes, read without following a symbolic link; None if it cannot
    be read (it went away or changed into something else)."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    except OSError:
        return None
    try:
        with os.fdopen(fd, "rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()
    except OSError:
        return None


def last_run(job: JobRow | None) -> float | None:
    """When the last ingest run saw the files: its end, or its start while it runs (epoch)."""
    if job is None:
        return None
    try:
        at = datetime.fromisoformat(job.finished_at or job.started_at)
    except ValueError:
        return None
    if at.tzinfo is None:
        at = at.replace(tzinfo=UTC)
    return at.timestamp() + _JOB_TIME_RESOLUTION_S


def on_disk(source: SourceConfig, scanned: ScanResult) -> dict[str, OnDisk]:
    """The files of a scan by path: those to index and those skipped (not pruned directories)."""
    files = {f.path: OnDisk(f.abs_path, f.size, f.mtime) for f in scanned.files}
    for s in scanned.skipped:
        if not s.path.endswith("/"):
            found = _stat(source.path / s.path, s.reason)
            if found is not None:
                files[s.path] = found
    return files


def disk_entry(source: SourceConfig, scanned: ScanResult, path: str) -> OnDisk | None:
    """The file of one path, also one under a directory the scan pruned; None if there is none."""
    found = on_disk(source, scanned).get(path)
    if found is not None:
        return found
    pruned: dict[str, SkipReason] = {
        s.path: s.reason for s in scanned.skipped if s.path.endswith("/")
    }
    parts = path.split("/")
    for i in range(1, len(parts)):
        reason = pruned.get("/".join(parts[:i]) + "/")
        if reason is not None:
            return _stat(source.path / path, reason)
    return None


def describe(
    source_id: str,
    path: str,
    disk: OnDisk | None,
    row: DocRow | None,
    seen: float | None,
    *,
    configured: bool = True,
    hash_new: bool = False,
) -> DocumentInfo:
    """The status of one document (module docstring). `seen` is `last_run`. The file is hashed
    when the manifest does not know its content: always for a changed file, for a new or a
    failed one only with `hash_new` (one document, not a list)."""
    in_index = row is not None and row.indexed_at is not None
    content_hash: str | None = None
    if not configured:
        status = "missing" if row is None else "indexed" if row.status == "ok" else "error"
    elif disk is None:
        status = "missing" if row is None else "pending"
    elif disk.skipped is not None:
        status = "skipped" if row is None else "pending"
    elif row is not None and row.status == "ok":
        same = (row.mtime, row.size) == (disk.mtime, disk.size)
        content_hash = row.content_hash if same else file_hash(disk.abs_path)
        status = "indexed" if content_hash == row.content_hash else "pending"
    else:
        if hash_new:
            content_hash = file_hash(disk.abs_path)
        changed = row is None or (seen is not None and disk.mtime > seen)
        status = "pending" if changed else "error"
    return DocumentInfo(
        source=source_id,
        path=path,
        status=status,
        content_hash=content_hash,
        size=disk.size if disk else None,
        modified_at=_iso(disk.mtime) if disk else None,
        doc_type=row.doc_type if row else None,
        in_index=in_index,
        chunks=row.chunk_count if row is not None and in_index else 0,
        indexed_at=row.indexed_at if row else None,
        error=row.error if row else None,
        skip_reason=disk.skipped if disk else None,
    )


def source_documents(
    source_id: str,
    source: SourceConfig | None,
    rows: Iterable[DocRow],
    seen: float | None,
    scanner: Scanner,
    prefix: str | None = None,
) -> list[DocumentInfo]:
    """Every document of a source (its files and its manifest rows) under `prefix`, by path."""
    by_path = {r.path: r for r in rows if r.source_id == source_id and _within(r.path, prefix)}
    if source is None:
        return [
            describe(source_id, path, None, row, seen, configured=False)
            for path, row in sorted(by_path.items())
        ]
    disk = {p: d for p, d in on_disk(source, scanner(source)).items() if _within(p, prefix)}
    return [
        describe(source_id, path, disk.get(path), by_path.get(path), seen)
        for path in sorted(disk.keys() | by_path.keys())
    ]


def source_ids(sources: Sequence[SourceConfig], rows: Iterable[DocRow]) -> list[str]:
    """Configured sources and those only the manifest still has, sorted: the list's order."""
    return sorted({s.id for s in sources} | {r.source_id for r in rows})


def _within(path: str, prefix: str | None) -> bool:
    return prefix is None or path == prefix or path.startswith(prefix + "/")


def _stat(path: Path, reason: SkipReason) -> OnDisk | None:
    try:
        st = path.lstat()
    except OSError:
        return None
    if stat.S_ISDIR(st.st_mode):
        return None
    return OnDisk(path, st.st_size, st.st_mtime, reason)


def _iso(mtime: float) -> str:
    return datetime.fromtimestamp(mtime, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
