"""How far an operation of the REST API has got (ADR-014, TS§11.5), read from the manifest.

The API only writes files; `rag watch` indexes them. A `write` operation remembers the sha256 of
the bytes it wrote and follows the document:

- `written`: the file is there, `rag watch` has not taken it yet;
- `indexing`: an ingest run started after the write is going on;
- `done`: the manifest holds these bytes (the document status is `indexed`);
- `failed`: the last ingest run failed on these bytes, or the source skips the file;
- `cancelled`: the file changed again, or went away, before it was indexed: a later change
  has its own operation.
"""

from dataclasses import dataclass
from datetime import UTC, datetime

from rag.api.db import Operation, OperationStatus
from rag.api.models import DocumentInfo
from rag.ingest.manifest import JobRow

FOLLOWED: frozenset[OperationStatus] = frozenset({"written", "indexing"})


@dataclass(frozen=True, slots=True)
class Progress:
    """The status an operation has now and why it failed or was cancelled."""

    status: OperationStatus
    error: str | None = None


def progress(op: Operation, doc: DocumentInfo, job: JobRow | None) -> Progress:
    """The status of a followed `write` operation, given its document now (`describe` with
    `hash_new=True`) and the last ingest run. Others keep theirs."""
    if op.status not in FOLLOWED:
        return Progress(op.status, op.error)
    if doc.status == "missing" or doc.size is None:
        return Progress("cancelled", "the file went away before it was indexed")
    if doc.status == "skipped":
        return Progress("failed", f"the source does not index the file: {doc.skip_reason}")
    if doc.content_hash is not None and doc.content_hash != op.content_hash:
        return Progress("cancelled", "the file changed again before it was indexed")
    if doc.status == "indexed":
        return Progress("done")
    if doc.status == "error":
        return Progress("failed", doc.error)
    if _running_since(job, op.created_at):
        return Progress("indexing")
    return Progress(op.status)


def _running_since(job: JobRow | None, created_at: str) -> bool:
    """An ingest run is going on that started after the write; job times have whole seconds."""
    if job is None or job.status != "running":
        return False
    try:
        started = datetime.fromisoformat(job.started_at)
        written = datetime.fromisoformat(created_at)
    except ValueError:
        return False
    if started.tzinfo is None:
        started = started.replace(tzinfo=UTC)
    return started >= written.replace(microsecond=0)
