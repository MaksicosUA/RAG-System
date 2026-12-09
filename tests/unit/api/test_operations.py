"""How far a write has got, read from the manifest (ADR-014, `rag.api.operations`)."""

from typing import Any

import pytest

from rag.api.db import Operation, OperationStatus
from rag.api.models import DocumentInfo
from rag.api.operations import Progress, progress
from rag.ingest.manifest import JobRow

CHANGED = Progress("cancelled", "the file changed again before it was indexed")
GONE = Progress("cancelled", "the file went away before it was indexed")
WRITTEN_AT = "2026-12-09T10:00:00.400Z"


def op(status: OperationStatus = "written", error: str | None = None) -> Operation:
    return Operation(
        op_id="op",
        kind="write",
        source_id="articles",
        path="a.md",
        status=status,
        created_at=WRITTEN_AT,
        updated_at=WRITTEN_AT,
        content_hash="new",
        detail={},
        error=error,
    )


def doc(status: str, content_hash: str | None = "new", **extra: Any) -> DocumentInfo:
    fields: dict[str, Any] = {
        "source": "articles",
        "path": "a.md",
        "status": status,
        "content_hash": content_hash,
        "size": None if status == "missing" else 3,
        "modified_at": None,
        "doc_type": "markdown",
        "in_index": False,
        "chunks": 0,
        "indexed_at": None,
        "error": None,
        "skip_reason": None,
    }
    return DocumentInfo.model_validate(fields | extra)


def job(started_at: str, status: str = "running") -> JobRow:
    return JobRow("j", None, None, status, started_at, None, {}, None)  # type: ignore[arg-type]


@pytest.mark.parametrize("status", ["done", "failed", "cancelled", "awaiting_confirmation"])
def test_an_operation_that_is_not_followed_keeps_its_status(status: OperationStatus) -> None:
    assert progress(op(status, "why"), doc("indexed"), None) == Progress(status, "why")


@pytest.mark.parametrize(
    ("document", "expected"),
    [
        (doc("indexed"), Progress("done")),
        (doc("error", error="LoaderError: x"), Progress("failed", "LoaderError: x")),
        (doc("pending"), Progress("written")),
        (doc("pending", content_hash=None), Progress("written")),  # unreadable for a moment
        (
            doc("indexed", content_hash="later"),
            CHANGED,
        ),
        (
            doc("pending", content_hash="later"),
            CHANGED,
        ),
        (
            doc("error", content_hash="later"),
            CHANGED,
        ),
        (
            doc("missing", content_hash=None),
            GONE,
        ),
        (
            doc("pending", content_hash=None, size=None),
            GONE,
        ),
        (
            doc("skipped", skip_reason="too_large"),
            Progress("failed", "the source does not index the file: too_large"),
        ),
    ],
)
def test_a_written_operation_follows_its_document(
    document: DocumentInfo, expected: Progress
) -> None:
    assert progress(op(), document, None) == expected
    assert progress(op("indexing"), document, None).status == (
        "indexing" if expected.status == "written" else expected.status
    )


@pytest.mark.parametrize(
    ("last", "status"),
    [
        (job("2026-12-09T10:00:00Z"), "indexing"),  # the same second: may have seen the file
        (job("2026-12-09T10:00:05"), "indexing"),  # no zone: UTC
        (job("2026-12-09T09:59:59Z"), "written"),  # started before the write
        (job("2026-12-09T10:00:05Z", status="ok"), "written"),  # over, the file still pending
        (job("not a time"), "written"),
        (None, "written"),
    ],
)
def test_a_run_started_after_the_write_is_indexing_it(last: JobRow | None, status: str) -> None:
    assert progress(op(), doc("pending"), last).status == status


@pytest.mark.parametrize(
    "error",
    [
        "ProviderUnavailable: http://127.0.0.1:8081/embed: cannot connect",
        "StoreError: qdrant answered 503",
        "the write to the store did not finish; the next run redoes it",
    ],
)
def test_a_service_failure_is_retried_not_failed(error: str) -> None:
    # `rag watch` runs the document again once the service is back (ADR-008, ADR-013)
    assert progress(op(), doc("error", error=error), None) == Progress("written", error)
    running = job("2026-12-09T10:00:05Z")
    assert progress(op(), doc("error", error=error), running) == Progress("indexing", error)
    retried = op("written", error)
    assert progress(retried, doc("indexed"), None) == Progress("done")
    assert progress(retried, doc("pending"), None) == Progress("written", error)


def test_a_subclass_of_a_service_error_counts_as_one() -> None:
    from rag.core.errors import StoreError

    class StoreTimeout(StoreError):
        pass

    error = "StoreTimeout: no answer in 10 s"
    assert progress(op(), doc("error", error=error), None) == Progress("written", error)
    assert progress(op(), doc("error", error="LoaderError: StoreError"), None) == Progress(
        "failed", "LoaderError: StoreError"
    )
