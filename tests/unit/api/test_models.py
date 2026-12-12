"""Bodies of the version history and restore (T-305), deletion and locks (T-306),
callbacks (T-307)."""

import pytest
from pydantic import ValidationError

from rag.api.models import (
    CallbackInfo,
    ConfirmationInfo,
    DeletionItem,
    DocumentInfo,
    LockInfo,
    OperationInfo,
    ReplacedBy,
    RestoreRequest,
    VersionInfo,
    VersionList,
)


def test_a_restore_names_one_version() -> None:
    assert RestoreRequest.model_validate({"version": 3}).version == 3


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"version": 0},
        {"version": -1},
        {"version": "x"},
        {"version": 1, "extra": True},
        {"version": True},
        {"version": "3"},
        {"version": 2.0},
    ],
)
def test_a_restore_refuses_bad_bodies(body: dict) -> None:
    with pytest.raises(ValidationError):
        RestoreRequest.model_validate(body)


def test_a_history_is_sent_as_json() -> None:
    v1 = VersionInfo(
        version=1,
        content_hash="aa" * 32,
        size=5,
        modified_at=None,
        archived_at="2026-12-09T10:00:00.000Z",
        expires_at="2027-03-09T10:00:00.000Z",
        reason="replaced",
        operation_id="op1",
        replaced_by=ReplacedBy(path="y.md", content_hash="bb" * 32),
    )
    v2 = VersionInfo(
        version=2,
        content_hash="cc" * 32,
        size=10,
        modified_at="2026-12-10T10:00:00.000Z",
        archived_at="2026-12-10T10:00:00.000Z",
        expires_at="2027-03-10T10:00:00.000Z",
        reason="overwritten",
        operation_id=None,
        replaced_by=None,
    )
    data = VersionList(source="a", path="x.md", versions=[v1, v2]).model_dump(mode="json")
    expected = {
        "source": "a",
        "path": "x.md",
        "versions": [
            {
                "version": 1,
                "content_hash": "aa" * 32,
                "size": 5,
                "modified_at": None,
                "archived_at": "2026-12-09T10:00:00.000Z",
                "expires_at": "2027-03-09T10:00:00.000Z",
                "reason": "replaced",
                "operation_id": "op1",
                "replaced_by": {"path": "y.md", "content_hash": "bb" * 32},
            },
            {
                "version": 2,
                "content_hash": "cc" * 32,
                "size": 10,
                "modified_at": "2026-12-10T10:00:00.000Z",
                "archived_at": "2026-12-10T10:00:00.000Z",
                "expires_at": "2027-03-10T10:00:00.000Z",
                "reason": "overwritten",
                "operation_id": None,
                "replaced_by": None,
            },
        ],
    }
    assert data == expected


def test_a_confirmation_is_sent_as_json() -> None:
    data = ConfirmationInfo(
        confirmation_id="c1",
        operation_id="c1",
        status="awaiting_confirmation",
        source="a",
        prefix=None,
        total=2,
        documents=[DeletionItem(path="x.md", content_hash="aa" * 32, size=3)],
        created_at="2026-12-11T10:00:00.000Z",
        expires_at="2026-12-11T10:10:00.000Z",
    ).model_dump(mode="json")
    assert data == {
        "confirmation_id": "c1",
        "operation_id": "c1",
        "status": "awaiting_confirmation",
        "source": "a",
        "prefix": None,
        "total": 2,
        "documents": [{"path": "x.md", "content_hash": "aa" * 32, "size": 3}],
        "created_at": "2026-12-11T10:00:00.000Z",
        "expires_at": "2026-12-11T10:10:00.000Z",
    }


def test_a_lock_is_sent_as_json() -> None:
    assert LockInfo(source="a", path="x.md", locked=False, locked_at=None).model_dump(
        mode="json"
    ) == {
        "source": "a",
        "path": "x.md",
        "locked": False,
        "locked_at": None,
    }


def test_a_document_is_not_locked_unless_said() -> None:
    doc = DocumentInfo(
        source="a",
        path="x.md",
        status="indexed",
        content_hash=None,
        size=None,
        modified_at=None,
        doc_type=None,
        in_index=True,
        chunks=1,
        indexed_at=None,
        error=None,
        skip_reason=None,
    )
    assert doc.locked is False
    fields = doc.model_dump() | {"locked": True}
    assert DocumentInfo.model_validate(fields).locked is True


def test_a_callback_is_sent_as_json() -> None:
    assert CallbackInfo(
        url="http://localhost:5678/webhook/rag", status="failed", attempts=4, last_error="HTTP 500"
    ).model_dump(mode="json") == {
        "url": "http://localhost:5678/webhook/rag",
        "status": "failed",
        "attempts": 4,
        "next_attempt_at": None,
        "last_error": "HTTP 500",
    }


def test_a_callback_status_is_one_of_three() -> None:
    with pytest.raises(ValidationError):
        CallbackInfo(url="http://localhost/x", status="sent", attempts=0)  # type: ignore[arg-type]


def test_an_operation_has_no_callback_unless_given() -> None:
    info = OperationInfo(
        operation_id="op",
        kind="write",
        source="a",
        path="x.md",
        status="done",
        finished=True,
        content_hash=None,
        created_at="t",
        updated_at="t",
        error=None,
        waiting_for=None,
        detail={},
    )
    assert info.callback is None
    assert info.model_dump(mode="json")["callback"] is None
    with_callback = info.model_copy(
        update={"callback": CallbackInfo(url="http://localhost/x", status="pending", attempts=0)}
    )
    assert with_callback.model_dump(mode="json")["callback"] == {
        "url": "http://localhost/x",
        "status": "pending",
        "attempts": 0,
        "next_attempt_at": None,
        "last_error": None,
    }
