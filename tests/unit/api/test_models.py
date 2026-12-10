"""Bodies of the version history and restore (T-305)."""

import pytest
from pydantic import ValidationError

from rag.api.models import ReplacedBy, RestoreRequest, VersionInfo, VersionList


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
