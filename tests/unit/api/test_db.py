"""`data/api.db` (ADR-014): migrations, operations, audit."""

import sqlite3
from pathlib import Path

import pytest

from rag.api.db import SCHEMA_VERSION, ApiDb, ApiDbError


def test_a_new_database_gets_the_current_schema(tmp_path: Path) -> None:
    db = ApiDb.open(tmp_path / "data" / "api.db")
    assert db.schema_version() == SCHEMA_VERSION == 1
    db.close()
    again = ApiDb.open(tmp_path / "data" / "api.db")  # reopening migrates nothing
    assert again.schema_version() == 1
    again.close()


def test_a_newer_schema_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "api.db"
    ApiDb.open(path).close()
    raw = sqlite3.connect(path)
    raw.execute("UPDATE meta SET value = '99' WHERE key = 'schema_version'")
    raw.commit()
    raw.close()
    with pytest.raises(ApiDbError, match="schema version 99, this code knows 1"):
        ApiDb.open(path)


def test_a_file_that_is_not_a_database_is_an_api_db_error(tmp_path: Path) -> None:
    path = tmp_path / "api.db"
    path.write_text("not a database at all, just text that is long enough")
    with pytest.raises(ApiDbError, match="cannot use"):
        ApiDb.open(path)


def test_operations_move_through_their_states(tmp_path: Path) -> None:
    times = iter(f"2026-12-06T10:00:0{i}.000Z" for i in range(9))
    db = ApiDb.open(tmp_path / "api.db", now=lambda: next(times))
    op = db.add_operation(
        "put", status="written", source_id="a", path="x.md", content_hash="h", detail={"n": 1}
    )
    assert (op.status, op.created_at, op.detail) == (
        "written",
        "2026-12-06T10:00:00.000Z",
        {"n": 1},
    )
    assert db.pending_operations() == 1
    moved = db.set_status(op.op_id, "failed", error="LoaderError: broken")
    assert (moved.status, moved.error, moved.updated_at) == (
        "failed", "LoaderError: broken", "2026-12-06T10:00:01.000Z",
    )  # fmt: skip
    assert db.operation(op.op_id) == moved
    assert db.pending_operations() == 0
    assert db.operation("missing") is None
    with pytest.raises(KeyError):
        db.set_status("missing", "done")
    db.close()


def test_the_audit_log_reads_from_a_time_on(tmp_path: Path) -> None:
    times = iter(f"2026-12-06T10:00:0{i}.000Z" for i in range(9))
    db = ApiDb.open(tmp_path / "api.db", now=lambda: next(times))
    for status in (401, 200, 404):
        db.audit(method="PUT", path="/api/x", status=status, client="n8n", remote="127.0.0.1")
    assert [e.status for e in db.audit_entries()] == [401, 200, 404]
    assert [e.status for e in db.audit_entries(since="2026-12-06T10:00:01.000Z")] == [200, 404]
    assert [e.status for e in db.audit_entries(limit=1)] == [401]
    assert [e.status for e in db.audit_entries(after=1)] == [200, 404]  # ids above 1
    assert [e.id for e in db.audit_entries(since="2026-12-06T10:00:01.000Z", after=2)] == [3]
    db.close()
