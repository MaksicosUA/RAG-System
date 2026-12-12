"""`data/api.db` (ADR-014): migrations, operations, audit."""

import sqlite3
import threading
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import pytest

from rag.api.db import (
    _SCHEMA_V1,
    MIGRATIONS,
    SCHEMA_VERSION,
    ApiDb,
    ApiDbError,
    ArchivedVersion,
    Callback,
    Lock,
    db_time,
)


def test_a_new_database_gets_the_current_schema(tmp_path: Path) -> None:
    db = ApiDb.open(tmp_path / "data" / "api.db")
    assert db.schema_version() == SCHEMA_VERSION == 4
    db.close()
    again = ApiDb.open(tmp_path / "data" / "api.db")  # reopening migrates nothing
    assert again.schema_version() == 4
    again.close()


def test_a_version_1_database_is_migrated_and_keeps_its_rows(tmp_path: Path) -> None:
    path = tmp_path / "api.db"
    raw = sqlite3.connect(path)
    raw.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    MIGRATIONS[0](raw)
    raw.execute("INSERT INTO meta VALUES ('schema_version', '1')")
    raw.execute(
        "INSERT INTO operations (op_id, kind, status, created_at, updated_at) "
        "VALUES ('old', 'write', 'done', 't', 't')"
    )
    raw.commit()
    raw.close()
    assert "versions" not in _SCHEMA_V1
    db = ApiDb.open(path)
    assert db.schema_version() == 4
    old = db.operation("old")
    assert old is not None and old.status == "done"
    assert db.versions("a", "x.md") == []
    assert db.locks("a") == []
    db.close()


def test_a_newer_schema_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "api.db"
    ApiDb.open(path).close()
    raw = sqlite3.connect(path)
    raw.execute("UPDATE meta SET value = '99' WHERE key = 'schema_version'")
    raw.commit()
    raw.close()
    with pytest.raises(ApiDbError, match="schema version 99, this code knows 4"):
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


def test_a_write_and_the_version_it_replaced_are_recorded_together(tmp_path: Path) -> None:
    db = ApiDb.open(tmp_path / "api.db", now=lambda: "2026-12-09T10:00:00.250Z")
    old = ArchivedVersion("aa" * 32, 7, "2026-12-01T08:00:00.000Z")
    op = db.record_write(
        source_id="a", path="x.md", content_hash="bb" * 32, previous=old, keep_days=90,
        detail={"created": False},
    )  # fmt: skip
    assert (op.kind, op.status, op.content_hash, op.detail) == (
        "write", "written", "bb" * 32, {"created": False},
    )  # fmt: skip
    [version] = db.versions("a", "x.md")
    assert (version.content_hash, version.size, version.modified_at) == (
        "aa" * 32, 7, "2026-12-01T08:00:00.000Z",
    )  # fmt: skip
    assert (version.archived_at, version.expires_at) == (
        "2026-12-09T10:00:00.250Z", "2027-03-09T10:00:00.250Z",
    )  # fmt: skip
    assert (version.reason, version.op_id) == ("overwritten", op.op_id)
    new = db.record_write(
        source_id="a", path="y.md", content_hash="cc" * 32, previous=None, keep_days=90
    )
    assert db.versions("a", "y.md") == []
    assert db.operation(new.op_id) == new
    assert db.versions("b", "x.md") == []
    db.close()


def test_a_failed_record_leaves_neither_row(tmp_path: Path) -> None:
    db = ApiDb.open(tmp_path / "api.db")
    old = ArchivedVersion("aa" * 32, 7, None)
    with pytest.raises(OverflowError):
        db.record_write(source_id="a", path="x.md", content_hash="h", previous=old, keep_days=10**9)
    assert db.pending_operations() == 0
    assert db.versions("a", "x.md") == []
    db.close()


def test_versions_are_newest_first(tmp_path: Path) -> None:
    db = ApiDb.open(tmp_path / "api.db")
    for i in range(3):
        db.record_write(
            source_id="a",
            path="x.md",
            content_hash=f"{i}",
            previous=ArchivedVersion(f"old{i}", i, None),
            keep_days=1,
        )
    assert [v.content_hash for v in db.versions("a", "x.md")] == ["old2", "old1", "old0"]
    db.close()


def test_db_time_is_utc_with_milliseconds() -> None:
    kyiv = timezone(timedelta(hours=2))
    assert db_time(datetime(2026, 12, 9, 12, 0, 0, 123456, tzinfo=kyiv)) == (
        "2026-12-09T10:00:00.123Z"
    )
    assert db_time(datetime(2026, 12, 9, 10, 0, 0)) == "2026-12-09T10:00:00.000Z"
    assert db_time(datetime(2026, 12, 9, 10, 0, 0, tzinfo=UTC)) == "2026-12-09T10:00:00.000Z"


def test_threads_can_share_the_database(tmp_path: Path) -> None:
    db = ApiDb.open(tmp_path / "api.db")
    errors: list[BaseException] = []

    def work() -> None:
        try:
            for _ in range(50):
                db.record_write(
                    source_id="a",
                    path="x.md",
                    content_hash="h",
                    previous=ArchivedVersion("o", 1, None),
                    keep_days=1,
                )
                db.audit(method="PUT", path="/api/x", status=202)
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=work) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    assert len(db.versions("a", "x.md")) == 200
    assert len(db.audit_entries(limit=1000)) == 200
    db.close()


def test_operations_are_listed_oldest_first_with_filters(tmp_path: Path) -> None:
    times = iter(f"2026-12-09T10:00:0{i}.000Z" for i in range(1, 6))
    db = ApiDb.open(tmp_path / "api.db", now=lambda: next(times))
    ops = [
        db.add_operation("write", status="written", source_id="a", path=f"{i}.md") for i in range(3)
    ]
    db.set_status(ops[2].op_id, "done")

    all_ops = db.operations()
    assert len(all_ops) == 3
    assert [op.op_id for _, op in all_ops] == [ops[0].op_id, ops[1].op_id, ops[2].op_id]
    rowids = [rowid for rowid, _ in all_ops]
    assert rowids == sorted(rowids) and len(set(rowids)) == 3

    first_rowid = all_ops[0][0]
    assert len(db.operations(after=first_rowid)) == 2
    assert [op.op_id for _, op in db.operations(after=first_rowid)] == [ops[1].op_id, ops[2].op_id]

    assert len(db.operations(limit=1)) == 1
    assert db.operations(limit=1)[0][1].op_id == ops[0].op_id

    assert len(db.operations(since="2026-12-09T10:00:02.000Z")) == 2
    since = db.operations(since="2026-12-09T10:00:02.000Z")
    assert [op.op_id for _, op in since] == [ops[1].op_id, ops[2].op_id]

    assert len(db.operations(statuses=["done"])) == 1
    assert db.operations(statuses=["done"])[0][1].op_id == ops[2].op_id
    assert len(db.operations(statuses=[])) == 3
    assert len(db.operations(statuses=None)) == 3

    db.close()


def test_a_restore_is_recorded_with_its_kind(tmp_path: Path) -> None:
    db = ApiDb.open(tmp_path / "api.db", now=lambda: "2026-12-09T10:00:00.000Z")
    old = ArchivedVersion("aa" * 32, 7, "2026-12-01T08:00:00.000Z")
    op = db.record_write(
        source_id="a",
        path="x.md",
        content_hash="bb" * 32,
        previous=old,
        keep_days=90,
        kind="restore",
    )
    assert op.kind == "restore"
    assert op.status == "written"
    [version] = db.versions("a", "x.md")
    assert version.reason == "overwritten"
    db.close()


def test_a_replaced_version_and_the_new_detail_are_recorded_together(tmp_path: Path) -> None:
    times = iter(["2026-12-09T10:00:00.000Z", "2026-12-09T10:00:01.000Z"])
    db = ApiDb.open(tmp_path / "api.db", now=lambda: next(times))
    op = db.record_write(
        source_id="a",
        path="new.md",
        content_hash="cc" * 32,
        previous=None,
        keep_days=90,
    )
    replaced = db.record_replaced(
        op.op_id,
        path="old.md",
        previous=ArchivedVersion("aa" * 32, 5, None),
        keep_days=90,
        detail={"old": "archived"},
    )
    assert replaced.detail == {"old": "archived"}
    assert replaced.updated_at == "2026-12-09T10:00:01.000Z"
    [version] = db.versions("a", "old.md")
    assert version.reason == "replaced"
    assert version.op_id == op.op_id
    assert version.archived_at == "2026-12-09T10:00:01.000Z"
    assert version.expires_at == "2027-03-09T10:00:01.000Z"
    assert db.versions("a", "new.md") == []
    db.close()


def test_replacing_for_an_unknown_operation_records_nothing(tmp_path: Path) -> None:
    db = ApiDb.open(tmp_path / "api.db")
    with pytest.raises(KeyError):
        db.record_replaced(
            "missing",
            path="old.md",
            previous=ArchivedVersion("aa" * 32, 5, None),
            keep_days=90,
            detail={},
        )
    assert db.versions("a", "old.md") == []
    op = db.add_operation("write", status="written", source_id="a", path="x.md", detail={"n": 1})
    with pytest.raises(OverflowError):
        db.record_replaced(
            op.op_id,
            path="old.md",
            previous=ArchivedVersion("aa" * 32, 5, None),
            keep_days=10**9,
            detail={},
        )
    assert db.versions("a", "old.md") == []
    kept = db.operation(op.op_id)
    assert kept is not None
    assert kept.detail == {"n": 1}
    db.close()


def test_a_status_can_replace_the_detail(tmp_path: Path) -> None:
    times = iter(
        ["2026-12-09T10:00:00.000Z", "2026-12-09T10:00:01.000Z", "2026-12-09T10:00:02.000Z"]
    )
    db = ApiDb.open(tmp_path / "api.db", now=lambda: next(times))
    op = db.add_operation("write", status="written", source_id="a", path="x.md", detail={"n": 1})
    moved = db.set_status(op.op_id, "indexing")
    assert moved.detail == {"n": 1}
    moved = db.set_status(op.op_id, "done", detail={"n": 2})
    assert moved.detail == {"n": 2}
    kept = db.operation(op.op_id)
    assert kept is not None
    assert kept.detail == {"n": 2}
    db.close()


def test_expired_versions_are_found_by_time_and_removed_one_by_one(tmp_path: Path) -> None:
    times = iter(
        ["2026-12-09T10:00:00.000Z", "2026-12-09T10:00:01.000Z", "2026-12-09T10:00:02.000Z"]
    )
    db = ApiDb.open(tmp_path / "api.db", now=lambda: next(times))
    for i, (h, k) in enumerate([("h1", 1), ("h2", 2), ("h2", 3)]):
        db.record_write(
            source_id="a",
            path="x.md",
            content_hash=f"new{i}",
            previous=ArchivedVersion(h, 5, None),
            keep_days=k,
        )
    v3, v2, v1 = db.versions("a", "x.md")
    assert [v.content_hash for v in (v1, v2, v3)] == ["h1", "h2", "h2"]
    assert db.expired_versions("2026-12-10T10:00:00.000Z") == [v1]
    assert db.expired_versions("2026-12-10T09:59:59.999Z") == []
    assert db.expired_versions("2026-12-13T00:00:00.000Z") == [v1, v2, v3]
    assert db.expired_versions("2026-12-13T00:00:00.000Z", limit=1) == [v1]
    assert db.version(v1.id) == v1
    assert db.version(999) is None
    assert db.hash_in_use("h1") is True
    assert db.delete_version(v1.id) is True
    assert db.delete_version(v1.id) is False
    assert db.hash_in_use("h1") is False
    assert db.hash_in_use("h2") is True
    assert db.delete_version(v2.id) is True
    assert db.hash_in_use("h2") is True
    db.close()


def test_versions_of_one_document_do_not_leak_into_another(tmp_path: Path) -> None:
    db = ApiDb.open(tmp_path / "api.db", now=lambda: "2026-12-09T10:00:00.000Z")
    db.record_write(
        source_id="a",
        path="x.md",
        content_hash="h",
        previous=ArchivedVersion("o", 1, None),
        keep_days=1,
    )
    assert db.versions("a", "y.md") == []
    assert db.versions("b", "x.md") == []
    [v] = db.expired_versions("2026-12-10T10:00:00.000Z")
    assert v.source_id == "a"
    assert v.path == "x.md"
    db.close()


def test_a_version_2_database_gets_locks(tmp_path: Path) -> None:
    path = tmp_path / "api.db"
    raw = sqlite3.connect(path)
    raw.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    MIGRATIONS[0](raw)
    MIGRATIONS[1](raw)
    raw.execute("INSERT INTO meta VALUES ('schema_version', '2')")
    raw.execute(
        "INSERT INTO versions (source_id, path, content_hash, size, archived_at, expires_at, "
        "reason) VALUES ('a', 'x.md', 'h', 1, 't', 't', 'overwritten')"
    )
    raw.commit()
    raw.close()
    db = ApiDb.open(path)
    assert db.schema_version() == 4
    assert len(db.versions("a", "x.md")) == 1
    assert db.locks("a") == []
    db.close()


def test_a_document_is_locked_once_and_unlocked(tmp_path: Path) -> None:
    times = iter(["2026-12-11T10:00:00.000Z", "2026-12-11T10:00:01.000Z"])
    db = ApiDb.open(tmp_path / "api.db", now=lambda: next(times))
    first = db.add_lock("a", "x.md")
    assert first == Lock("a", "x.md", "2026-12-11T10:00:00.000Z")
    assert db.add_lock("a", "x.md") == first
    assert db.lock_of("a", "x.md") == first
    assert db.lock_of("a", "y.md") is None
    assert db.lock_of("b", "x.md") is None
    assert db.remove_lock("a", "x.md") is True
    assert db.remove_lock("a", "x.md") is False
    assert db.lock_of("a", "x.md") is None
    db.close()


def test_locks_are_listed_by_file_or_folder(tmp_path: Path) -> None:
    db = ApiDb.open(tmp_path / "api.db", now=lambda: "2026-12-11T10:00:00.000Z")
    for src, path in [
        ("a", "x.md"),
        ("a", "docs/y.md"),
        ("a", "docs/z/w.md"),
        ("a", "docsx/v.md"),
        ("b", "docs/y.md"),
    ]:
        db.add_lock(src, path)
    assert [x.path for x in db.locks("a")] == ["docs/y.md", "docs/z/w.md", "docsx/v.md", "x.md"]
    assert [x.path for x in db.locks("a", "docs")] == ["docs/y.md", "docs/z/w.md"]
    assert [x.path for x in db.locks("a", "docs/y.md")] == ["docs/y.md"]
    assert db.locks("a", "nothing") == []
    assert [x.path for x in db.locks("b")] == ["docs/y.md"]
    assert db.locks("c") == []
    db.close()


def test_a_deleted_version_is_recorded_with_its_reason(tmp_path: Path) -> None:
    db = ApiDb.open(tmp_path / "api.db", now=lambda: "2026-12-11T10:00:00.000Z")
    assert db.now() == "2026-12-11T10:00:00.000Z"
    op = db.add_operation("delete", status="awaiting_confirmation", source_id="a", path="x.md")
    first = db.record_deleted(
        op.op_id,
        source_id="a",
        path="x.md",
        previous=ArchivedVersion("aa" * 32, 3, None),
        keep_days=90,
    )
    second = db.record_deleted(
        op.op_id,
        source_id="a",
        path="y.md",
        previous=ArchivedVersion("bb" * 32, 4, None),
        keep_days=90,
    )
    assert second == first + 1
    version = db.version(first)
    assert version is not None
    assert (version.path, version.reason, version.op_id, version.expires_at) == (
        "x.md", "deleted", op.op_id, "2027-03-11T10:00:00.000Z",
    )  # fmt: skip
    db.close()


def test_a_version_3_database_gets_callbacks(tmp_path: Path) -> None:
    path = tmp_path / "api.db"
    raw = sqlite3.connect(path)
    raw.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    MIGRATIONS[0](raw)
    MIGRATIONS[1](raw)
    MIGRATIONS[2](raw)
    raw.execute("INSERT INTO meta VALUES ('schema_version', '3')")
    raw.execute("INSERT INTO locks (source_id, path, locked_at) VALUES ('a', 'x.md', 't')")
    raw.commit()
    raw.close()
    db = ApiDb.open(path)
    assert db.schema_version() == 4
    assert len(db.locks("a")) == 1
    assert db.callback_of("nope") is None
    db.close()


def test_a_callback_starts_pending(tmp_path: Path) -> None:
    times = iter(["2026-12-12T10:00:00.000Z", "2026-12-12T10:00:01.000Z"])
    db = ApiDb.open(tmp_path / "api.db", now=lambda: next(times))
    op = db.add_operation("write", status="written")
    cb = db.add_callback(op.op_id, "http://127.0.0.1:5678/webhook/rag")
    assert cb == Callback(
        op.op_id,
        "http://127.0.0.1:5678/webhook/rag",
        "pending",
        0,
        None,
        None,
        "2026-12-12T10:00:01.000Z",
        "2026-12-12T10:00:01.000Z",
    )
    assert db.callback_of(op.op_id) == cb
    assert db.callback_of("nope") is None
    db.close()


def test_an_operation_has_one_callback(tmp_path: Path) -> None:
    db = ApiDb.open(tmp_path / "api.db", now=lambda: "2026-12-12T10:00:00.000Z")
    op = db.add_operation("write", status="written")
    db.add_callback(op.op_id, "http://127.0.0.1:5678/webhook/rag")
    with pytest.raises(sqlite3.IntegrityError):
        db.add_callback(op.op_id, "http://127.0.0.1:5678/webhook/other")
    db.close()


def test_only_finished_operations_have_due_callbacks(tmp_path: Path) -> None:
    db = ApiDb.open(tmp_path / "api.db", now=lambda: "2026-12-12T10:00:00.000Z")
    ops = []
    for status in (
        "written",
        "indexing",
        "awaiting_confirmation",
        "done",
        "failed",
        "expired",
        "cancelled",
    ):
        ops.append(db.add_operation("write", status=status))
        db.add_callback(ops[-1].op_id, "http://localhost/x")
    due_ids = {c.op_id for c in db.due_callbacks("2026-12-12T10:00:00.000Z")}
    assert due_ids == {ops[3].op_id, ops[4].op_id, ops[5].op_id, ops[6].op_id}
    db.close()


def test_due_callbacks_are_oldest_first_and_limited(tmp_path: Path) -> None:
    times = iter(f"2026-12-12T10:00:{i:02d}.000Z" for i in range(6))
    db = ApiDb.open(tmp_path / "api.db", now=lambda: next(times))
    op_ids = []
    for _ in range(3):
        op = db.add_operation("write", status="done")
        op_ids.append(op.op_id)
        db.add_callback(op.op_id, "http://localhost/x")
    due = db.due_callbacks("2026-12-12T11:00:00.000Z")
    assert [c.op_id for c in due] == op_ids
    limited = db.due_callbacks("2026-12-12T11:00:00.000Z", limit=2)
    assert [c.op_id for c in limited] == op_ids[:2]
    db.close()


def test_a_failed_attempt_waits_until_next_at(tmp_path: Path) -> None:
    times = iter(
        [
            "2026-12-12T10:00:00.000Z",
            "2026-12-12T10:00:01.000Z",
            "2026-12-12T10:00:02.000Z",
        ]
    )
    db = ApiDb.open(tmp_path / "api.db", now=lambda: next(times))
    op = db.add_operation("write", status="done")
    db.add_callback(op.op_id, "http://localhost/x")
    cb = db.record_attempt(op.op_id, error="HTTP 500", next_at="2026-12-12T10:00:07.000Z")
    assert cb.status == "pending"
    assert cb.attempts == 1
    assert cb.last_error == "HTTP 500"
    assert cb.next_at == "2026-12-12T10:00:07.000Z"
    assert cb.updated_at == "2026-12-12T10:00:02.000Z"
    assert db.due_callbacks("2026-12-12T10:00:06.999Z") == []
    assert db.due_callbacks("2026-12-12T10:00:07.000Z") == [cb]
    db.close()


def test_a_delivered_callback_is_not_due_again(tmp_path: Path) -> None:
    times = iter(
        [
            "2026-12-12T10:00:00.000Z",
            "2026-12-12T10:00:01.000Z",
            "2026-12-12T10:00:02.000Z",
        ]
    )
    db = ApiDb.open(tmp_path / "api.db", now=lambda: next(times))
    op = db.add_operation("write", status="done")
    db.add_callback(op.op_id, "http://localhost/x")
    cb = db.record_attempt(op.op_id, error=None, next_at="2026-12-12T10:00:09.000Z")
    assert cb.status == "delivered"
    assert cb.attempts == 1
    assert cb.next_at is None
    assert cb.last_error is None
    assert db.due_callbacks("2026-12-12T11:00:00.000Z") == []
    db.close()


def test_a_callback_is_given_up_without_next_at(tmp_path: Path) -> None:
    times = iter(
        [
            "2026-12-12T10:00:00.000Z",
            "2026-12-12T10:00:01.000Z",
            "2026-12-12T10:00:02.000Z",
            "2026-12-12T10:00:03.000Z",
            "2026-12-12T10:00:04.000Z",
        ]
    )
    db = ApiDb.open(tmp_path / "api.db", now=lambda: next(times))
    op = db.add_operation("write", status="done")
    db.add_callback(op.op_id, "http://localhost/x")
    db.record_attempt(op.op_id, error="timeout", next_at="2026-12-12T10:00:00.000Z")
    db.record_attempt(op.op_id, error="timeout", next_at="2026-12-12T10:00:00.000Z")
    cb = db.record_attempt(op.op_id, error="connection refused", next_at=None)
    assert cb.status == "failed"
    assert cb.attempts == 3
    assert cb.last_error == "connection refused"
    assert cb.next_at is None
    assert db.due_callbacks("2026-12-12T11:00:00.000Z") == []
    db.close()


def test_an_attempt_of_an_unknown_callback_is_refused(tmp_path: Path) -> None:
    db = ApiDb.open(tmp_path / "api.db", now=lambda: "2026-12-12T10:00:00.000Z")
    with pytest.raises(KeyError):
        db.record_attempt("nope", error=None, next_at=None)
    db.close()
