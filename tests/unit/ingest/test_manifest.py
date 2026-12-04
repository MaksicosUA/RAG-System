"""The manifest `state.db`: schema of TS§5.4 + ADR-008, WAL, migrations, transactions."""

import sqlite3
from dataclasses import replace
from pathlib import Path

import pytest

from rag.core.types import PageSpan
from rag.ingest import manifest as manifest_module
from rag.ingest.manifest import SCHEMA_VERSION, DocRow, DocText, Manifest, ManifestError

ROW = DocRow(
    doc_id="d1",
    source_id="s",
    path="a.md",
    doc_type="markdown",
    content_hash="h1",
    mtime=1.5,
    size=10,
    chunk_count=3,
    bm25_terms=30,
    indexed_at="2026-12-04T10:00:00Z",
    status="ok",
    error=None,
)

# (name, type, notnull, default, pk) per column: the DDL of TS§5.4 with bm25_terms (ADR-008).
COLUMNS = {
    "documents": [
        ("doc_id", "TEXT", 0, None, 1),
        ("source_id", "TEXT", 1, None, 0),
        ("path", "TEXT", 1, None, 0),
        ("doc_type", "TEXT", 0, None, 0),
        ("content_hash", "TEXT", 1, None, 0),
        ("mtime", "REAL", 1, None, 0),
        ("size", "INTEGER", 1, None, 0),
        ("chunk_count", "INTEGER", 1, "0", 0),
        ("bm25_terms", "INTEGER", 1, "0", 0),
        ("indexed_at", "TEXT", 0, None, 0),
        ("status", "TEXT", 1, None, 0),
        ("error", "TEXT", 0, None, 0),
    ],
    "doc_text": [
        ("doc_id", "TEXT", 0, None, 1),
        ("text", "TEXT", 1, None, 0),
        ("pages_json", "TEXT", 0, None, 0),
    ],
    "meta": [("key", "TEXT", 0, None, 1), ("value", "TEXT", 1, None, 0)],
    "jobs": [
        ("job_id", "TEXT", 0, None, 1),
        ("source_id", "TEXT", 0, None, 0),
        ("path", "TEXT", 0, None, 0),
        ("status", "TEXT", 0, None, 0),
        ("started_at", "TEXT", 0, None, 0),
        ("finished_at", "TEXT", 0, None, 0),
        ("stats_json", "TEXT", 0, None, 0),
        ("error", "TEXT", 0, None, 0),
    ],
}


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    return tmp_path / "data" / "state.db"


@pytest.fixture
def manifest(db_path: Path) -> Manifest:
    return Manifest.open(db_path)


def _raw(path: Path) -> sqlite3.Connection:
    db = sqlite3.connect(path)
    db.execute("PRAGMA foreign_keys=ON")
    return db


def test_the_schema_is_ts_5_4_with_bm25_terms(manifest: Manifest, db_path: Path) -> None:
    manifest.close()
    db = _raw(db_path)
    tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    assert tables == set(COLUMNS)
    for table, expected in COLUMNS.items():
        info = [tuple(r[1:]) for r in db.execute(f"PRAGMA table_info({table})")]
        assert info == expected, table
    with pytest.raises(sqlite3.IntegrityError, match="UNIQUE"):
        db.executemany(
            "INSERT INTO documents (doc_id, source_id, path, content_hash, mtime, size, status) "
            "VALUES (?, 's', 'a.md', 'h', 0, 0, 'ok')",
            [("x",), ("y",)],
        )
    with pytest.raises(sqlite3.IntegrityError, match="CHECK"):
        db.execute(
            "INSERT INTO documents (doc_id, source_id, path, content_hash, mtime, size, status) "
            "VALUES ('z', 's', 'z.md', 'h', 0, 0, 'done')"
        )
    with pytest.raises(sqlite3.IntegrityError, match="CHECK"):
        db.execute("INSERT INTO jobs (job_id, status) VALUES ('j', 'paused')")
    with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"):
        db.execute("INSERT INTO doc_text (doc_id, text) VALUES ('nobody', 't')")


def test_the_database_is_in_wal_mode_and_has_the_schema_version(db_path: Path) -> None:
    Manifest.open(db_path).close()
    db = sqlite3.connect(db_path)  # a fresh connection sees the mode stored in the file
    assert db.execute("PRAGMA journal_mode").fetchone() == ("wal",)
    assert db.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone() == (
        str(SCHEMA_VERSION),
    )


def test_reopening_keeps_the_data_and_runs_no_migration(
    db_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with Manifest.open(db_path) as m:
        m.save(ROW, DocText("hello"))
    calls: list[int] = []
    monkeypatch.setattr(manifest_module, "MIGRATIONS", {0: lambda db: calls.append(0)})
    with Manifest.open(db_path) as m:
        assert m.documents() == [ROW]
    assert calls == []


def test_migrations_run_in_order_from_an_older_version(
    db_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with Manifest.open(db_path) as m:
        m.save(ROW, DocText("hello"))
    ran: list[int] = []

    def to_2(db: sqlite3.Connection) -> None:
        ran.append(1)
        db.execute("ALTER TABLE documents ADD COLUMN extra TEXT")

    def to_3(db: sqlite3.Connection) -> None:
        ran.append(2)
        db.execute("UPDATE documents SET extra = 'set by 3'")

    monkeypatch.setattr(manifest_module, "SCHEMA_VERSION", 3)
    monkeypatch.setattr(
        manifest_module, "MIGRATIONS", {**manifest_module.MIGRATIONS, 1: to_2, 2: to_3}
    )
    Manifest.open(db_path).close()
    assert ran == [1, 2]
    db = _raw(db_path)
    assert db.execute("SELECT extra FROM documents").fetchall() == [("set by 3",)]
    assert db.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone() == ("3",)


def test_a_failed_migration_changes_nothing(db_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    Manifest.open(db_path).close()

    def broken(db: sqlite3.Connection) -> None:
        db.execute("ALTER TABLE documents ADD COLUMN extra TEXT")
        raise RuntimeError("disk on fire")

    monkeypatch.setattr(manifest_module, "SCHEMA_VERSION", 2)
    monkeypatch.setattr(manifest_module, "MIGRATIONS", {**manifest_module.MIGRATIONS, 1: broken})
    with pytest.raises(RuntimeError, match="disk on fire"):
        Manifest.open(db_path)
    db = _raw(db_path)
    columns = [r[1] for r in db.execute("PRAGMA table_info(documents)")]
    assert "extra" not in columns
    assert db.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone() == ("1",)


def test_a_newer_database_or_a_missing_migration_is_refused(
    db_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    Manifest.open(db_path).close()
    db = _raw(db_path)
    with db:
        db.execute("UPDATE meta SET value = '7' WHERE key = 'schema_version'")
    with pytest.raises(ManifestError, match="schema version 7, newer than 1"):
        Manifest.open(db_path)
    with db:
        db.execute("UPDATE meta SET value = '1' WHERE key = 'schema_version'")
    monkeypatch.setattr(manifest_module, "SCHEMA_VERSION", 2)
    with pytest.raises(ManifestError, match=r"no migration of state\.db from version 1"):
        Manifest.open(db_path)


def test_an_in_memory_manifest_has_the_schema_and_no_file(tmp_path: Path) -> None:
    with Manifest.open(None) as m:
        assert m.meta("schema_version") == str(SCHEMA_VERSION)
        m.save(ROW, DocText("hello"))
        assert m.documents() == [ROW]
    assert list(tmp_path.iterdir()) == []


def test_save_replaces_the_text_only_when_given(manifest: Manifest) -> None:
    pages = (PageSpan(1, 1, 2), PageSpan(2, 3, 3))
    manifest.save(ROW, DocText("first\ntext\nhere", pages))
    assert manifest.text("d1") == DocText("first\ntext\nhere", pages)
    failed = replace(ROW, status="error", error="LoaderError: broken")
    manifest.save(failed)  # an error keeps the indexed text
    assert manifest.documents() == [failed]
    assert manifest.text("d1") == DocText("first\ntext\nhere", pages)
    manifest.save(ROW, DocText("second"))
    assert manifest.text("d1") == DocText("second")


def test_delete_drops_the_row_and_its_text(manifest: Manifest) -> None:
    manifest.save(ROW, DocText("hello"))
    manifest.delete("d1")
    assert manifest.documents() == []
    assert manifest.text("d1") is None


def test_touch_changes_only_mtime_and_size(manifest: Manifest) -> None:
    manifest.save(ROW, DocText("hello"))
    manifest.touch([replace(ROW, mtime=9.25, size=11, content_hash="other", chunk_count=0)])
    assert manifest.documents() == [replace(ROW, mtime=9.25, size=11)]


def test_finish_counts_bm25_totals_over_ok_documents(manifest: Manifest) -> None:
    manifest.save(ROW)
    manifest.save(replace(ROW, doc_id="d2", path="b.md", chunk_count=2, bm25_terms=6))
    manifest.save(
        replace(ROW, doc_id="d3", path="c.md", chunk_count=5, bm25_terms=99, status="error")
    )
    manifest.finish(index_version=4, collection="kb_v2", avgdl=12.5)
    assert manifest.meta("bm25_total_terms") == "36"
    assert manifest.meta("bm25_chunk_count") == "5"
    assert manifest.meta("bm25_avgdl") == "12.5"
    assert manifest.meta("collection") == "kb_v2"
    assert manifest.index_version() == 4
    assert manifest.avgdl() == (12.5, 36 / 5)
    manifest.delete("d1")
    manifest.finish()  # nothing given: only the totals change
    assert (manifest.meta("bm25_total_terms"), manifest.meta("bm25_chunk_count")) == ("6", "2")
    assert manifest.index_version() == 4


def test_avgdl_needs_a_stored_value_and_chunks(manifest: Manifest) -> None:
    assert manifest.avgdl() is None
    manifest.finish(avgdl=3.0)
    assert manifest.avgdl() is None  # no chunks indexed
    manifest.save(ROW)
    manifest.finish()
    assert manifest.avgdl() == (3.0, 10.0)


def test_replace_all_is_one_transaction(manifest: Manifest) -> None:
    manifest.save(ROW, DocText("old"))
    manifest.finish(index_version=1, collection="kb_v1")
    new = replace(ROW, doc_id="d2", path="b.md")
    with pytest.raises(sqlite3.IntegrityError):
        manifest.replace_all(
            [(new, DocText("new")), (replace(new, doc_id="d3"), None)],  # same (source, path)
            index_version=2,
            collection="kb_v2",
            avgdl=1.0,
        )
    assert manifest.documents() == [ROW]
    assert manifest.text("d1") == DocText("old")
    assert (manifest.index_version(), manifest.meta("collection")) == (1, "kb_v1")
    manifest.replace_all([(new, DocText("new"))], index_version=2, collection="kb_v2", avgdl=None)
    assert manifest.documents() == [new]
    assert manifest.text("d1") is None
    assert manifest.text("d2") == DocText("new")
    assert (manifest.index_version(), manifest.meta("collection")) == (2, "kb_v2")


def test_jobs_record_start_and_end(manifest: Manifest) -> None:
    assert manifest.last_job() is None
    first = manifest.start_job(source_id=None, path=None, started_at="2026-12-04T10:00:00Z")
    manifest.finish_job(first, status="ok", finished_at="2026-12-04T10:00:05Z", stats={"added": 2})
    second = manifest.start_job(source_id="a,b", path="/x", started_at="2026-12-04T10:00:00Z")
    job = manifest.last_job()  # same start second: the later row wins
    assert job is not None
    assert (job.job_id, job.status, job.source_id, job.path) == (second, "running", "a,b", "/x")
    assert job.finished_at is None and job.stats == {}
    manifest.finish_job(
        second, status="partial", finished_at="2026-12-04T10:01:00Z", stats={"errors": 1},
        error=None,
    )  # fmt: skip
    job = manifest.last_job()
    assert job is not None
    assert (job.status, job.stats, job.finished_at) == (
        "partial",
        {"errors": 1},
        "2026-12-04T10:01:00Z",
    )


def test_read_only_never_waits_writes_or_migrates(
    db_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with Manifest.open(db_path) as m:
        m.save(ROW, DocText("hello"))
    writer = sqlite3.connect(db_path, isolation_level=None)
    writer.execute(  # committed into the WAL, not yet into the file: readers must see it
        "INSERT INTO documents (doc_id, source_id, path, content_hash, mtime, size, status) "
        "VALUES ('d2', 's', 'b.md', 'h2', 0, 0, 'ok')"
    )
    writer.execute("BEGIN IMMEDIATE")  # an ingest in the middle of a transaction
    with Manifest.read_only(db_path) as m:
        assert [r.doc_id for r in m.documents()] == ["d1", "d2"]
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            m.save(replace(ROW, status="error"))
    writer.execute("ROLLBACK")
    empty = tmp_path / "empty.db"
    empty.write_bytes(b"")
    with Manifest.read_only(empty) as m:
        assert m.documents() == []
    assert empty.stat().st_size == 0
    missing = tmp_path / "missing" / "state.db"
    with Manifest.read_only(missing) as m:
        assert m.index_version() == 0
    assert not missing.parent.exists()
    monkeypatch.setattr(manifest_module, "SCHEMA_VERSION", 2)
    with pytest.raises(ManifestError, match="schema version 1, this code reads 2"):
        Manifest.read_only(db_path)


def test_read_only_leaves_no_files_and_works_in_a_read_only_directory(db_path: Path) -> None:
    with Manifest.open(db_path) as m:
        m.save(ROW, DocText("hello"))
    assert [p.name for p in db_path.parent.iterdir()] == ["state.db"]
    with Manifest.read_only(db_path) as m:
        assert m.documents() == [ROW]
    assert [p.name for p in db_path.parent.iterdir()] == ["state.db"]
    db_path.parent.chmod(0o555)
    try:
        with Manifest.read_only(db_path) as m:
            assert m.documents() == [ROW]
    finally:
        db_path.parent.chmod(0o755)


def test_pending_notes_are_cleared_by_the_end_of_a_run(manifest: Manifest) -> None:
    assert (manifest.writes_pending(), manifest.switch_pending()) == (False, None)
    manifest.begin_writes()
    manifest.begin_switch("kb_v2")
    manifest.finish()  # no version: the bump is still due
    assert (manifest.writes_pending(), manifest.switch_pending()) == (True, None)
    manifest.finish(index_version=3)
    assert manifest.writes_pending() is False
    manifest.begin_writes()
    manifest.begin_switch("kb_v4")
    manifest.replace_all([], index_version=4, collection="kb_v4", avgdl=None)
    assert (manifest.writes_pending(), manifest.switch_pending()) == (False, None)
