"""The manifest `data/state.db` (TS§5.4, ADR-008): indexed documents, their texts, runs, meta.

SQLite in WAL mode, so `rag status` can read while ingest writes. Each public write is one
transaction. The schema version lives in `meta.schema_version`; `open` creates a new database
and brings an older one up to `SCHEMA_VERSION` by running `MIGRATIONS` in order. `read_only`
is for readers (`--dry-run`, `rag status`): no migration, no write, never waits for a writer.
"""

import json
import sqlite3
import uuid
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

from rag.core.errors import RagError
from rag.core.types import PageSpan

SCHEMA_VERSION = 1

# `rag status` advises `rag ingest --full` when the real avgdl moved this far (TS§5.5).
AVGDL_DRIFT = 0.25

DocStatus = Literal["ok", "error", "skipped"]
JobStatus = Literal["running", "ok", "partial", "error"]

# Version 1 is the DDL of TS§5.4 with `bm25_terms` (ADR-008).
_SCHEMA_V1 = """
CREATE TABLE IF NOT EXISTS documents (
  doc_id       TEXT PRIMARY KEY,
  source_id    TEXT NOT NULL,
  path         TEXT NOT NULL,
  doc_type     TEXT,
  content_hash TEXT NOT NULL,
  mtime        REAL NOT NULL,
  size         INTEGER NOT NULL,
  chunk_count  INTEGER NOT NULL DEFAULT 0,
  bm25_terms   INTEGER NOT NULL DEFAULT 0,
  indexed_at   TEXT,
  status       TEXT NOT NULL CHECK (status IN ('ok','error','skipped')),
  error        TEXT,
  UNIQUE (source_id, path)
);
CREATE TABLE IF NOT EXISTS doc_text (
  doc_id     TEXT PRIMARY KEY REFERENCES documents(doc_id) ON DELETE CASCADE,
  text       TEXT NOT NULL,
  pages_json TEXT
);
CREATE TABLE IF NOT EXISTS jobs (
  job_id TEXT PRIMARY KEY, source_id TEXT, path TEXT,
  status TEXT CHECK (status IN ('running','ok','partial','error')),
  started_at TEXT, finished_at TEXT, stats_json TEXT, error TEXT
);
"""
_META = "CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)"


def _run_script(script: str) -> Callable[[sqlite3.Connection], None]:
    # Statement by statement: `executescript` would commit the migration's transaction first.
    def run(db: sqlite3.Connection) -> None:
        for statement in script.split(";"):
            if statement.strip():
                db.execute(statement)

    return run


# MIGRATIONS[v] brings a database from version v to v + 1; version 0 is an empty file. Each
# runs inside the transaction that also stores the new `schema_version`.
MIGRATIONS: dict[int, Callable[[sqlite3.Connection], None]] = {0: _run_script(_SCHEMA_V1)}

_COLUMNS = (
    "doc_id, source_id, path, doc_type, content_hash, mtime, size, chunk_count, bm25_terms, "
    "indexed_at, status, error"
)


class ManifestError(RagError):
    """`state.db` cannot be used: newer than this code, or a migration is missing."""


_EMPTY_FILE_VERSION = 0  # an empty or new file: no `meta` table yet

# meta keys of ADR-008 that make an interrupted run visible to the next one
_WRITES_PENDING = "writes_pending"  # the index may have changed; index_version not bumped yet
_SWITCH_PENDING = "switch_pending"  # a rebuild points the alias here; the manifest is not rewritten


@dataclass(frozen=True, slots=True)
class DocRow:
    """One row of `documents`.

    `chunk_count` is how many points of the document may be in the collection; after a failed
    write it is an upper bound, so the next run also deletes the tail of the failed attempt.
    For a row with status "ok", `error` holds the loader's warning, if any.
    """

    doc_id: str
    source_id: str
    path: str
    doc_type: str | None
    content_hash: str
    mtime: float
    size: int
    chunk_count: int
    bm25_terms: int
    indexed_at: str | None
    status: DocStatus
    error: str | None


@dataclass(frozen=True, slots=True)
class DocText:
    """The normalized text of an indexed document and its PDF pages."""

    text: str
    pages: tuple[PageSpan, ...] = ()


@dataclass(frozen=True, slots=True)
class JobRow:
    """One row of `jobs`: an ingest run."""

    job_id: str
    source_id: str | None
    path: str | None
    status: JobStatus
    started_at: str
    finished_at: str | None
    stats: dict[str, Any]
    error: str | None


class Manifest:
    """Access to `state.db`. Not shared between threads; one instance per process is enough."""

    def __init__(self, db: sqlite3.Connection) -> None:
        self._db = db

    @classmethod
    def open(cls, path: Path | None) -> "Manifest":
        """Open (or create) the database at `path` and migrate it to `SCHEMA_VERSION`.

        None gives an empty in-memory manifest, e.g. for a dry run before the first ingest.
        """
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(":memory:" if path is None else path, isolation_level=None)
        try:
            db.execute("PRAGMA journal_mode=WAL")
            # With WAL, NORMAL survives a crash of the process; a power cut may lose the last
            # commits, which the next run redoes. FULL would fsync every per-document commit.
            db.execute("PRAGMA synchronous=NORMAL")
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("PRAGMA busy_timeout=5000")
            manifest = cls(db)
            manifest._migrate()
        except BaseException:
            db.close()
            raise
        return manifest

    @classmethod
    def read_only(cls, path: Path) -> "Manifest":
        """Open `path` for reading only: no migration, no write lock, no file created.

        A missing or empty file reads as an empty manifest. Another schema version is a
        `ManifestError`: only `open` (that is, `rag ingest`) migrates.
        """
        if not path.is_file():
            return cls.open(None)
        # A WAL connection keeps -wal and -shm while it is open. Without them nobody writes, and
        # `immutable` reads the file as is, creating nothing (works in a read-only directory).
        # With them, a plain read-only connection shares the writer's WAL and never waits.
        idle = not any(path.with_name(path.name + s).exists() for s in ("-wal", "-shm"))
        uri = f"{path.resolve().as_uri()}?mode=ro" + ("&immutable=1" if idle else "")
        db = sqlite3.connect(uri, uri=True, isolation_level=None)
        try:
            version = _schema_version(db)
            if version != SCHEMA_VERSION and version != _EMPTY_FILE_VERSION:
                raise ManifestError(
                    f"state.db has schema version {version}, this code reads {SCHEMA_VERSION}; "
                    "run `rag ingest` (or update the code if the database is newer)"
                )
        except BaseException:
            db.close()
            raise
        if version == _EMPTY_FILE_VERSION:
            db.close()
            return cls.open(None)
        return cls(db)

    def close(self) -> None:
        """Close the connection."""
        self._db.close()

    def __enter__(self) -> "Manifest":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        self._db.execute("BEGIN IMMEDIATE")
        try:
            yield self._db
        except BaseException:
            self._db.execute("ROLLBACK")
            raise
        self._db.execute("COMMIT")

    def _migrate(self) -> None:
        with self._tx() as db:
            db.execute(_META)
            version = _schema_version(db)
            if version > SCHEMA_VERSION:
                raise ManifestError(
                    f"state.db has schema version {version}, newer than {SCHEMA_VERSION} of "
                    "this code; update the code"
                )
            while version < SCHEMA_VERSION:
                step = MIGRATIONS.get(version)
                if step is None:
                    raise ManifestError(f"no migration of state.db from version {version}")
                step(db)
                version += 1
            _set_meta(db, "schema_version", str(version))

    # --- reading -------------------------------------------------------------------------

    def documents(self) -> list[DocRow]:
        """All documents, sorted by source and path."""
        rows = self._db.execute(f"SELECT {_COLUMNS} FROM documents ORDER BY source_id, path")
        return [DocRow(*row) for row in rows]

    def text(self, doc_id: str) -> DocText | None:
        """The stored text of a document, or None if it has none."""
        row = self._db.execute(
            "SELECT text, pages_json FROM doc_text WHERE doc_id = ?", (doc_id,)
        ).fetchone()
        if row is None:
            return None
        pages = tuple(PageSpan(**p) for p in json.loads(row[1])) if row[1] else ()
        return DocText(row[0], pages)

    def meta(self, key: str) -> str | None:
        """A value of `meta`, or None."""
        row = self._db.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return None if row is None else cast(str, row[0])

    def index_version(self) -> int:
        """`meta.index_version`, 0 before the first run that changed the index."""
        return int(self.meta("index_version") or 0)

    def avgdl(self) -> tuple[float, float] | None:
        """The avgdl BM25 encodes with and the real one of the indexed chunks, if both exist."""
        stored = self.meta("bm25_avgdl")
        chunks = int(self.meta("bm25_chunk_count") or 0)
        if stored is None or chunks == 0:
            return None
        return float(stored), int(self.meta("bm25_total_terms") or 0) / chunks

    def writes_pending(self) -> bool:
        """An earlier run may have changed the index without bumping `index_version`."""
        return self.meta(_WRITES_PENDING) is not None

    def switch_pending(self) -> str | None:
        """The collection a rebuild was switching the alias to when it was interrupted."""
        return self.meta(_SWITCH_PENDING)

    def last_job(self) -> JobRow | None:
        """The most recently started run."""
        row = self._db.execute(
            "SELECT job_id, source_id, path, status, started_at, finished_at, stats_json, error "
            "FROM jobs ORDER BY started_at DESC, rowid DESC LIMIT 1"
        ).fetchone()
        if row is None:
            return None
        job_id, source_id, path, status, started_at, finished_at, stats_json, error = row
        return JobRow(
            job_id=job_id,
            source_id=source_id,
            path=path,
            status=status,
            started_at=started_at,
            finished_at=finished_at,
            stats=json.loads(stats_json) if stats_json else {},
            error=error,
        )

    # --- writing -------------------------------------------------------------------------

    def save(self, row: DocRow, text: DocText | None = None) -> None:
        """Insert or replace a document; `text` replaces its stored text, None keeps it."""
        with self._tx() as db:
            _insert(db, row)
            if text is not None:
                _insert_text(db, row.doc_id, text)

    def begin_writes(self) -> None:
        """Note, before the first write to the store, that `index_version` is due; `finish`
        with a version clears the note."""
        with self._tx() as db:
            _set_meta(db, _WRITES_PENDING, "1")

    def begin_switch(self, collection: str) -> None:
        """Note, before a rebuild switches the alias, where it points it; `finish` and
        `replace_all` clear the note."""
        with self._tx() as db:
            _set_meta(db, _SWITCH_PENDING, collection)

    def touch(self, rows: Sequence[DocRow]) -> None:
        """Store new `mtime` and `size` of documents whose content did not change."""
        with self._tx() as db:
            db.executemany(
                "UPDATE documents SET mtime = ?, size = ? WHERE doc_id = ?",
                [(r.mtime, r.size, r.doc_id) for r in rows],
            )

    def delete(self, doc_id: str) -> None:
        """Delete a document and its text."""
        with self._tx() as db:
            db.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))

    def finish(
        self,
        *,
        index_version: int | None = None,
        collection: str | None = None,
        avgdl: float | None = None,
    ) -> None:
        """End of a run: store what is given and recount the BM25 totals (ADR-008)."""
        with self._tx() as db:
            self._finish(db, index_version, collection, avgdl)

    def replace_all(
        self,
        rows: Sequence[tuple[DocRow, DocText | None]],
        *,
        index_version: int,
        collection: str,
        avgdl: float | None,
    ) -> None:
        """Replace every document with `rows` in one transaction (after a rebuild)."""
        with self._tx() as db:
            db.execute("DELETE FROM documents")
            for row, text in rows:
                _insert(db, row)
                if text is not None:
                    _insert_text(db, row.doc_id, text)
            self._finish(db, index_version, collection, avgdl)

    def _finish(
        self,
        db: sqlite3.Connection,
        index_version: int | None,
        collection: str | None,
        avgdl: float | None,
    ) -> None:
        if index_version is not None:
            _set_meta(db, "index_version", str(index_version))
            db.execute("DELETE FROM meta WHERE key = ?", (_WRITES_PENDING,))
        db.execute("DELETE FROM meta WHERE key = ?", (_SWITCH_PENDING,))
        if collection is not None:
            _set_meta(db, "collection", collection)
        if avgdl is not None:
            _set_meta(db, "bm25_avgdl", repr(avgdl))
        terms, chunks = db.execute(
            "SELECT COALESCE(SUM(bm25_terms), 0), COALESCE(SUM(chunk_count), 0) "
            "FROM documents WHERE status = 'ok'"
        ).fetchone()
        _set_meta(db, "bm25_total_terms", str(terms))
        _set_meta(db, "bm25_chunk_count", str(chunks))

    def start_job(
        self,
        *,
        source_id: str | None,
        path: str | None,
        started_at: str,
        job_id: str | None = None,
    ) -> str:
        """Record a run as running; returns its id (`job_id`, or a new one)."""
        job_id = job_id or uuid.uuid4().hex
        with self._tx() as db:
            db.execute(
                "INSERT INTO jobs (job_id, source_id, path, status, started_at) "
                "VALUES (?, ?, ?, 'running', ?)",
                (job_id, source_id, path, started_at),
            )
        return job_id

    def finish_job(
        self,
        job_id: str,
        *,
        status: JobStatus,
        finished_at: str,
        stats: dict[str, Any],
        error: str | None = None,
    ) -> None:
        """Record how a run ended."""
        with self._tx() as db:
            db.execute(
                "UPDATE jobs SET status = ?, finished_at = ?, stats_json = ?, error = ? "
                "WHERE job_id = ?",
                (status, finished_at, json.dumps(stats, sort_keys=True), error, job_id),
            )


def _schema_version(db: sqlite3.Connection) -> int:
    has_meta = db.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'meta'"
    ).fetchone()
    if not has_meta:
        return _EMPTY_FILE_VERSION
    found = db.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()
    return int(found[0]) if found else _EMPTY_FILE_VERSION


def _set_meta(db: sqlite3.Connection, key: str, value: str) -> None:
    db.execute(
        "INSERT INTO meta (key, value) VALUES (?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (key, value),
    )


def _insert(db: sqlite3.Connection, row: DocRow) -> None:
    # Not INSERT OR REPLACE: that deletes the old row first, and the cascade would drop its text.
    db.execute(
        f"INSERT INTO documents ({_COLUMNS}) VALUES ({', '.join('?' * 12)}) "
        "ON CONFLICT(doc_id) DO UPDATE SET source_id = excluded.source_id, "
        "path = excluded.path, doc_type = excluded.doc_type, "
        "content_hash = excluded.content_hash, mtime = excluded.mtime, size = excluded.size, "
        "chunk_count = excluded.chunk_count, bm25_terms = excluded.bm25_terms, "
        "indexed_at = excluded.indexed_at, status = excluded.status, error = excluded.error",
        (
            row.doc_id, row.source_id, row.path, row.doc_type, row.content_hash, row.mtime,
            row.size, row.chunk_count, row.bm25_terms, row.indexed_at, row.status, row.error,
        ),
    )  # fmt: skip


def _insert_text(db: sqlite3.Connection, doc_id: str, text: DocText) -> None:
    pages = (
        json.dumps([{"page": p.page, "start_line": p.start_line, "end_line": p.end_line}
                    for p in text.pages])
        if text.pages
        else None
    )  # fmt: skip
    db.execute(
        "INSERT INTO doc_text (doc_id, text, pages_json) VALUES (?, ?, ?) "
        "ON CONFLICT(doc_id) DO UPDATE SET text = excluded.text, pages_json = excluded.pages_json",
        (doc_id, text.text, pages),
    )
