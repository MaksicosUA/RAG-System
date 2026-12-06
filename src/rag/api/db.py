"""The state of the REST API, `data/api.db` (ADR-014): operations and the audit log.

SQLite in WAL mode with `meta.schema_version` and migrations run in order, like the manifest.
The manifest (`state.db`) stays the ingest's own: the API only reads it.

An operation is one change asked of the API (write, replace, delete, ...). Its status moves
`written → indexing → done | failed`, or `awaiting_confirmation → … | expired | cancelled` for a
deletion that needs a confirmation.
"""

import json
import sqlite3
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from rag.core.errors import RagError

SCHEMA_VERSION = 1

OperationStatus = Literal[
    "written", "indexing", "done", "failed", "awaiting_confirmation", "expired", "cancelled"
]
PENDING: tuple[OperationStatus, ...] = ("written", "indexing", "awaiting_confirmation")

_SCHEMA_V1 = """
CREATE TABLE operations (
  op_id        TEXT PRIMARY KEY,
  kind         TEXT NOT NULL,
  source_id    TEXT,
  path         TEXT,
  status       TEXT NOT NULL,
  created_at   TEXT NOT NULL,
  updated_at   TEXT NOT NULL,
  content_hash TEXT,
  detail_json  TEXT,
  error        TEXT
);
CREATE INDEX operations_by_status ON operations (status);
CREATE INDEX operations_by_time ON operations (created_at);
CREATE TABLE audit (
  id      INTEGER PRIMARY KEY AUTOINCREMENT,
  at      TEXT NOT NULL,
  method  TEXT NOT NULL,
  path    TEXT NOT NULL,
  status  INTEGER NOT NULL,
  client  TEXT,
  remote  TEXT,
  op_id   TEXT,
  detail  TEXT
);
"""


def _script(script: str) -> Callable[[sqlite3.Connection], None]:
    # Statement by statement: `executescript` would commit the migration's transaction first.
    def run(db: sqlite3.Connection) -> None:
        for statement in script.split(";"):
            if statement.strip():
                db.execute(statement)

    return run


# MIGRATIONS[i] brings a database from version i to version i + 1, inside the transaction that
# also records the new version.
MIGRATIONS: list[Callable[[sqlite3.Connection], None]] = [_script(_SCHEMA_V1)]


class ApiDbError(RagError):
    """api.db cannot be used: a schema newer than this code, or a broken file."""


@dataclass(frozen=True, slots=True)
class Operation:
    """One row of `operations`."""

    op_id: str
    kind: str
    source_id: str | None
    path: str | None
    status: OperationStatus
    created_at: str
    updated_at: str
    content_hash: str | None
    detail: dict[str, Any]
    error: str | None


@dataclass(frozen=True, slots=True)
class AuditEntry:
    """One row of `audit`: a request that changed something or was refused."""

    id: int
    at: str
    method: str
    path: str
    status: int
    client: str | None
    remote: str | None
    op_id: str | None
    detail: str | None


def utc_now() -> str:
    """ISO-8601 UTC with milliseconds, e.g. 2026-12-06T10:00:00.123Z (sorts as text)."""
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


class ApiDb:
    """`data/api.db`. One connection, used from the event loop thread only."""

    def __init__(self, db: sqlite3.Connection, now: Callable[[], str] = utc_now) -> None:
        self._db = db
        self._now = now

    @classmethod
    def open(cls, path: Path, now: Callable[[], str] = utc_now) -> "ApiDb":
        """Open (or create) the database and migrate it to `SCHEMA_VERSION`."""
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            db = sqlite3.connect(path, isolation_level=None, check_same_thread=False)
        except sqlite3.Error as exc:
            raise ApiDbError(f"cannot open {path}: {exc}") from None
        try:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("PRAGMA synchronous=NORMAL")
            db.execute("PRAGMA busy_timeout=5000")
            _migrate(db, path)
        except sqlite3.Error as exc:
            db.close()
            raise ApiDbError(f"cannot use {path}: {exc}") from None
        except BaseException:
            db.close()
            raise
        return cls(db, now)

    def close(self) -> None:
        """Close the connection."""
        self._db.close()

    def schema_version(self) -> int:
        """The version recorded in the file."""
        return _version(self._db)

    # --- operations ----------------------------------------------------------------------

    def add_operation(
        self,
        kind: str,
        *,
        status: OperationStatus,
        source_id: str | None = None,
        path: str | None = None,
        content_hash: str | None = None,
        detail: dict[str, Any] | None = None,
    ) -> Operation:
        """Record a new operation; its id is a random hex string."""
        now = self._now()
        op = Operation(
            op_id=uuid.uuid4().hex,
            kind=kind,
            source_id=source_id,
            path=path,
            status=status,
            created_at=now,
            updated_at=now,
            content_hash=content_hash,
            detail=detail or {},
            error=None,
        )
        self._db.execute(
            "INSERT INTO operations (op_id, kind, source_id, path, status, created_at, "
            "updated_at, content_hash, detail_json, error) VALUES (?,?,?,?,?,?,?,?,?,?)",
            (op.op_id, kind, source_id, path, status, now, now, content_hash,
             json.dumps(op.detail), None),
        )  # fmt: skip
        return op

    def set_status(
        self, op_id: str, status: OperationStatus, *, error: str | None = None
    ) -> Operation:
        """Move an operation to `status`; `KeyError` for an unknown id."""
        cursor = self._db.execute(
            "UPDATE operations SET status = ?, updated_at = ?, error = ? WHERE op_id = ?",
            (status, self._now(), error, op_id),
        )
        if cursor.rowcount == 0:
            raise KeyError(op_id)
        operation = self.operation(op_id)
        assert operation is not None
        return operation

    def operation(self, op_id: str) -> Operation | None:
        """The operation with this id, or None."""
        row = self._db.execute(f"SELECT {_OP_COLUMNS} FROM operations WHERE op_id = ?", (op_id,))
        found = row.fetchone()
        return None if found is None else _operation(found)

    def pending_operations(self) -> int:
        """How many operations have not finished yet."""
        marks = ",".join("?" * len(PENDING))
        row = self._db.execute(
            f"SELECT COUNT(*) FROM operations WHERE status IN ({marks})", PENDING
        ).fetchone()
        return int(row[0])

    # --- audit ---------------------------------------------------------------------------

    def audit(
        self,
        *,
        method: str,
        path: str,
        status: int,
        client: str | None = None,
        remote: str | None = None,
        op_id: str | None = None,
        detail: str | None = None,
    ) -> None:
        """Append one entry to the audit log."""
        self._db.execute(
            "INSERT INTO audit (at, method, path, status, client, remote, op_id, detail) "
            "VALUES (?,?,?,?,?,?,?,?)",
            (self._now(), method, path, status, client, remote, op_id, detail),
        )

    def audit_entries(
        self, *, since: str | None = None, after: int = 0, limit: int = 100
    ) -> list[AuditEntry]:
        """Entries from `since` (as `utc_now` writes it, inclusive) on and with an id above
        `after`, oldest first, at most `limit`."""
        rows = self._db.execute(
            "SELECT id, at, method, path, status, client, remote, op_id, detail FROM audit "
            "WHERE at >= ? AND id > ? ORDER BY id LIMIT ?",
            (since or "", after, limit),
        ).fetchall()
        return [AuditEntry(*row) for row in rows]


_OP_COLUMNS = (
    "op_id, kind, source_id, path, status, created_at, updated_at, content_hash, detail_json, error"
)


def _operation(row: tuple[Any, ...]) -> Operation:
    *head, detail_json, error = row
    return Operation(*head, detail=json.loads(detail_json or "{}"), error=error)


def _version(db: sqlite3.Connection) -> int:
    has_meta = db.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'meta'"
    ).fetchone()
    if has_meta is None:
        return 0
    row = db.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()
    return 0 if row is None else int(row[0])


def _migrate(db: sqlite3.Connection, path: Path) -> None:
    db.execute("BEGIN IMMEDIATE")  # one migrating process at a time
    try:
        db.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        version = _version(db)
        if version > SCHEMA_VERSION:
            raise ApiDbError(
                f"{path} has schema version {version}, this code knows {SCHEMA_VERSION}; "
                "update the code"
            )
        for step in MIGRATIONS[version:]:
            step(db)
        db.execute(
            "INSERT OR REPLACE INTO meta (key, value) VALUES ('schema_version', ?)",
            (str(SCHEMA_VERSION),),
        )
        db.execute("COMMIT")
    except BaseException:
        db.execute("ROLLBACK")
        raise
