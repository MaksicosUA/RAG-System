"""The REST API (ADR-014): token, error format, audit, status, sources, documents, writes,
operations, versions, deletions, locks and callbacks."""

import asyncio
import base64
import contextlib
import json
import os
import threading
import time
from collections.abc import AsyncIterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx
import pytest

from rag.api.app import ApiContext, build_api, operation_info
from rag.api.callbacks import Courier
from rag.api.context import Unindex
from rag.api.db import ApiDb, ArchivedVersion
from rag.api.documents import Scanner
from rag.api.tracking import Tracker, housekeeping
from rag.api.writes import Archive
from rag.core.config import Settings, SourceConfig
from rag.core.errors import IngestLocked
from rag.core.ids import sha256_hex
from rag.ingest.manifest import DocRow, Manifest
from rag.ingest.scanner import ScanResult, scan

TOKEN = "api-token-0123456789"
AUTH = {"authorization": f"Bearer {TOKEN}"}


def row(source_id: str, path: str, status: str = "ok", chunks: int = 2) -> DocRow:
    return DocRow(
        doc_id=f"{source_id}:{path}",
        source_id=source_id,
        path=path,
        doc_type="markdown",
        content_hash="h",
        mtime=1.0,
        size=10,
        chunk_count=chunks if status == "ok" else 0,
        bm25_terms=5,
        indexed_at="2026-12-06T10:00:00Z" if status == "ok" else None,
        status=status,  # type: ignore[arg-type]
        error=None if status == "ok" else "LoaderError: broken",
    )


class World:
    def __init__(self, tmp: Path) -> None:
        self.tmp = tmp
        self.settings = Settings.model_validate({"data_dir": str(tmp / "data")})
        self.sources = []
        for source_id, kind, api in (
            ("articles", "files", {"write": True, "delete": "allow"}),
            ("docs", "files", {}),
            ("repo", "repo", {"delete": "never"}),
        ):
            root = tmp / source_id
            root.mkdir()
            self.sources.append(
                SourceConfig.model_validate(
                    {"id": source_id, "kind": kind, "path": root, "api": api}
                )
            )
        self.ticks = 0
        self.db = ApiDb.open(tmp / "data" / "api.db", now=self.now)
        self.probed = 0
        self.scanner: Scanner = scan

    def now(self) -> str:  # a millisecond per call, from 10:00:00.001
        self.ticks += 1
        return f"2026-12-06T10:00:{self.ticks // 1000:02d}.{self.ticks % 1000:03d}Z"

    def manifest(self) -> Manifest:
        return Manifest.open(self.tmp / "data" / "state.db")

    async def probe(self, settings: Settings) -> list[tuple[str, str, str]]:
        self.probed += 1
        return [("qdrant", "127.0.0.1:6333", "ok"), ("embed", "127.0.0.1:8081", "unavailable")]

    def context(
        self, unindex: Unindex | None = None, callback_secret: str | None = None
    ) -> ApiContext:
        return ApiContext(
            self.settings,
            self.sources,
            self.db,
            TOKEN,
            self.probe,
            self.scanner,
            poll_s=0.01,
            unindex=unindex,
            callback_secret=callback_secret,
        )

    def client(
        self, unindex: Unindex | None = None, callback_secret: str | None = None
    ) -> httpx.AsyncClient:
        app = build_api(self.context(unindex, callback_secret))
        transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 50000))
        return httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8765")


@pytest.fixture
async def world(tmp_path: Path) -> AsyncIterator[World]:
    w = World(tmp_path)
    yield w
    w.db.close()


# --- the token ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"authorization": "Bearer wrong-token-0123456789"},
        {"authorization": TOKEN},
        {"authorization": f"Basic {TOKEN}"},
        {"authorization": f"Bearer {TOKEN}x"},
    ],
)
async def test_every_route_needs_the_api_token(world: World, headers: dict[str, str]) -> None:
    async with world.client() as client:
        for route in ("/api/status", "/api/sources"):
            response = await client.get(route, headers=headers)
            assert response.status_code == 401, route
            assert response.headers["www-authenticate"] == "Bearer"
            body = response.json()
            assert body["error"]["code"] == "unauthorized"
            assert "rag api-token" in body["error"]["message"]
    assert world.probed == 0  # refused before doing anything


async def test_a_refused_request_is_in_the_audit_log(world: World) -> None:
    async with world.client() as client:
        await client.get("/api/status", headers={"user-agent": "n8n/1.0"})
        await client.get("/api/status", headers=AUTH)  # a successful read is not logged
    (entry,) = world.db.audit_entries()
    assert (entry.method, entry.path, entry.status) == ("GET", "/api/status", 401)
    assert (entry.client, entry.remote) == ("n8n/1.0", "127.0.0.1")


async def test_the_schema_is_public(world: World) -> None:
    async with world.client() as client:
        schema = (await client.get("/api/openapi.json")).json()
        docs = await client.get("/api/docs")
    assert {"/api/status", "/api/sources", "/api/documents", "/api/audit"} <= set(schema["paths"])
    assert "/api/documents/{source}/{path}" in schema["paths"]
    assert "HTTPBearer" in schema["components"]["securitySchemes"]
    assert docs.status_code == 200 and "swagger" in docs.text.lower()


# --- errors ------------------------------------------------------------------------------


async def test_unknown_routes_and_methods_answer_in_the_error_format(world: World) -> None:
    async with world.client() as client:
        missing = await client.get("/api/nothing", headers=AUTH)
        wrong = await client.post("/api/status", headers=AUTH)
    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == "not_found"
    assert wrong.status_code == 405
    assert wrong.json()["error"]["code"] == "method_not_allowed"
    statuses = [e.status for e in world.db.audit_entries()]
    assert statuses == [404, 405]


async def test_an_unreadable_index_is_503_not_a_crash(world: World) -> None:
    state = world.tmp / "data" / "state.db"
    state.write_text("not a database")
    async with world.client() as client:
        response = await client.get("/api/sources", headers=AUTH)
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "unavailable"


# --- status ------------------------------------------------------------------------------


async def test_status_of_an_empty_index(world: World) -> None:
    async with world.client() as client:
        response = await client.get("/api/status", headers=AUTH)
    assert response.status_code == 200
    assert response.json() == {
        "index_version": 0,
        "collection": None,
        "services": [
            {"name": "qdrant", "where": "127.0.0.1:6333", "state": "ok"},
            {"name": "embed", "where": "127.0.0.1:8081", "state": "unavailable"},
        ],
        "watch": {"state": "stopped", "pid": None},
        "last_job": None,
        "operations_pending": 0,
    }


async def test_status_shows_the_index_the_last_job_the_watcher_and_the_queue(
    world: World,
) -> None:
    with world.manifest() as manifest:
        manifest.save(row("articles", "a.md"))
        job = manifest.start_job(source_id="articles", path=None, started_at="2026-12-06T10:00:00Z")
        manifest.finish_job(
            job, status="ok", finished_at="2026-12-06T10:00:01Z", stats={"added": 1}, error=None
        )
        manifest.finish(index_version=3, collection="kb_v1")
    ready = world.tmp / "data" / "run" / "watch.ready"
    ready.parent.mkdir(parents=True)
    ready.write_text(f"{os.getpid()}\n")  # a live process
    world.db.add_operation("put", status="written", source_id="articles", path="a.md")
    done = world.db.add_operation("put", status="written", source_id="articles", path="b.md")
    world.db.set_status(done.op_id, "done")
    async with world.client() as client:
        body = (await client.get("/api/status", headers=AUTH)).json()
    assert (body["index_version"], body["collection"]) == (3, "kb_v1")
    assert body["watch"] == {"state": "running", "pid": os.getpid()}
    assert body["last_job"]["status"] == "ok" and body["last_job"]["stats"] == {"added": 1}
    assert body["operations_pending"] == 1


async def test_a_watcher_that_died_counts_as_stopped(world: World) -> None:
    ready = world.tmp / "data" / "run" / "watch.ready"
    ready.parent.mkdir(parents=True)
    ready.write_text("999999999\n")  # no such process
    async with world.client() as client:
        body = (await client.get("/api/status", headers=AUTH)).json()
    assert body["watch"] == {"state": "stopped", "pid": None}


# --- sources -----------------------------------------------------------------------------


async def test_sources_show_the_api_policy_and_what_is_indexed(world: World) -> None:
    with world.manifest() as manifest:
        manifest.save(row("articles", "a.md", chunks=3))
        manifest.save(row("articles", "b.pdf", status="error"))
        manifest.save(row("old", "gone.md"))  # a source removed from sources.yaml
    async with world.client() as client:
        response = await client.get("/api/sources", headers=AUTH)
    assert response.status_code == 200
    by_id = {s["id"]: s for s in response.json()["sources"]}
    assert list(by_id) == ["articles", "docs", "repo", "old"]
    assert by_id["articles"] == {
        "id": "articles",
        "kind": "files",
        "configured": True,
        "path": str(world.tmp / "articles"),
        "write": True,
        "delete": "allow",
        "documents_ok": 1,
        "documents_error": 1,
        "chunks": 3,
        "last_indexed_at": "2026-12-06T10:00:00Z",
    }
    assert (by_id["docs"]["write"], by_id["docs"]["delete"]) == (False, "confirm")
    assert (by_id["repo"]["write"], by_id["repo"]["delete"]) == (False, "never")
    old = by_id["old"]
    assert (old["configured"], old["kind"], old["path"], old["write"], old["delete"]) == (
        False, None, None, False, None,
    )  # fmt: skip
    assert world.probed == 0  # sources need no service


async def test_every_change_is_in_the_audit_log_with_its_operation(world: World) -> None:
    from fastapi import Response

    app = build_api(ApiContext(world.settings, world.sources, world.db, TOKEN, world.probe))

    @app.post("/api/change")  # what the write routes of T-304 will look like
    async def change(response: Response) -> dict[str, str]:
        response.headers["x-operation-id"] = "op-1"
        return {}

    transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 50000))
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8765") as client:
        assert (await client.post("/api/change", headers=AUTH)).status_code == 200
    (entry,) = world.db.audit_entries()
    assert (entry.method, entry.path, entry.status, entry.op_id) == (
        "POST", "/api/change", 200, "op-1",
    )  # fmt: skip


# --- documents ---------------------------------------------------------------------------

T0 = 1_796_000_000.0  # 2026-11-30T00:53:20Z, before the last ingest run of `indexed`


def put(world: World, source_id: str, path: str, content: bytes) -> Path:
    file = world.tmp / source_id / path
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_bytes(content)
    os.utime(file, (T0, T0))
    return file


def indexed(world: World) -> None:
    """articles: a.md indexed, b.md new, c.pdf failed, logo.png skipped; docs: guide/x.md new;
    old (no longer configured): gone.md indexed."""
    put(world, "articles", "a.md", b"# A\n")
    put(world, "articles", "b.md", b"# B\n")
    put(world, "articles", "c.pdf", b"not a pdf")
    put(world, "articles", "logo.png", b"png")
    put(world, "articles", "node_modules/x.md", b"# X\n")
    put(world, "docs", "guide/x.md", b"# X\n")
    with world.manifest() as manifest:
        for source_id, path, content, status in (
            ("articles", "a.md", b"# A\n", "ok"),
            ("articles", "c.pdf", b"", "error"),
            ("old", "gone.md", b"# Gone\n", "ok"),
        ):
            manifest.save(
                DocRow(
                    doc_id=f"{source_id}:{path}",
                    source_id=source_id,
                    path=path,
                    doc_type="markdown",
                    content_hash=sha256_hex(content),
                    mtime=T0,
                    size=len(content) if status == "ok" else 9,
                    chunk_count=2 if status == "ok" else 0,
                    bm25_terms=5,
                    indexed_at="2026-11-30T01:00:00Z" if status == "ok" else None,
                    status=status,  # type: ignore[arg-type]
                    error=None if status == "ok" else "LoaderError: not a PDF",
                )
            )
        job = manifest.start_job(source_id=None, path=None, started_at="2026-11-30T01:00:00Z")
        manifest.finish_job(
            job, status="partial", finished_at="2026-11-30T01:00:05Z", stats={}, error=None
        )


def listed(body: dict[str, object]) -> list[tuple[str, str, str]]:
    docs = body["documents"]
    assert isinstance(docs, list)
    return [(d["source"], d["path"], d["status"]) for d in docs]  # type: ignore[index]


async def test_documents_of_every_source_by_source_and_path(world: World) -> None:
    indexed(world)
    async with world.client() as client:
        response = await client.get("/api/documents", headers=AUTH)
    assert response.status_code == 200
    body = response.json()
    assert listed(body) == [
        ("articles", "a.md", "indexed"),
        ("articles", "b.md", "pending"),
        ("articles", "c.pdf", "error"),
        ("docs", "guide/x.md", "pending"),
        ("old", "gone.md", "indexed"),
    ]  # skipped files only when asked for
    assert (body["total"], body["next_cursor"]) == (5, None)
    a, b, c, _, gone = body["documents"]
    assert a == {
        "source": "articles",
        "path": "a.md",
        "status": "indexed",
        "content_hash": sha256_hex(b"# A\n"),
        "size": 4,
        "modified_at": "2026-11-30T00:53:20Z",
        "doc_type": "markdown",
        "in_index": True,
        "chunks": 2,
        "indexed_at": "2026-11-30T01:00:00Z",
        "error": None,
        "skip_reason": None,
        "locked": False,
    }
    assert (b["content_hash"], b["in_index"]) == (None, False)  # a list hashes no new file
    assert (c["error"], c["in_index"]) == ("LoaderError: not a PDF", False)
    assert (gone["content_hash"], gone["size"], gone["in_index"]) == (None, None, True)


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ({"status": "skipped"}, [("articles", "logo.png", "skipped")]),
        (
            {"status": ["error", "pending"]},
            [
                ("articles", "b.md", "pending"),
                ("articles", "c.pdf", "error"),
                ("docs", "guide/x.md", "pending"),
            ],
        ),
        ({"source": "docs"}, [("docs", "guide/x.md", "pending")]),
        ({"source": "old"}, [("old", "gone.md", "indexed")]),
        ({"source": "repo"}, []),
        ({"prefix": "guide"}, [("docs", "guide/x.md", "pending")]),
        ({"prefix": "guide/x.md/"}, [("docs", "guide/x.md", "pending")]),
        ({"prefix": "gui"}, []),  # a folder, not the start of a name
        (
            {"source": "articles", "prefix": "a.md", "status": "indexed"},
            [("articles", "a.md", "indexed")],
        ),
    ],
)
async def test_documents_are_filtered(
    world: World, query: dict[str, str | list[str]], expected: list[tuple[str, str, str]]
) -> None:
    indexed(world)
    async with world.client() as client:
        body = (await client.get("/api/documents", headers=AUTH, params=query)).json()
    assert listed(body) == expected
    assert body["total"] == len(expected)


async def test_documents_come_page_by_page(world: World) -> None:
    indexed(world)
    pages: list[list[tuple[str, str, str]]] = []
    params: dict[str, str | int] = {"limit": 2}
    async with world.client() as client:
        while True:
            body = (await client.get("/api/documents", headers=AUTH, params=params)).json()
            pages.append(listed(body))
            assert body["total"] == 5
            if body["next_cursor"] is None:
                break
            params["cursor"] = body["next_cursor"]
        everything = listed((await client.get("/api/documents", headers=AUTH)).json())
    assert [len(p) for p in pages] == [2, 2, 1]
    assert [d for p in pages for d in p] == everything
    async with world.client() as client:  # exactly one page: no cursor to a next one
        body = (await client.get("/api/documents", headers=AUTH, params={"limit": 5})).json()
    assert (len(body["documents"]), body["next_cursor"]) == (5, None)


def _cursor(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")


@pytest.mark.parametrize(
    ("query", "status", "code"),
    [
        ({"cursor": "!!!"}, 400, "invalid_cursor"),
        ({"cursor": _cursor(b"[1, 2]")}, 400, "invalid_cursor"),
        ({"cursor": _cursor(b'{"a": 1}')}, 400, "invalid_cursor"),
        ({"cursor": _cursor(b"\xff\xfe")}, 400, "invalid_cursor"),
        ({"prefix": "../articles"}, 400, "invalid_path"),
        ({"prefix": "/etc"}, 400, "invalid_path"),
        ({"source": "nope"}, 404, "not_found"),
        ({"limit": "0"}, 422, "invalid_request"),
        ({"limit": "1001"}, 422, "invalid_request"),
        ({"status": "lost"}, 422, "invalid_request"),
    ],
)
async def test_documents_refuse_bad_parameters(
    world: World, query: dict[str, str], status: int, code: str
) -> None:
    async with world.client() as client:
        response = await client.get("/api/documents", headers=AUTH, params=query)
    assert response.status_code == status
    assert response.json()["error"]["code"] == code
    (entry,) = world.db.audit_entries()
    assert entry.status == status


@pytest.mark.parametrize(
    ("path", "status", "etag", "reason"),
    [
        ("articles/a.md", "indexed", b"# A\n", None),
        ("articles/b.md", "pending", b"# B\n", None),  # alone, a new file is hashed
        ("articles/c.pdf", "error", b"not a pdf", None),
        ("articles/logo.png", "skipped", None, "excluded"),
        ("articles/node_modules/x.md", "skipped", None, "excluded"),  # in a pruned folder
        ("articles/none.md", "missing", None, None),
        ("articles/./docs//none.md", "missing", None, None),
        ("old/gone.md", "indexed", None, None),  # no file to give an ETag for
        ("old/none.md", "missing", None, None),
    ],
)
async def test_one_document_has_its_status_and_the_etag_of_its_file(
    world: World, path: str, status: str, etag: bytes | None, reason: str | None
) -> None:
    indexed(world)
    async with world.client() as client:
        response = await client.get(f"/api/documents/{path}", headers=AUTH)
    assert response.status_code == 200
    body = response.json()
    assert (body["status"], body["skip_reason"]) == (status, reason)
    expected = None if etag is None else sha256_hex(etag)
    assert body["content_hash"] == expected
    assert response.headers.get("etag") == (None if expected is None else f'"{expected}"')


async def test_one_document_path_never_leaves_its_source(world: World) -> None:
    indexed(world)
    outside = world.tmp / "outside"
    outside.mkdir()
    (outside / "secret.md").write_text("secret")
    (world.tmp / "articles" / "link.md").symlink_to(outside / "secret.md")
    (world.tmp / "articles" / "out").symlink_to(outside)
    async with world.client() as client:
        for path, why in (
            ("articles/%2E%2E/docs/guide/x.md", "`..`"),
            ("articles/sub/%2e%2e/%2e%2e/outside/secret.md", "`..`"),
            ("articles//etc/passwd", "absolute"),
            ("articles/%2Fetc%2Fpasswd", "absolute"),
            ("articles/a%00.md", "control character"),
            ("articles/link.md", "`link.md` is a symbolic link"),
            ("articles/out/secret.md", "`out` is a symbolic link"),
            ("articles/", "empty"),
        ):
            response = await client.get(f"/api/documents/{path}", headers=AUTH)
            assert response.status_code == 400, path
            error = response.json()["error"]
            assert error["code"] == "invalid_path" and why in error["message"], path
        missing = await client.get("/api/documents/nope/a.md", headers=AUTH)
    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == "not_found"
    assert [e.status for e in world.db.audit_entries()] == [400] * 8 + [404]


async def test_documents_are_read_off_the_event_loop(world: World) -> None:
    threads: set[int] = set()

    def scanner(source: SourceConfig) -> ScanResult:
        threads.add(threading.get_ident())
        return scan(source)

    world.scanner = scanner
    indexed(world)
    async with world.client() as client:
        assert (await client.get("/api/documents", headers=AUTH)).status_code == 200
        assert (await client.get("/api/documents/articles/a.md", headers=AUTH)).status_code == 200
    assert threads and threading.get_ident() not in threads  # MCP searches do not wait


async def test_a_source_folder_that_is_gone_is_503(world: World) -> None:
    indexed(world)
    (world.tmp / "docs" / "guide" / "x.md").unlink()
    (world.tmp / "docs" / "guide").rmdir()
    (world.tmp / "docs").rmdir()  # an unmounted disk
    async with world.client() as client:
        listed_ = await client.get("/api/documents", headers=AUTH)
        one = await client.get("/api/documents/docs/a.md", headers=AUTH)
    for response in (listed_, one):
        assert response.status_code == 503
        assert response.json()["error"]["code"] == "unavailable"
        assert "not a directory" in response.json()["error"]["message"]


async def test_a_disk_error_is_503(world: World) -> None:
    def scanner(source: SourceConfig) -> ScanResult:
        raise PermissionError(13, "Permission denied", str(source.path))

    world.scanner = scanner
    async with world.client() as client:
        response = await client.get("/api/documents", headers=AUTH)
    assert response.status_code == 503
    assert "Permission denied" in response.json()["error"]["message"]


# --- the audit log -----------------------------------------------------------------------


def logged(world: World, n: int) -> None:
    for i in range(n):  # at 10:00:00.001, .002, ...
        world.db.audit(method="PUT", path=f"/api/x/{i + 1}", status=401, client="n8n")


async def test_the_audit_log_reads_from_a_time_on(world: World) -> None:
    logged(world, 4)
    async with world.client() as client:

        async def ids(**params: str) -> list[int]:
            response = await client.get("/api/audit", headers=AUTH, params=params)
            assert response.status_code == 200, response.text
            return [e["id"] for e in response.json()["entries"]]

        assert await ids() == [1, 2, 3, 4]
        assert await ids(since="2026-12-06T10:00:00Z") == [1, 2, 3, 4]  # .001 is after :00
        assert await ids(since="2026-12-06T10:00:00.003Z") == [3, 4]  # inclusive
        assert await ids(since="2026-12-06T12:00:00.003+02:00") == [3, 4]
        assert await ids(since="2026-12-06T10:00:00.003") == [3, 4]  # no zone: UTC
        assert await ids(since="2026-12-06T10:00:01Z") == []
        body = (await client.get("/api/audit", headers=AUTH)).json()
    first = body["entries"][0]
    assert first == {
        "id": 1,
        "at": "2026-12-06T10:00:00.001Z",
        "method": "PUT",
        "path": "/api/x/1",
        "status": 401,
        "client": "n8n",
        "remote": None,
        "operation_id": None,
        "detail": None,
    }


async def test_the_audit_log_is_read_with_a_cursor_also_for_polling(world: World) -> None:
    logged(world, 3)
    async with world.client() as client:

        async def page(**params: str) -> dict[str, object]:
            response = await client.get("/api/audit", headers=AUTH, params=params)
            assert response.status_code == 200, response.text
            return response.json()

        one = await page(limit="2")
        assert ([e["id"] for e in one["entries"]], one["next_cursor"], one["more"]) == (  # type: ignore[union-attr]
            [1, 2], "2", True,
        )  # fmt: skip
        two = await page(limit="2", cursor="2")
        assert ([e["id"] for e in two["entries"]], two["next_cursor"], two["more"]) == (  # type: ignore[union-attr]
            [3], "3", False,
        )  # fmt: skip
        last = await page(limit="1", cursor="2")  # exactly the last one: nothing more
        assert ([e["id"] for e in last["entries"]], last["more"]) == ([3], False)  # type: ignore[union-attr]
        idle = await page(cursor="3")  # nothing new: the same cursor for the next poll
        assert (idle["entries"], idle["next_cursor"], idle["more"]) == ([], "3", False)
        logged(world, 1)
        later = await page(cursor="3")
        assert ([e["id"] for e in later["entries"]], later["next_cursor"]) == ([4], "4")  # type: ignore[union-attr]
        empty = await page(since="2027-01-01T00:00:00Z")
        assert (empty["entries"], empty["next_cursor"]) == ([], None)


@pytest.mark.parametrize(
    ("query", "status"),
    [
        ({"cursor": "x"}, 400),
        ({"cursor": "-1"}, 400),
        ({"cursor": "\u0663"}, 400),  # a digit, but not an ASCII one
        ({"since": "yesterday"}, 422),
        ({"limit": "0"}, 422),
    ],
)
async def test_the_audit_log_refuses_bad_parameters(
    world: World, query: dict[str, str], status: int
) -> None:
    async with world.client() as client:
        response = await client.get("/api/audit", headers=AUTH, params=query)
    assert response.status_code == status
    assert response.json()["error"]["code"] in ("invalid_cursor", "invalid_request")


# --- writing documents and following operations -----------------------------------------


def ingested(world: World, path: str, *, status: str = "ok", running: bool = False) -> None:
    """What `rag watch` would record after taking articles/`path` as it is on disk now."""
    file = world.tmp / "articles" / path
    st = file.stat()
    with world.manifest() as manifest:
        manifest.save(
            DocRow(
                doc_id=f"articles:{path}",
                source_id="articles",
                path=path,
                doc_type="markdown",
                content_hash=sha256_hex(file.read_bytes()),
                mtime=st.st_mtime,
                size=st.st_size,
                chunk_count=1 if status == "ok" else 0,
                bm25_terms=3,
                indexed_at="2099-01-01T00:00:00Z" if status == "ok" else None,
                status=status,  # type: ignore[arg-type]
                error=None if status == "ok" else "LoaderError: broken",
            )
        )
        job = manifest.start_job(source_id=None, path=None, started_at="2099-01-01T00:00:00Z")
        if not running:
            manifest.finish_job(
                job, status="ok", finished_at="2099-01-01T00:00:01Z", stats={}, error=None
            )


def watch_running(world: World) -> None:
    ready = world.tmp / "data" / "run" / "watch.ready"
    ready.parent.mkdir(parents=True, exist_ok=True)
    ready.write_text(f"{os.getpid()}\n")


async def test_a_put_writes_the_file_and_answers_with_its_operation(world: World) -> None:
    async with world.client() as client:
        response = await client.put(
            "/api/documents/articles/guides/a.md", content=b"# A\n", headers=AUTH
        )
    assert response.status_code == 202
    body = response.json()
    op_id = body["operation_id"]
    assert (world.tmp / "articles" / "guides" / "a.md").read_bytes() == b"# A\n"
    assert response.headers["x-operation-id"] == op_id
    assert response.headers["location"] == f"/api/operations/{op_id}"
    assert response.headers["etag"] == f'"{sha256_hex(b"# A\n")}"'
    assert (body["kind"], body["source"], body["path"], body["status"]) == (
        "write", "articles", "guides/a.md", "written",
    )  # fmt: skip
    assert (body["finished"], body["error"], body["content_hash"]) == (
        False, None, sha256_hex(b"# A\n"),
    )  # fmt: skip
    assert body["detail"] == {"size": 4, "created": True, "unchanged": False}
    assert "`rag watch` is not running" in body["waiting_for"]
    (entry,) = world.db.audit_entries()
    assert (entry.method, entry.path, entry.status, entry.op_id) == (
        "PUT", "/api/documents/articles/guides/a.md", 202, op_id,
    )  # fmt: skip
    assert world.db.versions("articles", "guides/a.md") == []


async def test_a_put_over_a_file_archives_the_old_one(world: World) -> None:
    put(world, "articles", "a.md", b"old")
    async with world.client() as client:
        response = await client.put("/api/documents/articles/a.md", content=b"new", headers=AUTH)
    assert response.status_code == 202
    assert response.json()["detail"]["created"] is False
    (version,) = world.db.versions("articles", "a.md")
    assert (version.content_hash, version.size, version.op_id) == (
        sha256_hex(b"old"), 3, response.json()["operation_id"],
    )  # fmt: skip
    archived = world.tmp / "data" / "archive" / version.content_hash[:2] / version.content_hash
    assert archived.read_bytes() == b"old"
    assert version.expires_at.startswith("2027-03-06")  # 90 days


async def test_if_match_protects_a_change_made_by_someone_else(world: World) -> None:
    put(world, "articles", "a.md", b"theirs")
    theirs = f'"{sha256_hex(b"theirs")}"'
    async with world.client() as client:
        got = await client.get("/api/documents/articles/a.md", headers=AUTH)
        assert got.headers["etag"] == theirs
        stale = await client.put(
            "/api/documents/articles/a.md",
            content=b"mine",
            headers=AUTH | {"if-match": '"0000"'},
        )
        assert stale.status_code == 412
        assert stale.json()["error"]["code"] == "precondition_failed"
        assert stale.headers["etag"] == theirs
        assert (world.tmp / "articles" / "a.md").read_bytes() == b"theirs"
        fresh = await client.put(
            "/api/documents/articles/a.md", content=b"mine", headers=AUTH | {"if-match": theirs}
        )
        assert fresh.status_code == 202
        only_new = await client.put(
            "/api/documents/articles/a.md", content=b"x", headers=AUTH | {"if-none-match": "*"}
        )
        assert only_new.status_code == 412
    assert (world.tmp / "articles" / "a.md").read_bytes() == b"mine"
    assert [e.status for e in world.db.audit_entries()] == [412, 202, 412]


@pytest.mark.parametrize(
    ("url", "status", "code"),
    [
        ("/api/documents/nowhere/a.md", 404, "not_found"),
        ("/api/documents/docs/a.md", 403, "write_not_allowed"),
        ("/api/documents/repo/a.md", 403, "write_not_allowed"),
        ("/api/documents/articles/a.py", 415, "unsupported_type"),
        ("/api/documents/articles/node_modules/a.md", 422, "not_indexable"),
        ("/api/documents/articles/..%2Fdocs%2Fa.md", 400, "invalid_path"),
        ("/api/documents/articles/a%00.md", 400, "invalid_path"),
    ],
)
async def test_a_put_the_source_does_not_allow_is_refused(
    world: World, url: str, status: int, code: str
) -> None:
    async with world.client() as client:
        response = await client.put(url, content=b"# A\n", headers=AUTH)
    assert (response.status_code, response.json()["error"]["code"]) == (status, code)
    assert [p for p in world.tmp.rglob("a.*") if p.is_file()] == []
    assert world.db.pending_operations() == 0
    assert [e.status for e in world.db.audit_entries()] == [status]


async def test_a_put_never_follows_a_symbolic_link(world: World) -> None:
    (world.tmp / "articles" / "out").symlink_to(world.tmp / "docs")
    async with world.client() as client:
        response = await client.put("/api/documents/articles/out/a.md", content=b"x", headers=AUTH)
    assert (response.status_code, response.json()["error"]["code"]) == (400, "invalid_path")
    assert not (world.tmp / "docs" / "a.md").exists()


async def test_too_many_bytes_are_refused_also_without_a_length(world: World) -> None:
    limit = world.sources[0].max_file_bytes

    sent = 0

    async def stream() -> AsyncIterator[bytes]:  # chunked: no Content-Length to go by
        nonlocal sent
        for _ in range(4 * limit // 65536):
            sent += 65536
            yield b"x" * 65536

    async with world.client() as client:
        declared = await client.put(
            "/api/documents/articles/a.md", content=b"x" * (limit + 1), headers=AUTH
        )
        streamed = await client.put("/api/documents/articles/b.md", content=stream(), headers=AUTH)
        binary = await client.put("/api/documents/articles/c.md", content=b"a\0b", headers=AUTH)
    for response in (declared, streamed):
        assert (response.status_code, response.json()["error"]["code"]) == (413, "too_large")
    assert (binary.status_code, binary.json()["error"]["code"]) == (415, "unsupported_type")
    assert list((world.tmp / "articles").iterdir()) == []
    assert sent <= limit + 2 * 65536  # read no further than the limit, not all of it


async def test_an_operation_follows_the_manifest_to_done(world: World) -> None:
    watch_running(world)
    async with world.client() as client:
        op = (
            await client.put("/api/documents/articles/a.md", content=b"# A\n", headers=AUTH)
        ).json()
        url = f"/api/operations/{op['operation_id']}"
        written = (await client.get(url, headers=AUTH)).json()
        assert (written["status"], written["waiting_for"]) == (
            "written", "`rag watch` has not taken the file yet",
        )  # fmt: skip
        ingested(world, "a.md")
        done = (await client.get(url, headers=AUTH)).json()
    assert (done["status"], done["finished"], done["waiting_for"], done["error"]) == (
        "done", True, None, None,
    )  # fmt: skip
    stored = world.db.operation(op["operation_id"])
    assert stored is not None and stored.status == "done"  # kept, not computed every time
    assert world.db.pending_operations() == 0


async def test_an_operation_failed_by_a_service_waits_for_the_retry(world: World) -> None:
    watch_running(world)
    async with world.client() as client:
        op = (
            await client.put("/api/documents/articles/a.md", content=b"# A\n", headers=AUTH)
        ).json()
        ingested(world, "a.md", status="error")
        with world.manifest() as manifest:  # what a model server that is down leaves
            (row,) = [r for r in manifest.documents() if r.path == "a.md"]
            manifest.save(replace(row, error="ProviderUnavailable: cannot connect"))
        url = f"/api/operations/{op['operation_id']}"
        waiting = (await client.get(url, headers=AUTH)).json()
        ingested(world, "a.md")  # the service is back, `rag watch` ran it again
        done = (await client.get(url, headers=AUTH)).json()
    assert (waiting["status"], waiting["finished"], waiting["error"]) == (
        "written", False, "ProviderUnavailable: cannot connect",
    )  # fmt: skip
    assert "a service failed" in waiting["waiting_for"]
    assert (done["status"], done["error"]) == ("done", None)


async def test_an_operation_is_indexing_while_a_later_run_goes_on(world: World) -> None:
    async with world.client() as client:
        op = (
            await client.put("/api/documents/articles/a.md", content=b"# A\n", headers=AUTH)
        ).json()
        with world.manifest() as manifest:
            manifest.start_job(source_id=None, path=None, started_at="2099-01-01T00:00:00Z")
        body = (await client.get(f"/api/operations/{op['operation_id']}", headers=AUTH)).json()
    assert (body["status"], body["finished"], body["waiting_for"]) == ("indexing", False, None)


async def test_an_operation_fails_with_the_ingest_error(world: World) -> None:
    async with world.client() as client:
        op = (
            await client.put("/api/documents/articles/a.md", content=b"# A\n", headers=AUTH)
        ).json()
        ingested(world, "a.md", status="error")
        body = (await client.get(f"/api/operations/{op['operation_id']}", headers=AUTH)).json()
    assert (body["status"], body["finished"], body["error"]) == (
        "failed", True, "LoaderError: broken",
    )  # fmt: skip


async def test_an_operation_is_cancelled_by_a_later_change(world: World) -> None:
    async with world.client() as client:
        first = (
            await client.put("/api/documents/articles/a.md", content=b"1", headers=AUTH)
        ).json()
        second = (
            await client.put("/api/documents/articles/a.md", content=b"2", headers=AUTH)
        ).json()
        ingested(world, "a.md")
        one = (await client.get(f"/api/operations/{first['operation_id']}", headers=AUTH)).json()
        two = (await client.get(f"/api/operations/{second['operation_id']}", headers=AUTH)).json()
        (world.tmp / "articles" / "a.md").unlink()
        put(world, "articles", "b.md", b"x")
        third = (
            await client.put("/api/documents/articles/b.md", content=b"3", headers=AUTH)
        ).json()
        (world.tmp / "articles" / "b.md").unlink()
        gone = (await client.get(f"/api/operations/{third['operation_id']}", headers=AUTH)).json()
    assert (one["status"], one["error"]) == (
        "cancelled", "the file changed again before it was indexed",
    )  # fmt: skip
    assert two["status"] == "done"
    assert (gone["status"], gone["error"]) == (
        "cancelled", "the file went away before it was indexed",
    )  # fmt: skip


async def test_wait_holds_the_answer_until_the_operation_finishes(world: World) -> None:
    async def watch_indexes_it() -> None:
        for _ in range(1000):  # until the API has written the file
            if (world.tmp / "articles" / "a.md").exists():
                break
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.05)
        ingested(world, "a.md")

    async with world.client() as client:
        indexer = asyncio.create_task(watch_indexes_it())
        response = await client.put(
            "/api/documents/articles/a.md?wait=10", content=b"# A\n", headers=AUTH
        )
        await indexer
    assert response.status_code == 202
    assert (response.json()["status"], response.json()["finished"]) == ("done", True)


async def test_wait_stops_at_max_wait_s(world: World) -> None:
    world.settings = Settings.model_validate(
        {"data_dir": str(world.tmp / "data"), "api": {"max_wait_s": 0.2}}
    )
    async with world.client() as client:
        started = time.monotonic()
        response = await client.put(
            "/api/documents/articles/a.md?wait=60", content=b"# A\n", headers=AUTH
        )
        took = time.monotonic() - started
        op_id = response.json()["operation_id"]
        started = time.monotonic()
        again = await client.get(f"/api/operations/{op_id}?wait=60", headers=AUTH)
        took_again = time.monotonic() - started
    assert response.json()["status"] == again.json()["status"] == "written"
    assert 0.2 <= took < 5 and 0.2 <= took_again < 5


async def test_operations_refuse_bad_parameters(world: World) -> None:
    async with world.client() as client:
        unknown = await client.get("/api/operations/nope", headers=AUTH)
        negative = await client.get("/api/operations/nope?wait=-1", headers=AUTH)
        put_negative = await client.put(
            "/api/documents/articles/a.md?wait=-1", content=b"x", headers=AUTH
        )
    assert (unknown.status_code, unknown.json()["error"]["code"]) == (404, "not_found")
    assert negative.status_code == put_negative.status_code == 422
    assert not (world.tmp / "articles" / "a.md").exists()


async def test_writes_and_their_progress_run_off_the_event_loop(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    import rag.api.app as app_module

    threads: set[int] = set()
    real_write = app_module.write_document

    def write_document(*args: Any, **kwargs: Any) -> Any:
        threads.add(threading.get_ident())
        return real_write(*args, **kwargs)

    def scanner(source: SourceConfig) -> ScanResult:
        threads.add(threading.get_ident())
        return scan(source)

    monkeypatch.setattr(app_module, "write_document", write_document)
    world.scanner = scanner
    async with world.client() as client:
        response = await client.put("/api/documents/articles/a.md", content=b"x", headers=AUTH)
    assert response.status_code == 202
    assert len(threads) >= 1 and threading.get_ident() not in threads


# --- retrying a document that failed ----------------------------------------------------


async def test_a_failed_document_is_retried(world: World) -> None:
    indexed(world)  # articles/c.pdf failed and has not changed since
    pdf = world.tmp / "articles" / "c.pdf"
    async with world.client() as client:
        before = (await client.get("/api/documents/articles/c.pdf", headers=AUTH)).json()
        response = await client.post("/api/documents/articles/c.pdf/retry", headers=AUTH)
        after = (await client.get("/api/documents/articles/c.pdf", headers=AUTH)).json()
        op_id = response.json()["operation_id"]
        ingested(world, "c.pdf", status="error")  # it fails again
        failed = (await client.get(f"/api/operations/{op_id}", headers=AUTH)).json()
    assert before["status"] == "error"
    assert response.status_code == 202
    assert response.headers["x-operation-id"] == op_id
    body = response.json()
    assert (body["kind"], body["status"], body["content_hash"]) == (
        "retry", "written", sha256_hex(b"not a pdf"),
    )  # fmt: skip
    assert body["detail"] == {"error": "LoaderError: not a PDF"}
    assert pdf.stat().st_mtime > T0 and pdf.read_bytes() == b"not a pdf"
    assert after["status"] == "pending"  # what makes `rag watch` take it again
    assert (failed["status"], failed["error"]) == ("failed", "LoaderError: broken")
    (entry,) = world.db.audit_entries()
    assert (entry.method, entry.status, entry.op_id) == ("POST", 202, op_id)


async def test_a_retried_document_can_succeed(world: World) -> None:
    indexed(world)
    async with world.client() as client:
        op_id = (await client.post("/api/documents/articles/c.pdf/retry", headers=AUTH)).json()[
            "operation_id"
        ]
        ingested(world, "c.pdf")
        body = (await client.get(f"/api/operations/{op_id}", headers=AUTH)).json()
    assert (body["status"], body["finished"]) == ("done", True)


async def test_a_retry_right_after_a_run_still_reads_as_changed(world: World) -> None:
    put(world, "articles", "c.pdf", b"not a pdf")
    ingested(world, "c.pdf", status="error")  # the run "ended" in 2099: later than now
    async with world.client() as client:
        assert (await client.get("/api/documents/articles/c.pdf", headers=AUTH)).json()[
            "status"
        ] == "error"
        response = await client.post("/api/documents/articles/c.pdf/retry", headers=AUTH)
        after = (await client.get("/api/documents/articles/c.pdf", headers=AUTH)).json()
    assert response.status_code == 202
    assert after["status"] == "pending"


@pytest.mark.parametrize(
    ("url", "status", "code"),
    [
        ("/api/documents/articles/a.md/retry", 409, "not_failed"),  # indexed
        ("/api/documents/articles/b.md/retry", 409, "not_failed"),  # pending
        ("/api/documents/articles/none.md/retry", 409, "not_failed"),  # missing
        ("/api/documents/docs/guide/x.md/retry", 403, "write_not_allowed"),
        ("/api/documents/nowhere/a.md/retry", 404, "not_found"),
        ("/api/documents/articles/..%2Fdocs%2Fx.md/retry", 400, "invalid_path"),
        ("/api/documents/articles/out/c.pdf/retry", 400, "invalid_path"),
    ],
)
async def test_only_a_failed_document_of_a_writable_source_is_retried(
    world: World, url: str, status: int, code: str
) -> None:
    indexed(world)
    (world.tmp / "articles" / "out").symlink_to(world.tmp / "articles")

    def stamps() -> dict[Path, float]:  # of the files in the sources
        roots = [s.path for s in world.sources]
        return {p: p.lstat().st_mtime for r in roots for p in r.rglob("*") if p.is_file()}

    before = stamps()
    async with world.client() as client:
        response = await client.post(url, headers=AUTH)
    assert (response.status_code, response.json()["error"]["code"]) == (status, code)
    assert stamps() == before
    assert world.db.pending_operations() == 0


async def test_operations_are_listed_oldest_first(world: World) -> None:
    async with world.client() as client:
        r1 = await client.put("/api/documents/articles/a.md", content=b"# A\n", headers=AUTH)
        r2 = await client.put("/api/documents/articles/b.md", content=b"# B\n", headers=AUTH)
        body = (await client.get("/api/operations", headers=AUTH)).json()
    ops = body["operations"]
    assert body["more"] is False
    assert isinstance(body["next_cursor"], str)
    assert len(ops) == 2
    assert ops[0]["operation_id"] == r1.json()["operation_id"]
    assert ops[1]["operation_id"] == r2.json()["operation_id"]
    assert ops[0]["kind"] == "write"
    assert ops[1]["kind"] == "write"
    ingested(world, "a.md")
    async with world.client() as client:
        again = (await client.get("/api/operations", headers=AUTH)).json()["operations"]
    assert [(o["path"], o["status"]) for o in again] == [("a.md", "done"), ("b.md", "written")]


async def test_operations_are_polled_with_a_cursor(world: World) -> None:
    async with world.client() as client:
        await client.put("/api/documents/articles/a.md", content=b"# A\n", headers=AUTH)
        await client.put("/api/documents/articles/b.md", content=b"# B\n", headers=AUTH)
        p1 = (await client.get("/api/operations", headers=AUTH, params={"limit": "1"})).json()
        assert len(p1["operations"]) == 1
        assert p1["operations"][0]["path"] == "a.md"
        assert p1["more"] is True
        cursor = p1["next_cursor"]
        p2 = (await client.get("/api/operations", headers=AUTH, params={"cursor": cursor})).json()
        assert len(p2["operations"]) == 1
        assert p2["operations"][0]["path"] == "b.md"
        assert p2["more"] is False
        cursor2 = p2["next_cursor"]
        p3 = (await client.get("/api/operations", headers=AUTH, params={"cursor": cursor2})).json()
        assert p3["operations"] == []
        assert p3["next_cursor"] == cursor2
        await client.put("/api/documents/articles/c.md", content=b"# C\n", headers=AUTH)
        p4 = (await client.get("/api/operations", headers=AUTH, params={"cursor": cursor2})).json()
        assert len(p4["operations"]) == 1
        assert p4["operations"][0]["path"] == "c.md"


async def test_operations_are_filtered_by_status_and_followed(world: World) -> None:
    async with world.client() as client:
        await client.put("/api/documents/articles/a.md", content=b"# A\n", headers=AUTH)
        await client.put("/api/documents/articles/b.md", content=b"# B\n", headers=AUTH)
    ingested(world, "a.md")
    async with world.client() as client:
        done = (await client.get("/api/operations", headers=AUTH, params={"status": "done"})).json()
        assert len(done["operations"]) == 1
        assert done["operations"][0]["path"] == "a.md"
        assert done["operations"][0]["finished"] is True
        params = {"status": "written"}
        written = (await client.get("/api/operations", headers=AUTH, params=params)).json()
        assert len(written["operations"]) == 1
        assert written["operations"][0]["path"] == "b.md"
        both = (
            await client.get(
                "/api/operations", headers=AUTH, params=[("status", "done"), ("status", "written")]
            )
        ).json()
        assert len(both["operations"]) == 2


async def test_operations_from_a_time_on(world: World) -> None:
    async with world.client() as client:
        await client.put("/api/documents/articles/a.md", content=b"# A\n", headers=AUTH)
        late = (
            await client.get(
                "/api/operations", headers=AUTH, params={"since": "2099-01-01T00:00:00Z"}
            )
        ).json()
        assert late["operations"] == []
        assert late["next_cursor"] is None
        early = (
            await client.get(
                "/api/operations", headers=AUTH, params={"since": "2000-01-01T00:00:00Z"}
            )
        ).json()
        assert len(early["operations"]) == 1


async def test_the_operation_list_refuses_bad_parameters(world: World) -> None:
    async with world.client() as client:
        bad_cursor = await client.get("/api/operations", headers=AUTH, params={"cursor": "x"})
        assert bad_cursor.status_code == 400
        assert bad_cursor.json()["error"]["code"] == "invalid_cursor"
        bad_cursor2 = await client.get("/api/operations", headers=AUTH, params={"cursor": "-1"})
        assert bad_cursor2.status_code == 400
        bad_limit0 = await client.get("/api/operations", headers=AUTH, params={"limit": "0"})
        assert bad_limit0.status_code == 422
        bad_limit1001 = await client.get("/api/operations", headers=AUTH, params={"limit": "1001"})
        assert bad_limit1001.status_code == 422
        bad_status = await client.get("/api/operations", headers=AUTH, params={"status": "nope"})
        assert bad_status.status_code == 422
        bad_since = await client.get("/api/operations", headers=AUTH, params={"since": "yesterday"})
        assert bad_since.status_code == 422


# --- races --------------------------------------------------------------------------------


async def test_parallel_puts_with_the_same_if_match_let_exactly_one_through(world: World) -> None:
    put(world, "articles", "a.md", b"original")
    etag = f'"{sha256_hex(b"original")}"'
    async with world.client() as client:
        answers = await asyncio.gather(
            *(
                client.put(
                    "/api/documents/articles/a.md",
                    content=f"v{i}".encode(),
                    headers=AUTH | {"if-match": etag},
                )
                for i in range(8)
            )
        )
    assert sorted(a.status_code for a in answers) == [202] + [412] * 7
    (winner,) = [a for a in answers if a.status_code == 202]
    on_disk = (world.tmp / "articles" / "a.md").read_bytes()
    assert winner.headers["etag"] == f'"{sha256_hex(on_disk)}"'
    versions = world.db.versions("articles", "a.md")
    assert [v.content_hash for v in versions] == [sha256_hex(b"original")]


async def test_parallel_puts_create_one_new_folder(world: World) -> None:
    async with world.client() as client:
        answers = await asyncio.gather(
            *(
                client.put(f"/api/documents/articles/deep/new/f{i}.md", content=b"x", headers=AUTH)
                for i in range(10)
            )
        )
    assert [a.status_code for a in answers] == [202] * 10
    assert len(list((world.tmp / "articles" / "deep" / "new").iterdir())) == 10


async def test_a_folder_swapped_for_a_link_during_the_write_is_not_followed(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rag.api import writes

    outside = world.tmp / "outside"
    outside.mkdir()
    folder = world.tmp / "articles" / "d"
    folder.mkdir()
    real_enter = writes._enter  # pyright: ignore[reportPrivateUsage]

    def swapped(parent: int, name: str, shown: str, create: bool) -> int:
        if name == "d":  # after the path was checked, before the folder is opened
            folder.rmdir()
            folder.symlink_to(outside)
        return real_enter(parent, name, shown, create)

    monkeypatch.setattr(writes, "_enter", swapped)
    async with world.client() as client:
        response = await client.put("/api/documents/articles/d/a.md", content=b"x", headers=AUTH)
    assert (response.status_code, response.json()["error"]["code"]) == (400, "invalid_path")
    assert list(outside.iterdir()) == []


# --- a new version next to the old one, the archive's time ------------------------------


def dropped(world: World, path: str) -> None:
    """What `rag watch` does once articles/`path` is gone: the document leaves the index."""
    with world.manifest() as manifest:
        manifest.delete(f"articles:{path}")


def tracker(world: World) -> Tracker:
    return Tracker(ApiContext(world.settings, world.sources, world.db, TOKEN, world.probe))


async def replace_old(world: World, client: httpx.AsyncClient, body: bytes = b"# New\n") -> Any:
    response = await client.put(
        "/api/documents/articles/new.md?replaces=old.md", content=body, headers=AUTH
    )
    assert response.status_code == 202, response.text
    return response.json()


async def test_a_new_version_is_indexed_before_the_old_one_leaves(world: World) -> None:
    articles = world.tmp / "articles"
    (articles / "old.md").write_bytes(b"# Old\n")
    ingested(world, "old.md")
    watch_running(world)
    async with world.client() as client:
        op = await replace_old(world, client)
        assert (op["kind"], op["status"], op["path"]) == ("replace", "written", "new.md")
        assert op["detail"]["replaces"] == "old.md"
        assert op["detail"]["replaces_hash"] == sha256_hex(b"# Old\n")
        url = f"/api/operations/{op['operation_id']}"
        assert (await client.get(url, headers=AUTH)).json()["status"] == "written"
        assert (articles / "old.md").exists()  # the old one stays until the new one is in
        assert world.db.versions("articles", "old.md") == []
        ingested(world, "new.md")
        leaving = (await client.get(url, headers=AUTH)).json()
        assert not (articles / "old.md").exists()
        assert (leaving["status"], leaving["detail"]["old"]) == ("indexing", "archived")
        assert "removing `old.md`" in leaving["waiting_for"]
        dropped(world, "old.md")
        done = (await client.get(url, headers=AUTH)).json()
    assert (done["status"], done["finished"]) == ("done", True)
    (version,) = world.db.versions("articles", "old.md")
    assert (version.reason, version.op_id, version.content_hash) == (
        "replaced", op["operation_id"], sha256_hex(b"# Old\n"),
    )  # fmt: skip
    assert Archive(world.tmp / "data" / "archive").read(version.content_hash, limit=100) == (
        b"# Old\n"
    )
    assert (articles / "new.md").read_bytes() == b"# New\n"


@pytest.mark.parametrize("outcome", ["failed", "cancelled"])
async def test_a_new_version_that_does_not_make_it_leaves_the_old_one(
    world: World, outcome: str
) -> None:
    articles = world.tmp / "articles"
    (articles / "old.md").write_bytes(b"# Old\n")
    ingested(world, "old.md")
    async with world.client() as client:
        op = await replace_old(world, client)
        if outcome == "failed":
            ingested(world, "new.md", status="error")
        else:
            (articles / "new.md").write_bytes(b"# Edited again\n")
        done = (await client.get(f"/api/operations/{op['operation_id']}", headers=AUTH)).json()
    assert done["status"] == outcome
    assert (articles / "old.md").read_bytes() == b"# Old\n"
    assert world.db.versions("articles", "old.md") == []
    assert "old" not in done["detail"]


async def test_an_old_version_edited_meanwhile_is_kept(world: World) -> None:
    articles = world.tmp / "articles"
    (articles / "old.md").write_bytes(b"# Old\n")
    async with world.client() as client:
        op = await replace_old(world, client)
        (articles / "old.md").write_bytes(b"# Old, edited by hand\n")
        ingested(world, "new.md")
        failed = (await client.get(f"/api/operations/{op['operation_id']}", headers=AUTH)).json()
    assert failed["status"] == "failed"
    assert "`old.md` was kept" in failed["error"] and "has changed" in failed["error"]
    assert (articles / "old.md").read_bytes() == b"# Old, edited by hand\n"
    assert world.db.versions("articles", "old.md") == []


async def test_an_old_version_that_went_away_ends_the_replace(world: World) -> None:
    articles = world.tmp / "articles"
    (articles / "old.md").write_bytes(b"# Old\n")
    async with world.client() as client:
        op = await replace_old(world, client)
        (articles / "old.md").unlink()
        ingested(world, "new.md")
        done = (await client.get(f"/api/operations/{op['operation_id']}", headers=AUTH)).json()
    assert (done["status"], done["detail"]["old"]) == ("done", "gone")
    assert world.db.versions("articles", "old.md") == []


@pytest.mark.parametrize(
    ("replaces", "status", "code"),
    [
        ("missing.md", 404, "not_found"),
        ("new.md", 422, "invalid_request"),
        ("./new.md", 422, "invalid_request"),
        ("../x.md", 400, "invalid_path"),
        ("link.md", 400, "invalid_path"),
        ("old.py", 415, "unsupported_type"),
        ("node_modules/old.md", 422, "not_indexable"),
    ],
)
async def test_a_replace_needs_an_old_file_it_may_remove(
    world: World, replaces: str, status: int, code: str
) -> None:
    articles = world.tmp / "articles"
    (articles / "old.py").write_bytes(b"x = 1\n")
    (articles / "link.md").symlink_to(world.tmp / "docs")
    async with world.client() as client:
        response = await client.put(
            f"/api/documents/articles/new.md?replaces={replaces}", content=b"x", headers=AUTH
        )
    assert (response.status_code, response.json()["error"]["code"]) == (status, code)
    assert not (articles / "new.md").exists()
    assert world.db.pending_operations() == 0


async def test_a_replace_ends_without_anyone_asking(world: World) -> None:
    articles = world.tmp / "articles"
    (articles / "old.md").write_bytes(b"# Old\n")
    ingested(world, "old.md")
    async with world.client() as client:
        op = await replace_old(world, client)
    keeper = tracker(world)
    ingested(world, "new.md")
    assert keeper.follow_pending() == 1
    assert not (articles / "old.md").exists()
    dropped(world, "old.md")
    assert keeper.follow_pending() == 1
    stored = world.db.operation(op["operation_id"])
    assert stored is not None and stored.status == "done"
    assert keeper.follow_pending() == 0


async def test_two_callers_archive_the_old_version_once(world: World) -> None:
    articles = world.tmp / "articles"
    (articles / "old.md").write_bytes(b"# Old\n")
    async with world.client() as client:
        op = await replace_old(world, client)
    ingested(world, "new.md")
    stored = world.db.operation(op["operation_id"])
    assert stored is not None
    first, second = tracker(world), tracker(world)
    # both saw the operation before either archived the old file
    first.refresh(stored)
    again = second.refresh(stored)
    assert again.detail["old"] == "archived"
    assert len(world.db.versions("articles", "old.md")) == 1


async def test_an_archived_old_version_left_by_a_crash_is_removed(world: World) -> None:
    articles = world.tmp / "articles"
    (articles / "old.md").write_bytes(b"# Old\n")
    async with world.client() as client:
        op = await replace_old(world, client)
    ingested(world, "new.md")
    stored = world.db.operation(op["operation_id"])
    assert stored is not None
    # the version was written down, then the process stopped before deleting the file
    crashed = world.db.set_status(
        stored.op_id, "indexing", detail={**stored.detail, "old": "archived"}
    )
    done = tracker(world).refresh(crashed)
    assert not (articles / "old.md").exists()
    assert done.status == "done"


def _archived(world: World, path: str, body: bytes, keep_days: int) -> None:
    archive = Archive(world.tmp / "data" / "archive")
    file = world.tmp / "body"
    file.write_bytes(body)
    with open(file, "rb") as f:
        content_hash, size = archive.store(f.fileno())
    world.db.record_write(
        source_id="articles",
        path=path,
        content_hash="new",
        previous=ArchivedVersion(content_hash, size, None),
        keep_days=keep_days,
    )


async def test_expired_versions_leave_the_archive_and_the_audit_log_says_so(world: World) -> None:
    _archived(world, "a.md", b"shared", keep_days=1)
    _archived(world, "b.md", b"shared", keep_days=30)  # the same bytes, kept longer
    _archived(world, "c.md", b"only c", keep_days=1)
    archive = Archive(world.tmp / "data" / "archive")
    keeper = tracker(world)
    assert keeper.expire("2026-12-06T23:59:59.999Z") == 0
    assert keeper.expire("2026-12-08T00:00:00.000Z") == 2
    assert world.db.versions("articles", "a.md") == world.db.versions("articles", "c.md") == []
    assert len(world.db.versions("articles", "b.md")) == 1
    assert archive.read(sha256_hex(b"shared"), limit=100) == b"shared"  # b.md still needs it
    assert not archive.path_of(sha256_hex(b"only c")).exists()
    entries = [e for e in world.db.audit_entries() if e.method == "EXPIRE"]
    assert [(e.path, e.status, e.client) for e in entries] == [
        ("/api/documents/articles/a.md", 200, "rag serve"),
        ("/api/documents/articles/c.md", 200, "rag serve"),
    ]
    assert entries[0].detail is not None and "bytes are kept" in entries[0].detail
    assert entries[1].detail is not None and "bytes were removed" in entries[1].detail
    assert keeper.expire("2027-01-06T00:00:00.000Z") == 1
    assert not archive.path_of(sha256_hex(b"shared")).exists()


async def test_an_expired_version_whose_bytes_are_gone_says_so(world: World) -> None:
    _archived(world, "a.md", b"lost", keep_days=1)
    Archive(world.tmp / "data" / "archive").path_of(sha256_hex(b"lost")).unlink()
    assert tracker(world).expire("2026-12-08T00:00:00.000Z") == 1
    (entry,) = [e for e in world.db.audit_entries() if e.method == "EXPIRE"]
    assert entry.detail is not None and entry.detail.endswith("its bytes were already gone")
    assert world.db.versions("articles", "a.md") == []


async def test_housekeeping_expires_at_once_and_keeps_following(
    world: World, caplog: pytest.LogCaptureFixture
) -> None:
    calls: list[str] = []

    class Keeper:
        def expire(self) -> int:
            calls.append("expire")
            return 0

        def follow_pending(self) -> int:
            calls.append("follow")
            if calls.count("follow") == 1:
                raise OSError("the disk is gone")
            return 0

    task = asyncio.create_task(
        housekeeping(Keeper(), follow_every_s=0.001, expire_every_s=3600)  # type: ignore[arg-type]
    )
    for _ in range(500):
        if calls.count("follow") >= 3:
            break
        await asyncio.sleep(0.005)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert calls[:2] == ["expire", "follow"]
    assert calls.count("expire") == 1  # not again within the hour
    assert calls.count("follow") >= 3  # a failed round is tried again
    assert "housekeeping failed: the disk is gone" in caplog.text


# --- the history of a document and restoring a version ---------------------------------


async def overwritten(world: World, client: httpx.AsyncClient, *bodies: bytes) -> list[str]:
    """PUT articles/a.md with each body in turn; the operation ids."""
    ids = []
    for body in bodies:
        response = await client.put("/api/documents/articles/a.md", content=body, headers=AUTH)
        assert response.status_code == 202, response.text
        ids.append(response.json()["operation_id"])
    return ids


async def test_the_history_lists_archived_versions_newest_first(world: World) -> None:
    put(world, "articles", "a.md", b"one")
    async with world.client() as client:
        two, three = await overwritten(world, client, b"two", b"three")
        response = await client.get("/api/documents/articles/a.md/history", headers=AUTH)
        empty = await client.get("/api/documents/articles/b.md/history", headers=AUTH)
        document = await client.get("/api/documents/articles/a.md", headers=AUTH)
    assert response.status_code == 200
    body = response.json()
    assert (body["source"], body["path"]) == ("articles", "a.md")
    newer, older = body["versions"]
    assert (newer["content_hash"], newer["size"], newer["reason"], newer["operation_id"]) == (
        sha256_hex(b"two"), 3, "overwritten", three,
    )  # fmt: skip
    assert newer["replaced_by"] == {"path": "a.md", "content_hash": sha256_hex(b"three")}
    assert (older["content_hash"], older["operation_id"]) == (sha256_hex(b"one"), two)
    assert older["replaced_by"] == {"path": "a.md", "content_hash": sha256_hex(b"two")}
    assert older["version"] < newer["version"]
    assert older["modified_at"] is not None
    assert newer["expires_at"].startswith("2027-03-06")
    assert empty.status_code == 200 and empty.json()["versions"] == []
    assert document.json()["path"] == "a.md"  # the document route is still the document
    assert [e.method for e in world.db.audit_entries()] == ["PUT", "PUT"]  # reads are not


async def test_the_history_of_a_replaced_document_names_its_successor(world: World) -> None:
    articles = world.tmp / "articles"
    (articles / "old.md").write_bytes(b"# Old\n")
    async with world.client() as client:
        op = await replace_old(world, client)
        ingested(world, "new.md")
        await client.get(f"/api/operations/{op['operation_id']}", headers=AUTH)
        history = (await client.get("/api/documents/articles/old.md/history", headers=AUTH)).json()
    (version,) = history["versions"]
    assert (version["reason"], version["operation_id"]) == ("replaced", op["operation_id"])
    assert version["replaced_by"] == {"path": "new.md", "content_hash": sha256_hex(b"# New\n")}


@pytest.mark.parametrize(
    ("url", "status", "code"),
    [
        ("/api/documents/nowhere/a.md/history", 404, "not_found"),
        ("/api/documents/articles/..%2Fdocs%2Fa.md/history", 400, "invalid_path"),
    ],
)
async def test_the_history_refuses_bad_paths(
    world: World, url: str, status: int, code: str
) -> None:
    async with world.client() as client:
        response = await client.get(url, headers=AUTH)
    assert (response.status_code, response.json()["error"]["code"]) == (status, code)


async def test_a_version_is_restored_like_a_write(world: World) -> None:
    put(world, "articles", "a.md", b"one")
    async with world.client() as client:
        await overwritten(world, client, b"two")
        (one,) = world.db.versions("articles", "a.md")
        response = await client.post(
            "/api/documents/articles/a.md/restore", json={"version": one.id}, headers=AUTH
        )
        assert response.status_code == 202, response.text
        op = response.json()
        ingested(world, "a.md")
        done = (await client.get(f"/api/operations/{op['operation_id']}", headers=AUTH)).json()
    assert (world.tmp / "articles" / "a.md").read_bytes() == b"one"
    assert (op["kind"], op["path"], op["content_hash"]) == ("restore", "a.md", sha256_hex(b"one"))
    assert op["detail"] == {"size": 3, "created": False, "unchanged": False, "version": one.id}
    assert response.headers["etag"] == f'"{sha256_hex(b"one")}"'
    assert response.headers["x-operation-id"] == op["operation_id"]
    assert done["status"] == "done"
    two, _ = world.db.versions("articles", "a.md")  # what it replaced is kept in turn
    assert (two.content_hash, two.op_id) == (sha256_hex(b"two"), op["operation_id"])
    entry = world.db.audit_entries()[-1]
    assert (entry.method, entry.path, entry.status, entry.op_id) == (
        "POST", "/api/documents/articles/a.md/restore", 202, op["operation_id"],
    )  # fmt: skip


async def test_a_replaced_document_is_restored_next_to_its_successor(world: World) -> None:
    articles = world.tmp / "articles"
    (articles / "old.md").write_bytes(b"# Old\n")
    async with world.client() as client:
        op = await replace_old(world, client)
        ingested(world, "new.md")
        await client.get(f"/api/operations/{op['operation_id']}", headers=AUTH)
        assert not (articles / "old.md").exists()
        (version,) = world.db.versions("articles", "old.md")
        response = await client.post(
            "/api/documents/articles/old.md/restore", json={"version": version.id}, headers=AUTH
        )
    assert response.status_code == 202
    assert response.json()["detail"]["created"] is True
    assert (articles / "old.md").read_bytes() == b"# Old\n"
    assert (articles / "new.md").read_bytes() == b"# New\n"


async def test_a_restore_respects_if_match(world: World) -> None:
    put(world, "articles", "a.md", b"one")
    async with world.client() as client:
        await overwritten(world, client, b"two")
        (one,) = world.db.versions("articles", "a.md")
        url = "/api/documents/articles/a.md/restore"
        stale = await client.post(
            url, json={"version": one.id}, headers=AUTH | {"if-match": f'"{sha256_hex(b"x")}"'}
        )
        fresh = await client.post(
            url, json={"version": one.id}, headers=AUTH | {"if-match": f'"{sha256_hex(b"two")}"'}
        )
    assert (stale.status_code, stale.json()["error"]["code"]) == (412, "precondition_failed")
    assert stale.headers["etag"] == f'"{sha256_hex(b"two")}"'
    assert fresh.status_code == 202
    assert (world.tmp / "articles" / "a.md").read_bytes() == b"one"


@pytest.mark.parametrize(
    ("case", "status", "code"),
    [
        ("unknown version", 404, "not_found"),
        ("another document", 404, "not_found"),
        ("unknown source", 404, "not_found"),
        ("no body", 422, "invalid_request"),
        ("not a number", 422, "invalid_request"),
        ("true", 422, "invalid_request"),
        ("bytes gone", 409, "version_unavailable"),
        ("bytes damaged", 409, "version_unavailable"),
        ("archive link", 409, "version_unavailable"),
        ("too large now", 413, "too_large"),
        ("not writable", 403, "write_not_allowed"),
    ],
)
async def test_a_restore_is_refused(world: World, case: str, status: int, code: str) -> None:
    put(world, "articles", "a.md", b"one")
    put(world, "articles", "b.md", b"bee")
    async with world.client() as client:
        await overwritten(world, client, b"two")
    (one,) = world.db.versions("articles", "a.md")
    stored = Archive(world.tmp / "data" / "archive").path_of(one.content_hash)
    url, body = "/api/documents/articles/a.md/restore", {"version": one.id}
    match case:
        case "unknown version":
            body = {"version": one.id + 100}
        case "another document":
            url = "/api/documents/articles/b.md/restore"
        case "unknown source":
            url = "/api/documents/nowhere/a.md/restore"
        case "no body":
            body = {}
        case "not a number":
            body = {"version": "1"}
        case "true":
            body = {"version": True}
        case "bytes gone":
            stored.unlink()
        case "bytes damaged":
            stored.write_bytes(b"ONE")
        case "archive link":
            stored.unlink()
            stored.symlink_to(world.tmp / "articles" / "b.md")
        case "too large now":
            world.sources[0] = world.sources[0].model_copy(update={"max_file_bytes": 2})
        case "not writable":
            world.sources[0] = world.sources[0].model_copy(
                update={"api": world.sources[0].api.model_copy(update={"write": False})}
            )
    async with world.client() as client:
        response = await client.post(url, json=body, headers=AUTH)
    assert (response.status_code, response.json()["error"]["code"]) == (status, code)
    assert (world.tmp / "articles" / "a.md").read_bytes() == b"two"
    assert len(world.db.versions("articles", "a.md")) == 1
    assert world.db.audit_entries()[-1].status == status


# --- deleting documents, confirmations, locks ---------------------------------------------


def unindexer(world: World, calls: list[tuple[str, str | None]]) -> Unindex:
    """What the API's own ingest of a path does: drop the documents whose files are gone."""

    def unindex(source: SourceConfig, prefix: str | None) -> None:
        calls.append((source.id, prefix))
        with world.manifest() as manifest:
            for r in manifest.documents():
                inside = prefix is None or r.path == prefix or r.path.startswith(prefix + "/")
                if r.source_id == source.id and inside and not (source.path / r.path).exists():
                    manifest.delete(r.doc_id)

    return unindex


def policy(world: World, **api: Any) -> None:
    """Change the `api` settings of `articles`."""
    articles = world.sources[0]
    world.sources[0] = articles.model_copy(update={"api": articles.api.model_copy(update=api)})


def written(world: World, *paths: str) -> None:
    """Files in articles, each indexed."""
    for path in paths:
        put(world, "articles", path, f"# {path}\n".encode())
        ingested(world, path)


async def test_a_document_is_deleted_at_once_where_the_source_allows_it(world: World) -> None:
    written(world, "a.md", "b.md")
    calls: list[tuple[str, str | None]] = []
    async with world.client(unindexer(world, calls)) as client:
        response = await client.delete(
            "/api/documents/articles/a.md", headers=AUTH | {"user-agent": "n8n/1.0"}
        )
        after = (await client.get("/api/documents/articles/a.md", headers=AUTH)).json()
    assert response.status_code == 202, response.text
    op = response.json()
    assert (op["kind"], op["path"], op["status"], op["error"]) == ("delete", "a.md", "done", None)
    assert op["detail"]["removed"] == 1 and op["detail"]["documents"] == 1
    assert response.headers["location"] == f"/api/operations/{op['operation_id']}"
    assert not (world.tmp / "articles" / "a.md").exists()
    assert (world.tmp / "articles" / "b.md").exists()
    assert calls == [("articles", "a.md")]  # only this path is ingested
    assert after["status"] == "missing"
    (version,) = world.db.versions("articles", "a.md")
    assert (version.reason, version.op_id) == ("deleted", op["operation_id"])
    archive = Archive(world.tmp / "data" / "archive")
    assert archive.read(version.content_hash, limit=100) == b"# a.md\n"
    entries = [(e.method, e.path, e.client, e.op_id) for e in world.db.audit_entries()]
    assert entries == [
        ("DELETE", "/api/documents/articles/a.md", "n8n/1.0", op["operation_id"]),  # the file
        ("DELETE", "/api/documents/articles/a.md", "n8n/1.0", op["operation_id"]),  # the request
    ]
    assert world.db.audit_entries()[0].detail == f"moved into the archive as version {version.id}"


async def test_a_deleted_document_waits_while_it_cannot_leave_the_index(world: World) -> None:
    written(world, "a.md")
    attempts: list[str] = []

    def busy(source: SourceConfig, prefix: str | None) -> None:
        attempts.append("busy")
        raise IngestLocked("another ingest is running")

    async with world.client(busy) as client:
        op = (await client.delete("/api/documents/articles/a.md", headers=AUTH)).json()
        assert (op["status"], op["finished"]) == ("indexing", False)
        assert "IngestLocked: another ingest is running" in op["error"]
        assert op["waiting_for"] == "the deleted documents are leaving the index"
        dropped(world, "a.md")  # `rag watch`, or the next try, took it out
        url = f"/api/operations/{op['operation_id']}"
        done = (await client.get(url, headers=AUTH)).json()
    assert (done["status"], done["error"]) == ("done", None)
    assert attempts == ["busy"]


async def test_a_deletion_without_its_own_ingest_waits_for_rag_watch(world: World) -> None:
    written(world, "a.md")
    stored = None
    async with world.client() as client:  # no unindex
        op = (await client.delete("/api/documents/articles/a.md", headers=AUTH)).json()
        assert op["status"] == "indexing"
        dropped(world, "a.md")
        stored = world.db.operation(op["operation_id"])
    assert stored is not None
    assert tracker(world).refresh(stored).status == "done"


async def test_a_confirmed_deletion_waits_for_its_confirmation(world: World) -> None:
    policy(world, delete="confirm")
    written(world, "a.md")
    calls: list[tuple[str, str | None]] = []
    async with world.client(unindexer(world, calls)) as client:
        asked = await client.delete("/api/documents/articles/a.md", headers=AUTH)
        assert asked.status_code == 202
        op = asked.json()
        assert op["status"] == "awaiting_confirmation"
        cid = op["operation_id"]
        assert asked.headers["location"] == f"/api/confirmations/{cid}"
        assert f"POST /api/confirmations/{cid}" in op["waiting_for"]
        assert (world.tmp / "articles" / "a.md").exists() and calls == []
        shown = (await client.get(f"/api/confirmations/{cid}", headers=AUTH)).json()
        assert (shown["status"], shown["prefix"], shown["total"]) == (
            "awaiting_confirmation", "a.md", 1,
        )  # fmt: skip
        assert shown["documents"] == [
            {"path": "a.md", "content_hash": sha256_hex(b"# a.md\n"), "size": 7}
        ]
        assert shown["expires_at"] == "2026-12-06T10:10:00.001Z"  # created at .001 + 10 min
        confirmed = await client.post(f"/api/confirmations/{cid}", headers=AUTH)
    assert confirmed.status_code == 202, confirmed.text
    assert (confirmed.json()["operation_id"], confirmed.json()["status"]) == (cid, "done")
    assert not (world.tmp / "articles" / "a.md").exists()
    assert calls == [("articles", "a.md")]


async def test_a_folder_is_deleted_only_after_its_summary_is_confirmed(world: World) -> None:
    written(world, "docs/a.md", "docs/sub/b.md", "docsx/c.md", "top.md")
    calls: list[tuple[str, str | None]] = []
    async with world.client(unindexer(world, calls)) as client:
        asked = await client.delete("/api/documents?source=articles&prefix=docs", headers=AUTH)
        assert asked.status_code == 202, asked.text
        summary = asked.json()
        assert (summary["status"], summary["source"], summary["prefix"], summary["total"]) == (
            "awaiting_confirmation", "articles", "docs", 2,
        )  # fmt: skip
        assert [d["path"] for d in summary["documents"]] == ["docs/a.md", "docs/sub/b.md"]
        assert all((world.tmp / "articles" / p).exists() for p in ("docs/a.md", "docs/sub/b.md"))
        cid = summary["confirmation_id"]
        done = (await client.post(f"/api/confirmations/{cid}", headers=AUTH)).json()
    assert (done["status"], done["detail"]["removed"]) == ("done", 2)
    articles = world.tmp / "articles"
    assert not (articles / "docs" / "a.md").exists()
    assert not (articles / "docs" / "sub" / "b.md").exists()
    assert (articles / "docsx" / "c.md").exists() and (articles / "top.md").exists()
    assert calls == [("articles", "docs")]
    assert [v.reason for v in world.db.versions("articles", "docs/sub/b.md")] == ["deleted"]
    deleted = [e.path for e in world.db.audit_entries() if (e.detail or "").startswith("moved")]
    assert deleted == ["/api/documents/articles/docs/a.md", "/api/documents/articles/docs/sub/b.md"]


async def test_a_whole_source_is_deleted_by_its_own_ingest(world: World) -> None:
    written(world, "a.md", "docs/b.md")
    calls: list[tuple[str, str | None]] = []
    async with world.client(unindexer(world, calls)) as client:
        summary = (await client.delete("/api/documents?source=articles", headers=AUTH)).json()
        assert (summary["prefix"], summary["total"]) == (None, 2)
        cid = summary["confirmation_id"]
        done = (await client.post(f"/api/confirmations/{cid}?wait=1", headers=AUTH)).json()
    assert done["status"] == "done"
    assert calls == [("articles", None)]  # `rag watch` would refuse: it looks unmounted
    with world.manifest() as manifest:
        assert [r for r in manifest.documents() if r.source_id == "articles"] == []
    assert len(world.db.versions("articles", "a.md")) == 1


async def test_a_confirmation_runs_out_after_ten_minutes(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    written(world, "a.md")
    async with world.client() as client:
        summary = (await client.delete("/api/documents?source=articles", headers=AUTH)).json()
        cid = summary["confirmation_id"]
        monkeypatch.setattr(world.db, "_now", lambda: summary["expires_at"])
        shown = (await client.get(f"/api/confirmations/{cid}", headers=AUTH)).json()
        late = await client.post(f"/api/confirmations/{cid}", headers=AUTH)
    assert shown["status"] == "expired"
    assert (late.status_code, late.json()["error"]["code"]) == (410, "expired")
    assert (world.tmp / "articles" / "a.md").exists()
    stored = world.db.operation(cid)
    assert stored is not None and stored.error == "not confirmed in time; nothing was deleted"


async def test_housekeeping_expires_confirmations_nobody_asks_about(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    written(world, "a.md")
    async with world.client() as client:
        summary = (await client.delete("/api/documents?source=articles", headers=AUTH)).json()
    keeper = tracker(world)
    assert keeper.follow_pending() == 1
    monkeypatch.setattr(world.db, "_now", lambda: "2026-12-06T11:00:00.000Z")
    assert keeper.follow_pending() == 1
    stored = world.db.operation(summary["confirmation_id"])
    assert stored is not None and stored.status == "expired"
    assert keeper.follow_pending() == 0


async def test_a_deletion_can_be_cancelled(world: World) -> None:
    written(world, "a.md")
    async with world.client() as client:
        cid = (await client.delete("/api/documents?source=articles", headers=AUTH)).json()[
            "confirmation_id"
        ]
        cancelled = await client.delete(f"/api/confirmations/{cid}", headers=AUTH)
        again = await client.delete(f"/api/confirmations/{cid}", headers=AUTH)
        late = await client.post(f"/api/confirmations/{cid}", headers=AUTH)
    assert (cancelled.status_code, cancelled.json()["status"]) == (200, "cancelled")
    assert (again.status_code, again.json()["error"]["code"]) == (409, "not_pending")
    assert (late.status_code, late.json()["error"]["code"]) == (409, "not_pending")
    assert (world.tmp / "articles" / "a.md").exists()


async def test_nothing_is_deleted_when_a_document_changed_since_the_summary(world: World) -> None:
    written(world, "a.md", "b.md")
    async with world.client() as client:
        cid = (await client.delete("/api/documents?source=articles", headers=AUTH)).json()[
            "confirmation_id"
        ]
        (world.tmp / "articles" / "b.md").write_bytes(b"# b, edited\n")
        refused = await client.post(f"/api/confirmations/{cid}", headers=AUTH)
        retried = await client.post(f"/api/confirmations/{cid}", headers=AUTH)
    assert (refused.status_code, refused.json()["error"]["code"]) == (
        409, "changed_since_confirmation",
    )  # fmt: skip
    assert "`b.md`" in refused.json()["error"]["message"]
    assert (world.tmp / "articles" / "a.md").exists()
    assert world.db.versions("articles", "a.md") == []
    assert (retried.status_code, retried.json()["error"]["code"]) == (409, "not_pending")
    stored = world.db.operation(cid)
    assert stored is not None and stored.status == "cancelled"


async def test_a_locked_document_is_neither_changed_nor_deleted(world: World) -> None:
    written(world, "a.md", "b.md")
    articles = world.tmp / "articles"
    async with world.client() as client:
        locked = await client.post("/api/documents/articles/a.md/lock", headers=AUTH)
        assert locked.status_code == 200, locked.text
        assert (locked.json()["locked"], locked.json()["path"]) == (True, "a.md")
        one = (await client.get("/api/documents/articles/a.md", headers=AUTH)).json()
        listed = (await client.get("/api/documents?source=articles", headers=AUTH)).json()
        refused = [
            await client.put("/api/documents/articles/a.md", content=b"x", headers=AUTH),
            await client.put(
                "/api/documents/articles/new.md?replaces=a.md", content=b"x", headers=AUTH
            ),
            await client.put(
                "/api/documents/articles/a.md?replaces=b.md", content=b"x", headers=AUTH
            ),
            await client.delete("/api/documents/articles/a.md", headers=AUTH),
            await client.delete("/api/documents?source=articles", headers=AUTH),
        ]
        assert (articles / "a.md").read_bytes() == b"# a.md\n" and (articles / "b.md").exists()
        assert world.db.pending_operations() == 0  # every refusal left nothing behind
        unlocked = await client.delete("/api/documents/articles/a.md/lock", headers=AUTH)
        after = await client.delete("/api/documents/articles/a.md", headers=AUTH)
    assert one["locked"] is True
    assert {d["path"]: d["locked"] for d in listed["documents"]} == {"a.md": True, "b.md": False}
    assert [(r.status_code, r.json()["error"]["code"]) for r in refused] == [(423, "locked")] * 5
    assert "`a.md`" in refused[-1].json()["error"]["message"]
    assert not (articles / "new.md").exists()
    assert unlocked.json() == {
        "source": "articles", "path": "a.md", "locked": False, "locked_at": None,
    }  # fmt: skip
    assert after.status_code == 202 and not (articles / "a.md").exists()
    assert [e.method for e in world.db.audit_entries()][:2] == ["POST", "PUT"]


async def test_a_lock_put_while_waiting_stops_the_confirmed_deletion(world: World) -> None:
    written(world, "a.md")
    async with world.client() as client:
        cid = (await client.delete("/api/documents?source=articles", headers=AUTH)).json()[
            "confirmation_id"
        ]
        await client.post("/api/documents/articles/a.md/lock", headers=AUTH)
        refused = await client.post(f"/api/confirmations/{cid}", headers=AUTH)
    assert (refused.status_code, refused.json()["error"]["code"]) == (423, "locked")
    assert (world.tmp / "articles" / "a.md").exists()
    stored = world.db.operation(cid)
    assert stored is not None and stored.status == "cancelled"


async def test_an_old_version_locked_after_the_replace_was_asked_is_kept(world: World) -> None:
    articles = world.tmp / "articles"
    (articles / "old.md").write_bytes(b"# Old\n")
    async with world.client() as client:
        op = await replace_old(world, client)
        await client.post("/api/documents/articles/old.md/lock", headers=AUTH)
        ingested(world, "new.md")
        failed = (await client.get(f"/api/operations/{op['operation_id']}", headers=AUTH)).json()
    assert failed["status"] == "failed"
    assert failed["error"] == "`old.md` was kept: `old.md` is locked"
    assert (articles / "old.md").exists()


@pytest.mark.parametrize(
    ("change", "url", "status", "code"),
    [
        ({}, "/api/documents/nowhere/a.md", 404, "not_found"),
        ({}, "/api/documents/docs/a.md", 403, "write_not_allowed"),
        ({"delete": "never"}, "/api/documents/articles/a.md", 403, "delete_not_allowed"),
        ({}, "/api/documents/articles/missing.md", 404, "not_found"),
        ({}, "/api/documents/articles/a.py", 415, "unsupported_type"),
        ({}, "/api/documents/articles/..%2Fdocs%2Fa.md", 400, "invalid_path"),
        ({}, "/api/documents?source=articles&prefix=empty", 404, "not_found"),
        ({}, "/api/documents?source=nowhere", 404, "not_found"),
        ({"delete": "never"}, "/api/documents?source=articles", 403, "delete_not_allowed"),
        ({}, "/api/documents?source=docs", 403, "write_not_allowed"),
        ({}, "/api/documents", 422, "invalid_request"),
    ],
)
async def test_a_deletion_the_source_does_not_allow_is_refused(
    world: World, change: dict[str, Any], url: str, status: int, code: str
) -> None:
    written(world, "a.md")
    put(world, "articles", "a.py", b"x = 1\n")
    put(world, "docs", "a.md", b"# A\n")
    policy(world, **change)
    async with world.client() as client:
        response = await client.delete(url, headers=AUTH)
    assert (response.status_code, response.json()["error"]["code"]) == (status, code)
    assert (world.tmp / "articles" / "a.md").exists() and (world.tmp / "docs" / "a.md").exists()
    assert world.db.pending_operations() == 0


async def test_if_match_guards_a_deletion(world: World) -> None:
    written(world, "a.md")
    async with world.client() as client:
        stale = await client.delete(
            "/api/documents/articles/a.md", headers=AUTH | {"if-match": f'"{sha256_hex(b"x")}"'}
        )
        fresh = await client.delete(
            "/api/documents/articles/a.md",
            headers=AUTH | {"if-match": f'"{sha256_hex(b"# a.md\n")}"'},
        )
    assert (stale.status_code, stale.json()["error"]["code"]) == (412, "precondition_failed")
    assert stale.headers["etag"] == f'"{sha256_hex(b"# a.md\n")}"'
    assert fresh.status_code == 202


@pytest.mark.parametrize(
    ("method", "path", "status", "code"),
    [
        ("POST", "/api/documents/articles/missing.md/lock", 404, "not_found"),
        ("POST", "/api/documents/nowhere/a.md/lock", 404, "not_found"),
        ("POST", "/api/documents/articles/..%2Fx.md/lock", 400, "invalid_path"),
        ("GET", "/api/confirmations/nothing", 404, "not_found"),
        ("POST", "/api/confirmations/nothing", 404, "not_found"),
        ("DELETE", "/api/confirmations/nothing", 404, "not_found"),
    ],
)
async def test_locks_and_confirmations_refuse_what_is_not_there(
    world: World, method: str, path: str, status: int, code: str
) -> None:
    async with world.client() as client:
        response = await client.request(method, path, headers=AUTH)
    assert (response.status_code, response.json()["error"]["code"]) == (status, code)


async def test_a_write_is_not_a_confirmation(world: World) -> None:
    async with world.client() as client:
        op = (await client.put("/api/documents/articles/a.md", content=b"x", headers=AUTH)).json()
        response = await client.post(f"/api/confirmations/{op['operation_id']}", headers=AUTH)
    assert (response.status_code, response.json()["error"]["code"]) == (404, "not_found")


async def test_a_file_changed_in_the_last_moment_is_kept(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rag.api import deletes
    from rag.api.writes import WriteRefused

    written(world, "a.md", "b.md")
    real = deletes.remove_document

    def racing(root: Path, path: str, **kwargs: Any) -> Any:
        if path == "b.md":  # someone wrote it after the check
            raise WriteRefused(412, "precondition_failed", "`b.md` has changed")
        return real(root, path, **kwargs)

    monkeypatch.setattr(deletes, "remove_document", racing)
    calls: list[tuple[str, str | None]] = []
    async with world.client(unindexer(world, calls)) as client:
        cid = (await client.delete("/api/documents?source=articles", headers=AUTH)).json()[
            "confirmation_id"
        ]
        done = (await client.post(f"/api/confirmations/{cid}", headers=AUTH)).json()
    assert done["status"] == "done"
    assert done["error"] == "1 changed meanwhile and were kept"
    assert done["detail"]["kept"] == ["b.md"] and done["detail"]["removed"] == 1
    assert not (world.tmp / "articles" / "a.md").exists()
    assert (world.tmp / "articles" / "b.md").exists()


# --- callbacks (ADR-015) -------------------------------------------------------------------

SECRET = "callback-secret-0123456789"
HOOK = "http://127.0.0.1:5678/webhook/rag"
PENDING_CALLBACK = {
    "url": HOOK,
    "status": "pending",
    "attempts": 0,
    "next_attempt_at": None,
    "last_error": None,
}


async def test_a_write_takes_a_callback_and_shows_it(world: World) -> None:
    async with world.client(callback_secret=SECRET) as client:
        response = await client.put(
            "/api/documents/articles/a.md",
            params={"callback_url": HOOK},
            content=b"# A\n",
            headers=AUTH,
        )
        assert response.status_code == 202, response.text
        op_id = response.json()["operation_id"]
        shown = (await client.get(f"/api/operations/{op_id}", headers=AUTH)).json()
        listed = (await client.get("/api/operations", headers=AUTH)).json()["operations"]
    assert response.json()["callback"] == PENDING_CALLBACK
    assert shown["callback"] == PENDING_CALLBACK
    assert [o["callback"] for o in listed] == [PENDING_CALLBACK]
    held = world.db.callback_of(op_id)
    assert held is not None and held.url == HOOK
    (entry,) = world.db.audit_entries()
    assert entry.path == "/api/documents/articles/a.md"  # the address is not in the log


async def test_without_a_callback_the_operation_has_none(world: World) -> None:
    async with world.client(callback_secret=SECRET) as client:
        response = await client.put("/api/documents/articles/a.md", content=b"x", headers=AUTH)
    assert response.json()["callback"] is None
    assert world.db.callback_of(response.json()["operation_id"]) is None


@pytest.mark.parametrize(
    ("secret", "url", "why"),
    [
        (SECRET, "http://example.com/hook", "host 'example.com' is not in api.callbacks.allow"),
        (SECRET, "ftp://127.0.0.1/hook", "only http and https"),
        (SECRET, "http://127.0.0.1/" + "a" * 2048, "longer than 2048 characters"),
        (None, HOOK, "RAG_API_CALLBACK_SECRET"),
    ],
)
async def test_a_bad_callback_changes_nothing(
    world: World, secret: str | None, url: str, why: str
) -> None:
    put(world, "articles", "old.md", b"old")
    async with world.client(callback_secret=secret) as client:
        answers = [
            await client.put(
                "/api/documents/articles/a.md",
                params={"callback_url": url},
                content=b"x",
                headers=AUTH,
            ),
            await client.delete(
                "/api/documents/articles/old.md", params={"callback_url": url}, headers=AUTH
            ),
            await client.delete(
                "/api/documents", params={"source": "articles", "callback_url": url}, headers=AUTH
            ),
        ]
    for answer in answers:
        assert answer.status_code == 422, answer.text
        error = answer.json()["error"]
        assert error["code"] == "invalid_callback"
        assert why in error["message"]
    assert not (world.tmp / "articles" / "a.md").exists()
    assert (world.tmp / "articles" / "old.md").read_bytes() == b"old"
    assert world.db.operations() == []


async def test_a_callback_host_can_be_allowed(world: World) -> None:
    world.settings = world.settings.model_copy(
        update={
            "api": world.settings.api.model_copy(
                update={"callbacks": world.settings.api.callbacks.model_copy(
                    update={"allow": ["n8n.local"]}
                )}
            )
        }
    )  # fmt: skip
    async with world.client(callback_secret=SECRET) as client:
        ok = await client.put(
            "/api/documents/articles/a.md",
            params={"callback_url": "https://N8N.local/webhook/rag"},
            content=b"x",
            headers=AUTH,
        )
        refused = await client.put(
            "/api/documents/articles/b.md",
            params={"callback_url": HOOK},
            content=b"x",
            headers=AUTH,
        )
    assert ok.status_code == 202, ok.text
    assert refused.status_code == 422


async def test_a_retry_and_a_restore_take_a_callback(world: World) -> None:
    indexed(world)  # articles/c.pdf failed
    async with world.client(callback_secret=SECRET) as client:
        retried = await client.post(
            "/api/documents/articles/c.pdf/retry", params={"callback_url": HOOK}, headers=AUTH
        )
        await overwritten(world, client, b"two")
        (one,) = world.db.versions("articles", "a.md")
        restored = await client.post(
            "/api/documents/articles/a.md/restore",
            params={"callback_url": HOOK},
            json={"version": one.id},
            headers=AUTH,
        )
    for answer in (retried, restored):
        assert answer.status_code == 202, answer.text
        assert answer.json()["callback"] == PENDING_CALLBACK


async def test_deletions_take_a_callback(world: World) -> None:
    written(world, "a.md", "docs/b.md")
    calls: list[tuple[str, str | None]] = []
    async with world.client(unindexer(world, calls), callback_secret=SECRET) as client:
        one = await client.delete(
            "/api/documents/articles/a.md", params={"callback_url": HOOK}, headers=AUTH
        )
        many = await client.delete(
            "/api/documents",
            params={"source": "articles", "prefix": "docs", "callback_url": HOOK},
            headers=AUTH,
        )
        cid = many.json()["confirmation_id"]
        confirmed = await client.post(f"/api/confirmations/{cid}", headers=AUTH)
    assert one.status_code == 202, one.text
    assert (one.json()["status"], one.json()["callback"]) == ("done", PENDING_CALLBACK)
    assert many.status_code == 202, many.text
    assert confirmed.json()["status"] == "done"
    assert confirmed.json()["callback"] == PENDING_CALLBACK  # set when asked, kept when confirmed


async def test_housekeeping_sends_the_operation_as_the_api_shows_it(world: World) -> None:
    put(world, "articles", "seed.md", b"seed")
    ctx = world.context(callback_secret=SECRET)
    sent: list[httpx.Request] = []

    def hook(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200)

    courier = Courier(
        world.db,
        world.settings.api.callbacks.allow,
        SECRET,
        lambda op: operation_info(ctx, op).model_dump(mode="json"),
        transport=httpx.MockTransport(hook),
    )
    async with world.client(callback_secret=SECRET) as client:
        op_id = (
            await client.put(
                "/api/documents/articles/a.md",
                params={"callback_url": HOOK},
                content=b"# A\n",
                headers=AUTH,
            )
        ).json()["operation_id"]
        task = asyncio.create_task(
            housekeeping(Tracker(ctx), courier, follow_every_s=0.01, expire_every_s=3600)
        )
        try:
            await asyncio.sleep(0.05)
            assert sent == []  # not finished yet
            ingested(world, "a.md")
            for _ in range(200):
                if sent:
                    break
                await asyncio.sleep(0.01)
        finally:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        shown = (await client.get(f"/api/operations/{op_id}", headers=AUTH)).json()
    [request] = sent
    body = request.read()
    payload = json.loads(body)
    assert (payload["event"], payload["attempt"]) == ("operation.finished", 1)
    assert (payload["operation_id"], payload["status"], payload["finished"]) == (
        op_id,
        "done",
        True,
    )
    assert "callback" not in payload
    assert {k: v for k, v in payload.items() if k not in ("event", "attempt")} == {
        k: v for k, v in shown.items() if k != "callback"
    }
    assert shown["callback"]["status"] == "delivered"
    assert shown["callback"]["attempts"] == 1
