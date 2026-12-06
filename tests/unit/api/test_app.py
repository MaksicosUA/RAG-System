"""The REST API (ADR-014): token, error format, audit, status, sources, documents."""

import base64
import os
import threading
from collections.abc import AsyncIterator
from pathlib import Path

import httpx
import pytest

from rag.api.app import ApiContext, build_api
from rag.api.db import ApiDb
from rag.api.documents import Scanner
from rag.core.config import Settings, SourceConfig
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

    def client(self) -> httpx.AsyncClient:
        app = build_api(
            ApiContext(self.settings, self.sources, self.db, TOKEN, self.probe, self.scanner)
        )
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
