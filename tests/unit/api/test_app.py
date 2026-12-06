"""The REST API skeleton (ADR-014): token, error format, audit, `/api/status`, `/api/sources`."""

import os
from collections.abc import AsyncIterator
from pathlib import Path

import httpx
import pytest

from rag.api.app import ApiContext, build_api
from rag.api.db import ApiDb
from rag.core.config import Settings, SourceConfig
from rag.ingest.manifest import DocRow, Manifest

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
        self.db = ApiDb.open(tmp / "data" / "api.db")
        self.probed = 0

    def manifest(self) -> Manifest:
        return Manifest.open(self.tmp / "data" / "state.db")

    async def probe(self, settings: Settings) -> list[tuple[str, str, str]]:
        self.probed += 1
        return [("qdrant", "127.0.0.1:6333", "ok"), ("embed", "127.0.0.1:8081", "unavailable")]

    def client(self) -> httpx.AsyncClient:
        app = build_api(ApiContext(self.settings, self.sources, self.db, TOKEN, self.probe))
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
    assert {"/api/status", "/api/sources"} <= set(schema["paths"])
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
