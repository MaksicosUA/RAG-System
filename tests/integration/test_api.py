"""The REST API next to MCP (`make up`, ADR-014): a real `rag serve` with `api.enabled` on a
free port, its own data directory, alias and Redis DB 15. `indexed` and `writing` write to the
index (a real `rag ingest`, a real `rag watch`) in their own collections, dropped at the end."""

import asyncio
import hashlib
import json
import os
import signal
import socket
import subprocess
import sys
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import httpx
import pytest
import redis
from mcp import Client

from rag.api.db import ApiDb
from rag.core.config import load_settings

pytestmark = pytest.mark.integration

RAG = Path(sys.executable).parent / "rag"
TEST_REDIS = "redis://127.0.0.1:6380/15"
TOKEN = f"test-api-{uuid.uuid4().hex}"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _listening(port: int) -> bool:
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", port)) == 0


class Served:
    def __init__(self, url: str, data: Path, env: dict[str, str]) -> None:
        self.url = url
        self.data = data
        self.env = env
        self.notes = data.parent / "notes"

    def get(self, path: str, **params: str) -> httpx.Response:
        auth = {"authorization": f"Bearer {TOKEN}"}
        return httpx.get(f"{self.url}/api{path}", headers=auth, params=params, timeout=30)

    def send(
        self, method: str, path: str, content: bytes | None = None, **headers: str
    ) -> httpx.Response:
        """A change, waiting up to a minute for it to be indexed. `wait` is merged into the
        query of `path`: httpx would drop that query if it were passed as `params`."""
        auth = {"authorization": f"Bearer {TOKEN}", **headers}
        return httpx.request(
            method,
            httpx.URL(f"{self.url}/api{path}").copy_merge_params({"wait": "60"}),
            headers=auth,
            content=content,
            timeout=90,
        )

    def search(self, query: str) -> list[dict[str, object]]:
        result = subprocess.run(
            [str(RAG), "search", query, "--json", "--no-cache"],
            env=self.env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        return json.loads(result.stdout)["hits"]


def _config(
    tmp: Path, port: int, alias: str | None = None, extra: str = ""
) -> tuple[Path, dict[str, str]]:
    real = load_settings()
    alias = alias or f"test_api_{uuid.uuid4().hex[:8]}"
    data = tmp / "data"
    data.mkdir()
    for name in ("models", "cache"):
        (data / name).symlink_to(real.data_dir / name)
    notes = tmp / "notes"
    notes.mkdir()
    (tmp / "rag.yaml").write_text(
        f"data_dir: {data}\nqdrant:\n  alias: {alias}\n  collection_prefix: {alias}_v\n"
        f"redis:\n  url: {TEST_REDIS}\nmcp:\n  port: {port}\napi:\n  enabled: true\n{extra}"
    )
    (tmp / "sources.yaml").write_text(
        f"sources:\n  - id: notes\n    kind: files\n    path: {notes}\n"
        "    api: {write: true, delete: confirm}\n"
    )
    env = {
        **os.environ,
        "RAG_CONFIG": str(tmp / "rag.yaml"),
        "RAG_SOURCES": str(tmp / "sources.yaml"),
        "RAG_API_TOKEN_FILE": str(tmp / "no-token-file"),
    }
    env.pop("RAG_API_TOKEN", None)
    env.pop("RAG_MCP_TOKEN", None)
    return data, env


@contextmanager
def _serving(tmp: Path, port: int, data: Path, env: dict[str, str]) -> Iterator[Served]:
    env["RAG_API_TOKEN"] = TOKEN
    log = tmp / "serve.log"
    proc = subprocess.Popen(
        [str(RAG), "serve"], env=env, stdout=log.open("wb"), stderr=subprocess.STDOUT
    )
    try:
        deadline = time.monotonic() + 60
        while not _listening(port):
            if proc.poll() is not None or time.monotonic() > deadline:
                pytest.fail(f"rag serve did not start: {log.read_text()[-2000:]}")
            time.sleep(0.2)
        yield Served(f"http://127.0.0.1:{port}", data, env)
    finally:
        proc.terminate()
        proc.wait(timeout=30)
    assert "api: serving on" in log.read_text()


@pytest.fixture(scope="module")
def served(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Served]:
    tmp = tmp_path_factory.mktemp("api")
    port = _free_port()
    data, env = _config(tmp, port)
    with _serving(tmp, port, data, env) as it:
        yield it


GOOD = b"# Pump\n\nThe zebracorn pump moves coolant through the loop.\n"


@pytest.fixture(scope="module")
def indexed(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Served]:
    """`notes` after a real `rag ingest`: pump.md indexed, broken.pdf failed."""
    tmp = tmp_path_factory.mktemp("api-indexed")
    port = _free_port()
    alias = f"test_api_{uuid.uuid4().hex[:8]}"
    data, env = _config(tmp, port, alias)
    (tmp / "notes" / "pump.md").write_bytes(GOOD)
    (tmp / "notes" / "broken.pdf").write_bytes(b"this is not a PDF at all")
    try:
        ingest = subprocess.run(
            [str(RAG), "ingest"], env=env, capture_output=True, text=True, timeout=300
        )
        assert ingest.returncode == 3, ingest.stdout + ingest.stderr  # partial: one failed
        with _serving(tmp, port, data, env) as it:
            yield it
    finally:
        _drop(alias)


def _drop(alias: str) -> None:
    """The test's alias, its collections and Redis DB 15."""
    url = load_settings().qdrant.url.rstrip("/")
    httpx.post(f"{url}/collections/aliases", json={
        "actions": [{"delete_alias": {"alias_name": alias}}]
    }, timeout=10)  # fmt: skip
    for c in httpx.get(f"{url}/collections", timeout=10).json()["result"]["collections"]:
        if c["name"].startswith(alias):
            httpx.delete(f"{url}/collections/{c['name']}", timeout=10)
    test_db = redis.Redis.from_url(TEST_REDIS)
    test_db.flushdb()
    test_db.close()


def test_status_and_sources_answer_with_the_token(served: Served) -> None:
    auth = {"authorization": f"Bearer {TOKEN}"}
    status = httpx.get(f"{served.url}/api/status", headers=auth, timeout=10)
    assert status.status_code == 200, status.text
    body = status.json()
    assert {s["name"]: s["state"] for s in body["services"]} == {
        "qdrant": "ok", "redis": "ok", "embed": "ok"
    }  # fmt: skip
    assert body["index_version"] == 0 and body["watch"]["state"] == "stopped"
    sources = httpx.get(f"{served.url}/api/sources", headers=auth, timeout=10).json()
    (notes,) = sources["sources"]
    assert (notes["id"], notes["write"], notes["delete"]) == ("notes", True, "confirm")


def test_without_the_token_the_api_refuses_and_logs_it(served: Served) -> None:
    response = httpx.get(f"{served.url}/api/status", headers={"user-agent": "probe/1"}, timeout=10)
    assert response.status_code == 401
    assert response.json()["error"]["code"] == "unauthorized"
    db = ApiDb.open(served.data / "api.db")
    try:
        assert any(e.status == 401 and e.client == "probe/1" for e in db.audit_entries())
    finally:
        db.close()


def test_mcp_still_answers_on_the_same_port(served: Served) -> None:
    async def sources() -> object:
        async with Client(f"{served.url}/mcp") as client:
            return await client.call_tool("list_sources", {})

    result = asyncio.run(sources())
    assert not result.is_error  # type: ignore[attr-defined]


def test_serve_with_the_api_but_without_a_token_does_not_start(tmp_path: Path) -> None:
    _, env = _config(tmp_path, _free_port())
    result = subprocess.run(
        [str(RAG), "serve"], env=env, capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 1
    assert "no API token: run `rag api-token`" in result.stderr


def test_documents_after_a_real_ingest(indexed: Served) -> None:
    listing = indexed.get("/documents")
    assert listing.status_code == 200, listing.text
    by_path = {d["path"]: d for d in listing.json()["documents"]}
    assert {p: d["status"] for p, d in by_path.items()} == {
        "broken.pdf": "error", "pump.md": "indexed",
    }  # fmt: skip
    assert by_path["pump.md"]["chunks"] >= 1 and by_path["pump.md"]["in_index"]
    assert by_path["broken.pdf"]["error"] and not by_path["broken.pdf"]["in_index"]
    one = indexed.get("/documents/notes/pump.md")
    digest = hashlib.sha256(GOOD).hexdigest()
    assert one.headers["etag"] == f'"{digest}"' and one.json()["content_hash"] == digest


def test_a_changed_or_new_file_is_pending_and_a_touched_one_is_not(indexed: Served) -> None:
    pump = indexed.notes / "pump.md"
    later = time.time() + 5
    os.utime(pump, (later, later))  # the same bytes, a new mtime
    assert indexed.get("/documents/notes/pump.md").json()["status"] == "indexed"
    (indexed.notes / "new.md").write_text("# New\n")
    edited = GOOD + b"\nThe valve leaks.\n"
    pump.write_bytes(edited)
    one = indexed.get("/documents/notes/pump.md")
    assert one.json()["status"] == "pending" and one.json()["in_index"]
    assert one.headers["etag"] == f'"{hashlib.sha256(edited).hexdigest()}"'
    pending = indexed.get("/documents", status="pending").json()["documents"]
    assert [d["path"] for d in pending] == ["new.md", "pump.md"]


def test_a_path_out_of_the_source_is_refused_and_logged(indexed: Served) -> None:
    (indexed.notes / "link.md").symlink_to(indexed.data / "api.db")
    for path in ("/documents/notes/%2E%2E/data/api.db", "/documents/notes/link.md"):
        response = indexed.get(path)
        assert response.status_code == 400, path
        assert response.json()["error"]["code"] == "invalid_path"
    entries = indexed.get("/audit").json()["entries"]
    assert [(e["path"], e["status"]) for e in entries][-2:] == [
        ("/api/documents/notes/../data/api.db", 400), ("/api/documents/notes/link.md", 400),
    ]  # fmt: skip


# --- writing through the API, indexed by a real `rag watch` ------------------------------


@pytest.fixture(scope="module")
def writing(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Served]:
    """`rag serve` with the API and `rag watch` over an empty `notes`."""
    tmp = tmp_path_factory.mktemp("api-writing")
    port = _free_port()
    alias = f"test_api_{uuid.uuid4().hex[:8]}"
    data, env = _config(tmp, port, alias, "watch:\n  interval_s: 0.5\n  quiet_s: 0.3\n")
    ready = data / "run" / "watch.ready"
    log = tmp / "watch.log"
    watch = subprocess.Popen(
        [str(RAG), "watch", "--ready-file", str(ready)],
        env=env,
        stdout=log.open("wb"),
        stderr=subprocess.STDOUT,
    )
    try:
        deadline = time.monotonic() + 60
        while not ready.exists():
            if watch.poll() is not None or time.monotonic() > deadline:
                pytest.fail(f"rag watch did not start: {log.read_text()[-2000:]}")
            time.sleep(0.2)
        with _serving(tmp, port, data, env) as it:
            yield it
        watch.send_signal(signal.SIGTERM)
        assert watch.wait(timeout=30) == 0, log.read_text()[-2000:]
    finally:
        if watch.poll() is None:
            watch.kill()
        _drop(alias)


def _texts(hits: list[dict[str, object]], path: str) -> str:
    return "\n".join(str(h["text"]) for h in hits if h["path"] == path)


QUOKKA = b"# Quokkafern\n\nThe quokkafern filter keeps the coolant loop clean.\n"


def test_a_document_written_through_the_api_is_found_by_search(writing: Served) -> None:
    status = writing.get("/status").json()
    assert status["watch"]["state"] == "running"
    put = writing.send("PUT", "/documents/notes/guides/quokka.md", QUOKKA)
    assert put.status_code == 202, put.text
    op = put.json()
    assert (op["kind"], op["status"], op["finished"], op["error"]) == ("write", "done", True, None)
    assert put.headers["etag"] == f'"{hashlib.sha256(QUOKKA).hexdigest()}"'
    assert (writing.notes / "guides" / "quokka.md").read_bytes() == QUOKKA
    one = writing.get("/documents/notes/guides/quokka.md").json()
    assert (one["status"], one["in_index"]) == ("indexed", True)
    assert "quokkafern" in _texts(writing.search("quokkafern filter"), "guides/quokka.md")


def test_a_replaced_document_is_searched_in_its_new_version(writing: Served) -> None:
    old = b"# Valve\n\nThe zebracorn valve leaks at night.\n"
    new = b"# Valve\n\nThe plumbifex valve replaced the old one.\n"
    first = writing.send("PUT", "/documents/notes/valve.md", old)
    assert first.json()["status"] == "done", first.text
    etag = writing.get("/documents/notes/valve.md").headers["etag"]
    stale = writing.send("PUT", "/documents/notes/valve.md", new, **{"if-match": '"0000"'})
    assert (stale.status_code, stale.headers["etag"]) == (412, etag)
    second = writing.send("PUT", "/documents/notes/valve.md", new, **{"if-match": etag})
    assert second.status_code == 202, second.text
    assert (second.json()["status"], second.json()["detail"]["created"]) == ("done", False)
    text = _texts(writing.search("plumbifex valve"), "valve.md")
    assert "plumbifex" in text and "zebracorn" not in text
    digest = hashlib.sha256(old).hexdigest()
    assert (writing.data / "archive" / digest[:2] / digest).read_bytes() == old


def test_a_failed_document_fails_and_is_retried_by_watch(writing: Served) -> None:
    put = writing.send("PUT", "/documents/notes/broken.pdf", b"this is not a PDF at all")
    assert put.status_code == 202, put.text
    assert (put.json()["status"], put.json()["finished"]) == ("failed", True), put.text
    assert put.json()["error"]
    jobs = writing.get("/status").json()["last_job"]["job_id"]
    retry = writing.send("POST", "/documents/notes/broken.pdf/retry")
    assert retry.status_code == 202, retry.text
    assert (retry.json()["kind"], retry.json()["status"]) == ("retry", "failed"), retry.text
    assert writing.get("/status").json()["last_job"]["job_id"] != jobs  # indexed again
    listed = writing.get("/operations").json()["operations"]
    assert [(o["kind"], o["path"]) for o in listed][-2:] == [
        ("write", "broken.pdf"), ("retry", "broken.pdf"),
    ]  # fmt: skip


def test_a_new_version_takes_the_old_ones_place_and_the_old_one_comes_back(
    writing: Served,
) -> None:
    old = b"# Gadget\n\nThe snarkwidget gadget hums when it is cold.\n"
    new = b"# Gadget\n\nThe glimmerbolt gadget is quiet in any weather.\n"
    first = writing.send("PUT", "/documents/notes/gadget-v1.md", old)
    assert first.json()["status"] == "done", first.text
    replace = writing.send("PUT", "/documents/notes/gadget-v2.md?replaces=gadget-v1.md", new)
    assert replace.status_code == 202, replace.text
    op = replace.json()
    assert (op["kind"], op["status"], op["detail"]["old"]) == ("replace", "done", "archived")
    assert not (writing.notes / "gadget-v1.md").exists()
    assert _texts(writing.search("snarkwidget gadget"), "gadget-v1.md") == ""
    assert "glimmerbolt" in _texts(writing.search("glimmerbolt gadget"), "gadget-v2.md")

    history = writing.get("/documents/notes/gadget-v1.md/history").json()
    (version,) = history["versions"]
    assert (version["reason"], version["content_hash"]) == (
        "replaced", hashlib.sha256(old).hexdigest(),
    )  # fmt: skip
    assert version["replaced_by"]["path"] == "gadget-v2.md"

    restored = writing.send(
        "POST",
        "/documents/notes/gadget-v1.md/restore",
        json.dumps({"version": version["version"]}).encode(),
        **{"content-type": "application/json"},
    )
    assert restored.status_code == 202, restored.text
    assert (restored.json()["kind"], restored.json()["status"]) == ("restore", "done")
    assert (writing.notes / "gadget-v1.md").read_bytes() == old
    assert "snarkwidget" in _texts(writing.search("snarkwidget gadget"), "gadget-v1.md")


def test_a_locked_document_stays(writing: Served) -> None:
    body = b"# Keep\n\nThe quillobar note must stay.\n"
    assert writing.send("PUT", "/documents/notes/keep.md", body).json()["status"] == "done"
    assert writing.send("POST", "/documents/notes/keep.md/lock").json()["locked"] is True
    refused = writing.send("DELETE", "/documents/notes/keep.md")
    assert (refused.status_code, refused.json()["error"]["code"]) == (423, "locked")
    assert writing.send("DELETE", "/documents/notes/keep.md/lock").json()["locked"] is False
    assert (writing.notes / "keep.md").read_bytes() == body


def test_a_whole_source_is_deleted_after_its_confirmation(writing: Served) -> None:
    """The last test of the module: it empties `notes`. `rag watch` takes an emptied source
    for an unmounted disk and keeps its documents; the API's own ingest drops them."""
    for name in ("old-1.md", "old-2.md"):
        body = f"# {name}\n\nThe frobnitzel archive {name} is obsolete.\n".encode()
        put = writing.send("PUT", f"/documents/notes/obsolete/{name}", body)
        assert put.json()["status"] == "done", put.text
    assert _texts(writing.search("frobnitzel archive"), "obsolete/old-1.md")
    summary = writing.send("DELETE", "/documents?source=notes")
    assert summary.status_code == 202, summary.text
    paths = [d["path"] for d in summary.json()["documents"]]
    assert {"obsolete/old-1.md", "obsolete/old-2.md", "keep.md"} <= set(paths)
    assert summary.json()["total"] == len(paths)
    cid = summary.json()["confirmation_id"]
    assert (writing.notes / "obsolete" / "old-1.md").exists()  # nothing yet
    done = writing.send("POST", f"/confirmations/{cid}")
    assert done.status_code == 202, done.text
    assert (done.json()["status"], done.json()["detail"]["removed"]) == (
        "done", len(paths),
    ), done.text  # fmt: skip
    assert not (writing.notes / "obsolete" / "old-1.md").exists()
    assert writing.get("/documents", source="notes").json()["documents"] == []
    assert writing.search("frobnitzel archive") == []
    history = writing.get("/documents/notes/obsolete/old-1.md/history").json()
    assert [v["reason"] for v in history["versions"]] == ["deleted"]
    assert writing.get("/status").json()["watch"]["state"] == "running"
