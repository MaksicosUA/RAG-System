"""The REST API next to MCP (`make up`, ADR-014): a real `rag serve` with `api.enabled` on a
free port, its own data directory, alias and Redis DB 15. Nothing is written to the index."""

import asyncio
import os
import socket
import subprocess
import sys
import time
import uuid
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest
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


def _config(tmp: Path, port: int) -> tuple[Path, dict[str, str]]:
    real = load_settings()
    data = tmp / "data"
    data.mkdir()
    for name in ("models", "cache"):
        (data / name).symlink_to(real.data_dir / name)
    notes = tmp / "notes"
    notes.mkdir()
    (tmp / "rag.yaml").write_text(
        f"data_dir: {data}\nqdrant:\n  alias: test_api_{uuid.uuid4().hex[:8]}\n"
        f"redis:\n  url: {TEST_REDIS}\nmcp:\n  port: {port}\napi:\n  enabled: true\n"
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


@pytest.fixture(scope="module")
def served(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Served]:
    tmp = tmp_path_factory.mktemp("api")
    port = _free_port()
    data, env = _config(tmp, port)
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
