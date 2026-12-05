"""`rag watch` end to end (`make up`, ADR-013): a real watcher process over a temporary source,
with the real model server and Qdrant in its own alias. A new, a changed and a deleted file
reach search without anyone running `rag ingest`."""

import json
import os
import signal
import subprocess
import sys
import time
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
import redis
from typer.testing import CliRunner

from rag.cli import app
from rag.core.config import load_settings
from rag.ingest.manifest import DocRow, Manifest

pytestmark = pytest.mark.integration

RAG = Path(sys.executable).parent / "rag"
TEST_REDIS = "redis://127.0.0.1:6380/15"  # an L2 key names the index version, not the collection
WAIT_S = 90  # the first run creates the collection; every later one embeds a file or two


class Watched:
    def __init__(self, root: Path, state: Path, env: dict[str, str]) -> None:
        self.root = root
        self.state = state
        self.env = env

    def rows(self) -> dict[str, DocRow]:
        with Manifest.read_only(self.state) as manifest:
            return {r.path: r for r in manifest.documents()}

    def wait(self, what: str, done: Callable[[dict[str, DocRow]], bool]) -> None:
        deadline = time.monotonic() + WAIT_S
        while not done(self.rows()):
            if time.monotonic() > deadline:
                pytest.fail(f"the watcher did not index {what} in {WAIT_S} s: {self.rows()}")
            time.sleep(0.2)

    def search(self, query: str) -> list[dict[str, Any]]:
        with pytest.MonkeyPatch.context() as mp:
            for key, value in self.env.items():
                mp.setenv(key, value)
            result = CliRunner().invoke(app, ["search", query, "--json", "--no-cache"])
        assert result.exit_code == 0, result.output
        return json.loads(result.output)["hits"]


@pytest.fixture(scope="module")
def watched(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Watched]:
    tmp = tmp_path_factory.mktemp("watch")
    real = load_settings()
    alias = f"test_watch_{uuid.uuid4().hex[:8]}"
    data = tmp / "data"
    data.mkdir()
    for name in ("models", "cache"):
        (data / name).symlink_to(real.data_dir / name)
    root = tmp / "notes"
    root.mkdir()
    (root / "keep.md").write_text("# Keep\n\nThis note stays where it is.\n")
    (tmp / "rag.yaml").write_text(
        f"data_dir: {data}\nqdrant:\n  alias: {alias}\n  collection_prefix: {alias}_v\n"
        f"redis:\n  url: {TEST_REDIS}\nwatch:\n  interval_s: 0.5\n  quiet_s: 0.3\n"
    )
    (tmp / "sources.yaml").write_text(
        f"sources:\n  - id: notes\n    kind: files\n    path: {root}\n"
    )
    env = {"RAG_CONFIG": str(tmp / "rag.yaml"), "RAG_SOURCES": str(tmp / "sources.yaml")}
    log = tmp / "watch.log"
    proc = subprocess.Popen(
        [str(RAG), "watch"],
        env={**os.environ, **env},
        stdout=log.open("wb"),
        stderr=subprocess.STDOUT,
    )
    try:
        it = Watched(root, data / "state.db", env)
        it.wait("keep.md", lambda rows: "keep.md" in rows)
        yield it
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(timeout=10) == 0, log.read_text()
        assert "watch: stopped" in log.read_text()
    finally:
        if proc.poll() is None:
            proc.kill()
        url = real.qdrant.url.rstrip("/")
        httpx.post(f"{url}/collections/aliases", json={
            "actions": [{"delete_alias": {"alias_name": alias}}]
        }, timeout=10)  # fmt: skip
        for c in httpx.get(f"{url}/collections", timeout=10).json()["result"]["collections"]:
            if c["name"].startswith(alias):
                httpx.delete(f"{url}/collections/{c['name']}", timeout=10)
        test_db = redis.Redis.from_url(TEST_REDIS)
        test_db.flushdb()
        test_db.close()


def _texts(hits: list[dict[str, Any]], path: str) -> str:
    return "\n".join(h["text"] for h in hits if h["path"] == path)


def test_a_new_file_reaches_search(watched: Watched) -> None:
    (watched.root / "pump.md").write_text("# Pump\n\nThe zebracorn pump moves coolant.\n")
    watched.wait("pump.md", lambda rows: rows.get("pump.md") is not None)
    assert watched.rows()["pump.md"].status == "ok"
    assert "zebracorn" in _texts(watched.search("zebracorn pump"), "pump.md")


def test_a_changed_file_is_searched_in_its_new_version(watched: Watched) -> None:
    path = watched.root / "pump.md"
    if not path.exists():
        path.write_text("# Pump\n\nThe zebracorn pump moves coolant.\n")
        watched.wait("pump.md", lambda rows: "pump.md" in rows)
    before = watched.rows()["pump.md"].content_hash
    path.write_text("# Pump\n\nThe plumbifex valve replaced the pump.\n")
    watched.wait("the change", lambda rows: rows["pump.md"].content_hash != before)
    text = _texts(watched.search("plumbifex valve"), "pump.md")
    assert "plumbifex" in text and "zebracorn" not in text


def test_a_deleted_file_leaves_search(watched: Watched) -> None:
    gone = watched.root / "gone.md"
    gone.write_text("# Gone\n\nA quillometer note that will be deleted.\n")
    watched.wait("gone.md", lambda rows: "gone.md" in rows)
    assert any(h["path"] == "gone.md" for h in watched.search("quillometer"))
    gone.unlink()
    watched.wait("the deletion", lambda rows: "gone.md" not in rows)
    assert all(h["path"] != "gone.md" for h in watched.search("quillometer"))
