"""`rag ingest` end to end on the running services (`make up`): Qdrant, the model server, the real
tokenizer and grammars. Each test gets its own alias and collections and a state.db in tmp_path;
the tokenizer and grammars come from the project's data/ through symlinks."""

import asyncio
import os
import shutil
import sqlite3
import subprocess
import sys
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from typer.testing import CliRunner

from rag.cli import app
from rag.core.api import SearchFilters
from rag.core.config import QdrantConfig, load_settings
from rag.core.ids import doc_id
from rag.core.types import Candidate, ChunkPayload, StoreQuery
from rag.ingest.pipeline import ingest_lock
from rag.providers import HttpEmbedder
from rag.sparse.encoder import Bm25Encoder
from rag.store import QdrantIndex

pytestmark = pytest.mark.integration

CORPUS = Path(__file__).parents[1] / "fixtures" / "corpus"
runner = CliRunner()


class World:
    def __init__(self, root: Path, data: Path, alias: str, qdrant: str) -> None:
        self.root = root
        self.data = data
        self.alias = alias
        self.qdrant = qdrant

    def rest(self, method: str, path: str, **kwargs: Any) -> Any:
        response = httpx.request(method, f"{self.qdrant}{path}", timeout=10, **kwargs)
        response.raise_for_status()
        return response.json()["result"]

    def alias_target(self) -> str | None:
        aliases = self.rest("GET", "/aliases")["aliases"]
        return next((a["collection_name"] for a in aliases if a["alias_name"] == self.alias), None)

    def collections(self) -> set[str]:
        names = {c["name"] for c in self.rest("GET", "/collections")["collections"]}
        return {n for n in names if n.startswith(self.alias)}

    def count(self, **flt: Any) -> int:
        body: dict[str, Any] = {"exact": True}
        if flt:
            key, value = next(iter(flt.items()))
            body["filter"] = {"must": [{"key": key, "match": {"value": value}}]}
        return self.rest("POST", f"/collections/{self.alias}/points/count", json=body)["count"]

    def manifest_chunks(self) -> int:
        db = sqlite3.connect(self.data / "state.db")
        query = "SELECT SUM(chunk_count) FROM documents WHERE status = 'ok'"
        return db.execute(query).fetchone()[0]


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[World]:
    settings = load_settings()
    alias = f"test_ingest_{uuid.uuid4().hex[:8]}"
    data = tmp_path / "data"
    data.mkdir()
    for name in ("models", "cache"):  # the tokenizer and the tree-sitter grammars
        (data / name).symlink_to(settings.data_dir / name)
    root = tmp_path / "corpus"
    shutil.copytree(CORPUS, root)
    (tmp_path / "rag.yaml").write_text(
        f"data_dir: {data}\nqdrant:\n  alias: {alias}\n  collection_prefix: {alias}_v\n"
    )
    (tmp_path / "sources.yaml").write_text(
        "sources:\n"
        f"  - id: repo\n    kind: repo\n    path: {root / 'repo'}\n"
        f"  - id: docs\n    kind: files\n    path: {root / 'docs'}\n"
        f"  - id: memory\n    kind: memory\n    path: {root / 'memory'}\n"
    )
    monkeypatch.setenv("RAG_CONFIG", str(tmp_path / "rag.yaml"))
    monkeypatch.setenv("RAG_SOURCES", str(tmp_path / "sources.yaml"))
    world = World(root, data, alias, settings.qdrant.url.rstrip("/"))
    yield world
    if world.alias_target() is not None:
        world.rest("POST", "/collections/aliases", json={
            "actions": [{"delete_alias": {"alias_name": alias}}]
        })  # fmt: skip
    for name in world.collections():
        world.rest("DELETE", f"/collections/{name}")


def _ingest(*argv: str) -> str:
    result = runner.invoke(app, ["ingest", *argv])
    assert result.exit_code == 0, result.output
    return result.stdout


def test_the_corpus_is_indexed_once_and_a_second_run_changes_nothing(world: World) -> None:
    out = _ingest()
    assert out.startswith("ingest ok: added 9, updated 0, deleted 0, unchanged 0, skipped ")
    assert f"collection {world.alias}_v1, index_version 1" in out
    assert world.alias_target() == f"{world.alias}_v1"
    assert world.count() == world.manifest_chunks() > 9
    point = world.rest(
        "POST", f"/collections/{world.alias}/points/scroll", json={"limit": 1, "with_payload": True}
    )["points"][0]
    assert set(point["payload"]) == set(ChunkPayload.__annotations__)
    assert point["payload"]["index_version"] == 1
    out = _ingest()
    assert out.startswith("ingest ok: added 0, updated 0, deleted 0, unchanged 9,")
    assert "index_version 1" in out


def test_a_change_a_deletion_and_a_rebuild(world: World) -> None:
    _ingest()
    app_py = world.root / "repo" / "src" / "app.py"
    app_py.write_text(app_py.read_text() + "\n\ndef added_later() -> int:\n    return 42\n")
    (world.root / "docs" / "guide.md").unlink()
    out = _ingest()
    assert out.startswith("ingest ok: added 0, updated 1, deleted 1, unchanged 7,")
    assert world.count(doc_id=doc_id("docs", "guide.md")) == 0
    assert world.count() == world.manifest_chunks()
    before = world.count()
    out = _ingest("--rebuild")
    assert f"collection {world.alias}_v2, index_version 3" in out
    assert world.alias_target() == f"{world.alias}_v2"
    assert world.collections() == {f"{world.alias}_v2"}
    assert world.count() == before


def test_hybrid_search_finds_an_identifier_of_the_corpus(world: World) -> None:
    _ingest()  # the CLI runs its own event loop, so this test is not async
    avgdl = float(
        sqlite3.connect(world.data / "state.db")
        .execute("SELECT value FROM meta WHERE key = 'bm25_avgdl'")
        .fetchone()[0]
    )
    hits = asyncio.run(_search(world, "UserStore", avgdl))
    assert hits[0].payload["path"] == "src/app.py"
    hits = asyncio.run(_search(world, "HttpServerError", avgdl))
    assert hits[0].payload["path"] == "src/pkg/util.ts"
    # Code-aware BM25: get_user_by_id (Python) and getUserById (TypeScript) are the same terms.
    hits = asyncio.run(_search(world, "get_user_by_id", avgdl))
    assert {h.payload["path"] for h in hits[:2]} == {"src/app.py", "src/pkg/util.ts"}


async def _search(world: World, query: str, avgdl: float) -> list[Candidate]:
    settings = load_settings()
    embedder = HttpEmbedder(settings.models)
    index = QdrantIndex(
        QdrantConfig(url=world.qdrant, alias=world.alias), settings.models.embed_dim
    )
    try:
        return await index.store().search(
            StoreQuery(
                dense=await embedder.embed_query(query),
                sparse=Bm25Encoder(avgdl=avgdl, k1=1.2, b=0.75).encode_query(query),
                filters=SearchFilters(),
                prefetch_limit=20,
                limit=3,
            )
        )
    finally:
        await embedder.aclose()
        await index.aclose()


def test_another_process_is_locked_out_while_a_run_holds_the_lock(world: World) -> None:
    rag = Path(sys.executable).parent / "rag"
    with ingest_lock(world.data / "run" / "ingest.lock"):
        result = subprocess.run(
            [str(rag), "ingest"], capture_output=True, text=True, env=os.environ.copy(), timeout=60
        )
    assert result.returncode == 1, result.stdout + result.stderr
    assert "error: another ingest is running" in result.stderr
    assert world.collections() == set()  # refused before the index was touched
