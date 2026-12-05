"""`rag eval` end to end (`make up`): the fixture corpus in its own alias, a small dataset with a
section, a page and a filter, every mode against the real models, Qdrant and Redis."""

import json
import shutil
import uuid
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest
import redis
from typer.testing import CliRunner

from rag.cache import PIPELINE_VERSION
from rag.cli import app
from rag.core.config import load_settings

pytestmark = pytest.mark.integration

CORPUS = Path(__file__).parents[1] / "fixtures" / "corpus"
TEST_REDIS = "redis://127.0.0.1:6380/15"  # an L2 key names the index version, not the collection

DATASET = [
    {"id": "f1", "query": "UserStore get_user_by_id", "relevant": [{"path": "src/app.py"}],
     "tags": ["code", "exact-identifier"]},
    {"id": "f2", "query": "how do I install it on Linux without root",
     "relevant": [{"path": "guide.md", "section": "Install"}], "tags": ["docs"]},
    {"id": "f3", "query": "fuse the dense and sparse branches",
     "relevant": [{"path": "manual.pdf", "page": 2}, {"path": "page.html"}], "tags": ["pdf"]},
    {"id": "f4", "query": "what was written in the session", "relevant": [
        {"path": "2026-11-24-note.md", "source_id": "memory", "section": "Done"}],
     "filters": {"source_id": ["memory"]}, "tags": ["memory"]},
]  # fmt: skip


@pytest.fixture(scope="module")
def env(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    tmp = tmp_path_factory.mktemp("eval")
    real = load_settings()
    alias = f"test_eval_{uuid.uuid4().hex[:8]}"
    data = tmp / "data"
    data.mkdir()
    for name in ("models", "cache"):
        (data / name).symlink_to(real.data_dir / name)
    root = tmp / "corpus"
    shutil.copytree(CORPUS, root)
    (tmp / "rag.yaml").write_text(
        f"data_dir: {data}\nqdrant:\n  alias: {alias}\n  collection_prefix: {alias}_v\n"
        f"redis:\n  url: {TEST_REDIS}\n"
    )
    (tmp / "sources.yaml").write_text(
        "sources:\n"
        f"  - id: repo\n    kind: repo\n    path: {root / 'repo'}\n"
        f"  - id: docs\n    kind: files\n    path: {root / 'docs'}\n"
        f"  - id: memory\n    kind: memory\n    path: {root / 'memory'}\n"
    )
    (tmp / "set.jsonl").write_text("\n".join(json.dumps(q) for q in DATASET) + "\n")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("RAG_CONFIG", str(tmp / "rag.yaml"))
        mp.setenv("RAG_SOURCES", str(tmp / "sources.yaml"))
        result = CliRunner().invoke(app, ["ingest"])
        assert result.exit_code == 0, result.output
        mp.chdir(tmp)
        try:
            yield tmp
        finally:
            url = real.qdrant.url.rstrip("/")
            httpx.post(f"{url}/collections/aliases", json={
                "actions": [{"delete_alias": {"alias_name": alias}}]
            }, timeout=10)  # fmt: skip
            collections = httpx.get(f"{url}/collections", timeout=10).json()["result"]
            for c in collections["collections"]:
                if c["name"].startswith(alias):
                    httpx.delete(f"{url}/collections/{c['name']}", timeout=10)
            test_db = redis.Redis.from_url(TEST_REDIS)
            test_db.flushdb()
            test_db.close()


def test_rag_eval_measures_every_mode(env: Path) -> None:
    result = CliRunner().invoke(app, ["eval", "--dataset", "set.jsonl", "--out", "reports"])
    assert result.exit_code == 0, result.output
    (data,) = (env / "reports").glob("*-set.json")
    report = json.loads(data.read_text(encoding="utf-8"))
    assert report["index_version"] == 1 and report["pipeline_ver"].startswith(
        f"{PIPELINE_VERSION}:"
    )
    by_mode = {m["mode"]: m for m in report["modes"]}
    assert list(by_mode) == ["bm25", "dense", "hybrid", "hybrid+rerank"]
    best = by_mode["hybrid+rerank"]
    ranks = {q["id"]: q["first_rank"] for q in best["queries"]}
    assert ranks["f1"] == 1 and all(rank is not None for rank in ranks.values()), ranks
    assert best["scores"]["recall"] == 1.0
    assert best["cache_hits"] == len(DATASET)  # the second cached run is answered by Redis
    latency = best["latency_ms"]
    assert 0 < latency["p50"] <= latency["p95"] and latency["p95_cached"] < latency["p50"]
    # The section is resolved against the stored text: f2's hit is guide.md's Install section.
    (f2,) = [q for q in best["queries"] if q["id"] == "f2"]
    first = f2["hits"][f2["first_rank"] - 1]
    assert first["path"] == "guide.md" and first["lines"][0] <= 9
    markdown = (env / "reports" / data.name.replace(".json", ".md")).read_text(encoding="utf-8")
    assert "| hybrid+rerank | 1.000 |" in markdown
    assert "how do I install" not in markdown


def test_rag_eval_refuses_a_section_that_is_not_there(env: Path) -> None:
    (env / "bad.jsonl").write_text(
        json.dumps(
            {"id": "b1", "query": "q", "relevant": [{"path": "guide.md", "section": "Windows"}]}
        )
        + "\n"
    )
    result = CliRunner().invoke(app, ["eval", "--dataset", "bad.jsonl", "--out", "reports"])
    assert result.exit_code == 1
    assert "b1: guide.md has no sections 'Windows'" in result.output
