"""`rag ingest` and `rag status` (TS§12): output, exit codes, dry run; services are faked."""

import sqlite3
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import pytest
import respx
from typer.testing import CliRunner

from rag import cli
from rag.core.config import ChunkingConfig, Settings
from rag.core.errors import ProviderUnavailable
from rag.core.fakes import HashEmbedder, MemoryIndex, WhitespaceTokenCounter
from rag.ingest.chunkers import Chunker
from rag.ingest.pipeline import Ingester, Planner, ingest_lock
from rag.sparse.encoder import Bm25Encoder

runner = CliRunner()


class DownEmbedder(HashEmbedder):
    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        raise ProviderUnavailable("model server at http://127.0.0.1:8081: connection refused")


class Fakes:
    def __init__(self) -> None:
        self.index = MemoryIndex(dim=8)
        self.embedder: HashEmbedder = HashEmbedder()
        self.built = 0

    @asynccontextmanager
    async def ingester(self, settings: Settings, planner: Planner) -> AsyncIterator[Ingester]:
        self.built += 1
        yield Ingester(
            planner=planner,
            index=self.index,
            embedder=self.embedder,
            chunker=Chunker(ChunkingConfig(), WhitespaceTokenCounter()),
            encoder=lambda avgdl: Bm25Encoder(avgdl=avgdl, k1=1.2, b=0.75),
            lock_path=settings.data_dir / "run" / "ingest.lock",
            collection_prefix=settings.qdrant.collection_prefix,
            embed_batch_size=1,
        )


@pytest.fixture
def setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path, Fakes]:
    """Config in tmp_path with one source `s`; returns (source root, data dir, fakes)."""
    root = tmp_path / "src"
    root.mkdir()
    data = tmp_path / "data"
    (tmp_path / "rag.yaml").write_text(f"data_dir: {data}\n")
    (tmp_path / "sources.yaml").write_text(
        f"sources:\n  - id: s\n    kind: files\n    path: {root}\n"
    )
    monkeypatch.setenv("RAG_CONFIG", str(tmp_path / "rag.yaml"))
    monkeypatch.setenv("RAG_SOURCES", str(tmp_path / "sources.yaml"))
    fakes = Fakes()
    monkeypatch.setattr(cli, "_ingester", fakes.ingester)

    async def services(settings: Settings) -> list[tuple[str, str, str]]:
        return [("qdrant", "127.0.0.1:6333", "ok"), ("redis", "127.0.0.1:6380", "unavailable")]

    monkeypatch.setattr(cli, "_services", services)
    return root, data, fakes


def _write(root: Path, rel: str, text: str) -> None:
    (root / rel).parent.mkdir(parents=True, exist_ok=True)
    (root / rel).write_text(text)


def test_ingest_prints_the_summary_and_exits_0(setup: tuple[Path, Path, Fakes]) -> None:
    root, _, _ = setup
    _write(root, "a.md", "# A\n\nalpha\n")
    _write(root, "b.py", "def f():\n    return 1\n")
    result = runner.invoke(cli.app, ["ingest"])
    assert result.exit_code == 0, result.output
    lines = result.stdout.splitlines()
    assert lines[0].startswith("ingest ok: added 2, updated 0, deleted 0, unchanged 0, skipped 0")
    assert lines[1] == "collection kb_v1, index_version 1"
    result = runner.invoke(cli.app, ["ingest"])
    assert result.exit_code == 0
    assert "added 0, updated 0, deleted 0, unchanged 2" in result.stdout


def test_ingest_exits_3_when_a_document_fails(setup: tuple[Path, Path, Fakes]) -> None:
    root, _, _ = setup
    _write(root, "a.md", "alpha\n")
    (root / "bad.pdf").write_bytes(b"%PDF-1.4 this is not a pdf")
    result = runner.invoke(cli.app, ["ingest"])
    assert result.exit_code == 3, result.output
    assert result.stdout.startswith("ingest partial: added 1,")
    assert ", errors 1," in result.stdout
    assert result.stderr.startswith("error: s/bad.pdf: LoaderError:")


def test_ingest_exits_1_when_a_service_is_down(setup: tuple[Path, Path, Fakes]) -> None:
    root, _, fakes = setup
    for name in "abcd":
        _write(root, f"{name}.md", f"{name}\n")
    fakes.embedder = DownEmbedder()
    result = runner.invoke(cli.app, ["ingest"])
    assert result.exit_code == 1, result.output
    assert "errors 3" in result.stdout and "not processed 1" in result.stdout
    assert "stopped: stopped after 3 documents in a row failed" in result.stderr


def test_ingest_exits_1_while_another_run_holds_the_lock(setup: tuple[Path, Path, Fakes]) -> None:
    root, data, _ = setup
    _write(root, "a.md", "alpha\n")
    with ingest_lock(data / "run" / "ingest.lock"):
        result = runner.invoke(cli.app, ["ingest"])
    assert result.exit_code == 1
    assert result.stderr.startswith("error: another ingest is running")
    assert runner.invoke(cli.app, ["ingest"]).exit_code == 0


def test_dry_run_lists_the_diff_and_touches_nothing(setup: tuple[Path, Path, Fakes]) -> None:
    root, data, fakes = setup
    _write(root, "a.md", "alpha\n")
    result = runner.invoke(cli.app, ["ingest", "--dry-run"])  # before the first run
    assert result.stdout.splitlines() == [
        "dry run (incremental): new 1, changed 0, deleted 0, unchanged 0, skipped 0",
        "  new      s/a.md",
    ]
    assert not data.exists()  # no state.db, no lock file
    assert runner.invoke(cli.app, ["ingest"]).exit_code == 0
    _write(root, "a.md", "alpha changed\n")
    _write(root, "n/b.md", "beta\n")
    before = sqlite3.connect(data / "state.db").execute("SELECT * FROM documents").fetchall()
    with ingest_lock(data / "run" / "ingest.lock"):  # a dry run needs no lock
        result = runner.invoke(cli.app, ["ingest", "--dry-run"])
    assert result.exit_code == 0, result.output
    assert result.stdout.splitlines() == [
        "dry run (incremental): new 1, changed 1, deleted 0, unchanged 0, skipped 0",
        "  new      s/n/b.md",
        "  changed  s/a.md",
    ]
    assert fakes.built == 1  # only the first, real run built an ingester
    after = sqlite3.connect(data / "state.db").execute("SELECT * FROM documents").fetchall()
    assert after == before
    result = runner.invoke(cli.app, ["ingest", "--dry-run", "--rebuild"])
    assert result.stdout.startswith("dry run (rebuild): new 1, changed 1,")


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["ingest", "--source", "nope"], "unknown source 'nope'"),
        (["ingest", "--path", "/"], "is not inside a selected source"),
        (["ingest", "--rebuild", "--source", "s"], "--rebuild indexes every source"),
        (["ingest", "--full", "--rebuild"], "mutually exclusive"),
    ],
)
def test_bad_arguments_exit_2(
    setup: tuple[Path, Path, Fakes], argv: list[str], message: str
) -> None:
    result = runner.invoke(cli.app, argv)
    assert result.exit_code == 2, result.output
    assert message in result.stderr


def test_path_is_taken_from_the_current_directory(
    setup: tuple[Path, Path, Fakes], monkeypatch: pytest.MonkeyPatch
) -> None:
    root, _, _ = setup
    _write(root, "docs/a.md", "alpha\n")
    _write(root, "other/b.md", "beta\n")
    monkeypatch.chdir(root)
    result = runner.invoke(cli.app, ["ingest", "--path", "docs"])
    assert result.exit_code == 0, result.output
    assert "added 1," in result.stdout


def test_a_broken_config_exits_1(setup: tuple[Path, Path, Fakes], tmp_path: Path) -> None:
    (tmp_path / "sources.yaml").write_text("sources: []\n")
    for command in ("ingest", "status"):
        result = runner.invoke(cli.app, [command])
        assert result.exit_code == 1
        assert result.stderr.startswith("error: ")


def test_status_without_an_index(setup: tuple[Path, Path, Fakes]) -> None:
    _, data, _ = setup
    result = runner.invoke(cli.app, ["status"])
    assert result.exit_code == 0, result.output
    assert result.stdout.splitlines() == [
        "index: none yet (run `rag ingest`)",
        "services:",
        "  qdrant  127.0.0.1:6333         ok",
        "  redis   127.0.0.1:6380         unavailable",
    ]
    assert not (data / "state.db").exists()


def test_status_shows_sources_errors_warnings_and_drift(
    setup: tuple[Path, Path, Fakes], tmp_path: Path
) -> None:
    root, data, _ = setup
    _write(root, "a.md", "alpha beta gamma\n")
    (root / "bad.pdf").write_bytes(b"%PDF-1.4 broken")
    (root / "latin1.txt").write_bytes(b"caf\xe9\n")
    other = tmp_path / "other"
    other.mkdir()
    _write(other, "c.md", "gamma\n")
    sources = tmp_path / "sources.yaml"
    sources.write_text(
        f"sources:\n  - id: s\n    kind: files\n    path: {root}\n"
        f"  - id: old\n    kind: files\n    path: {other}\n"
    )
    assert runner.invoke(cli.app, ["ingest"]).exit_code == 3
    sources.write_text(f"sources:\n  - id: s\n    kind: files\n    path: {root}\n")
    db = sqlite3.connect(data / "state.db")
    with db:
        db.execute("UPDATE meta SET value = '100.0' WHERE key = 'bm25_avgdl'")
    result = runner.invoke(cli.app, ["status"])
    assert result.exit_code == 0, result.output
    out = result.stdout
    assert out.startswith("index: collection kb_v1, index_version 1\nlast run: ")
    assert " partial: added 3, updated 0, deleted 0, unchanged 0, skipped 0, errors 1" in out
    assert "bm25 avgdl: stored 100.00, actual " in out
    assert "  drift over 25%: run `rag ingest --full`\n" in out
    assert f"  s                    error 1, ok 2  {root}\n" in out
    assert (
        "  old                  ok 1  not in sources.yaml: `rag ingest --rebuild` drops it\n" in out
    )
    assert "errors (1):\n  s/bad.pdf: LoaderError: " in out
    assert "warnings (1):\n  s/latin1.txt: not valid UTF-8; bytes replaced\n" in out
    assert out.endswith("services:\n  qdrant  127.0.0.1:6333         ok\n"
                        "  redis   127.0.0.1:6380         unavailable\n")  # fmt: skip


def test_status_without_drift_gives_no_advice(setup: tuple[Path, Path, Fakes]) -> None:
    root, _, _ = setup
    _write(root, "a.md", "alpha beta gamma\n")
    assert runner.invoke(cli.app, ["ingest"]).exit_code == 0
    result = runner.invoke(cli.app, ["status"])
    assert "drift 0.0%" in result.stdout
    assert "rag ingest --full" not in result.stdout


class _Redis:
    def __init__(self, error: Exception | None) -> None:
        self.error = error
        self.closed = False

    async def ping(self) -> bool:
        if self.error is not None:
            raise self.error
        return True

    async def aclose(self) -> None:
        self.closed = True


@respx.mock
async def test_services_are_probed_without_leaking_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import redis.asyncio

    respx.get("http://qdrant.test:6333/readyz").mock(return_value=httpx.Response(200))
    respx.get("http://embed.test:8081/health").mock(return_value=httpx.Response(503))
    respx.get("http://rerank.test:8082/health").mock(side_effect=httpx.ConnectError("refused"))
    clients: list[_Redis] = []

    def from_url(url: str, **kwargs: object) -> _Redis:
        clients.append(_Redis(ConnectionError("refused")))
        return clients[-1]

    monkeypatch.setattr(redis.asyncio.Redis, "from_url", from_url)
    settings = Settings.model_validate(
        {
            "qdrant": {"url": "http://qdrant.test:6333"},
            "redis": {"url": "redis://user:secret@redis.test:6380/0"},
            "models": {
                "embed_url": "http://embed.test:8081",
                "rerank_url": "http://rerank.test:8082/",
            },
        }
    )
    assert await cli._services(settings) == [
        ("qdrant", "qdrant.test:6333", "ok"),
        ("redis", "redis.test:6380", "unavailable (ConnectionError)"),
        ("embed", "embed.test:8081", "unhealthy (HTTP 503)"),
        ("rerank", "rerank.test:8082", "unavailable (ConnectError)"),
    ]
    assert clients[0].closed


def test_dry_run_and_status_neither_wait_for_nor_write_the_manifest(
    setup: tuple[Path, Path, Fakes],
) -> None:
    root, data, _ = setup
    _write(root, "a.md", "alpha\n")
    assert runner.invoke(cli.app, ["ingest"]).exit_code == 0
    writer = sqlite3.connect(data / "state.db", isolation_level=None)
    writer.execute("BEGIN IMMEDIATE")
    for argv in (["ingest", "--dry-run"], ["status"]):
        result = runner.invoke(cli.app, argv)
        assert result.exit_code == 0, result.output
    writer.execute("ROLLBACK")
    (data / "state.db").unlink()
    (data / "state.db").write_bytes(b"")  # an empty file is not initialized by a dry run
    result = runner.invoke(cli.app, ["ingest", "--dry-run"])
    assert result.stdout.startswith("dry run (incremental): new 1,")
    assert (data / "state.db").stat().st_size == 0


def test_dry_run_and_status_leave_no_sqlite_files(setup: tuple[Path, Path, Fakes]) -> None:
    root, data, _ = setup
    _write(root, "a.md", "alpha\n")
    assert runner.invoke(cli.app, ["ingest"]).exit_code == 0
    assert sorted(p.name for p in data.iterdir()) == ["run", "state.db"]
    data.chmod(0o555)
    try:
        for argv in (["ingest", "--dry-run"], ["status"]):
            result = runner.invoke(cli.app, argv)
            assert result.exit_code == 0, result.output
    finally:
        data.chmod(0o755)
    assert sorted(p.name for p in data.iterdir()) == ["run", "state.db"]
