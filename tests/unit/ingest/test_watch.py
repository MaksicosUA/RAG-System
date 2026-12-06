"""`rag watch` (ADR-013) on fakes: the real planner and ingester over an in-memory index, a
clock the tests move by hand, and failures switched on per test."""

import asyncio
import logging
import os
import shutil
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from rag.core.config import SourceConfig, WatchConfig
from rag.core.errors import LoaderError, ProviderUnavailable, StoreError
from rag.core.fakes import HashEmbedder, MemoryIndex
from rag.core.ids import chunk_id, sha256_hex
from rag.core.types import Chunk, Document
from rag.ingest.loaders import load_file
from rag.ingest.manifest import DocRow, Manifest
from rag.ingest.pipeline import (
    Ingester,
    IngestOptions,
    IngestReport,
    Planner,
    ingest_lock,
)
from rag.ingest.watch import (
    MAX_BACKOFF_S,
    POLL_SHARE,
    IngestRunner,
    Watcher,
    ready_file,
    running_pid,
)
from rag.sparse.encoder import Bm25Encoder

INTERVAL, QUIET = 5.0, 2.0


class WholeChunker:
    """One chunk per non-empty document."""

    def chunk(self, doc: Document) -> list[Chunk]:
        if not doc.text.strip():
            return []
        embed = f"File: {doc.path}\n\n{doc.text}"
        return [
            Chunk(
                chunk_id=chunk_id(doc.doc_id, 0),
                doc_id=doc.doc_id,
                chunk_index=0,
                text=doc.text,
                embed_text=embed,
                token_count=len(embed.split()),
                content_hash=sha256_hex(embed),
                start_line=1,
                end_line=max(1, len(doc.text.splitlines())),
                page_start=None,
                page_end=None,
                symbol=None,
            )
        ]


class SwitchEmbedder(HashEmbedder):
    """`HashEmbedder` that fails like a stopped model server while `down`, and waits for
    `gate` when one is set."""

    def __init__(self) -> None:
        super().__init__(dim=8)
        self.down = False
        self.gate: asyncio.Event | None = None
        self.entered = asyncio.Event()

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        self.entered.set()
        if self.gate is not None:
            await self.gate.wait()
        if self.down:
            raise ProviderUnavailable("model server at http://fake: connection refused")
        return await super().embed_documents(texts)


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@dataclass
class World:
    """Sources in a temporary directory, the manifest file and every fake of the ingest."""

    tmp: Path
    sources: list[SourceConfig]
    index: MemoryIndex = field(default_factory=MemoryIndex)
    embedder: SwitchEmbedder = field(default_factory=SwitchEmbedder)
    clock: Clock = field(default_factory=Clock)
    runs: list[IngestOptions] = field(default_factory=list[IngestOptions])
    broken: set[str] = field(default_factory=set[str])  # file names that fail to load
    fail_start: Exception | None = None  # raised by the run before it does anything
    finished: asyncio.Event = field(default_factory=asyncio.Event)  # set after every run
    _mtime: int = 1_000_000

    @property
    def state(self) -> Path:
        return self.tmp / "data" / "state.db"

    @property
    def lock(self) -> Path:
        return self.tmp / "data" / "run" / "ingest.lock"

    def root(self, source_id: str = "s") -> Path:
        return next(s.path for s in self.sources if s.id == source_id)

    def write(self, rel: str, text: str, source_id: str = "s") -> Path:
        """Write a file with a new, strictly later mtime."""
        path = self.root(source_id) / rel
        path.write_text(text)
        return self.touch(rel, source_id)

    def touch(self, rel: str, source_id: str = "s") -> Path:
        path = self.root(source_id) / rel
        self._mtime += 10
        os.utime(path, (self._mtime, self._mtime))
        return path

    def rows(self) -> dict[str, DocRow]:
        with Manifest.read_only(self.state) as manifest:
            return {f"{r.source_id}/{r.path}": r for r in manifest.documents()}

    def _load(self, path: Path, source: SourceConfig) -> Document:
        if path.name in self.broken:
            raise LoaderError(path, "broken")
        return load_file(path, source)

    @asynccontextmanager
    async def ingester(self, planner: Planner) -> AsyncIterator[IngestRunner]:
        yield Recorder(
            self,
            Ingester(
                planner=planner,
                index=self.index,
                embedder=self.embedder,
                chunker=WholeChunker(),
                encoder=lambda avgdl: Bm25Encoder(avgdl=avgdl, k1=1.2, b=0.75),
                lock_path=self.lock,
                collection_prefix="kb_v",
                embed_batch_size=32,
                load=self._load,
            ),
        )

    def watcher(self, **kwargs: float) -> Watcher:
        return Watcher(
            sources=self.sources,
            state=self.state,
            ingester=self.ingester,
            config=WatchConfig(interval_s=INTERVAL, quiet_s=QUIET),
            clock=self.clock,
            **kwargs,
        )

    async def settle(self, watcher: Watcher) -> list[float]:
        """Step until a step neither runs nor waits for quiet; the pauses on the way."""
        pauses: list[float] = []
        for _ in range(10):
            before = len(self.runs)
            pauses.append(await watcher.step())
            if len(self.runs) == before and pauses[-1] != QUIET:
                return pauses
        raise AssertionError(f"the watcher never settled: {pauses}")


class Recorder:
    """Records each run's options and can fail it before it starts."""

    def __init__(self, world: World, inner: Ingester) -> None:
        self._world = world
        self._inner = inner

    async def run(self, options: IngestOptions, *, job_id: str | None = None) -> IngestReport:
        self._world.runs.append(options)
        try:
            if self._world.fail_start is not None:
                raise self._world.fail_start
            return await self._inner.run(options, job_id=job_id)
        finally:
            self._world.finished.set()


def make_world(tmp: Path, *source_ids: str) -> World:
    sources: list[SourceConfig] = []
    for source_id in source_ids or ("s",):
        root = tmp / "sources" / source_id
        root.mkdir(parents=True)
        sources.append(SourceConfig(id=source_id, kind="files", path=root, respect_gitignore=False))
    return World(tmp=tmp, sources=sources)


@pytest.fixture
def world(tmp_path: Path) -> World:
    return make_world(tmp_path)


# --- quiet changes -----------------------------------------------------------------------


async def test_without_changes_nothing_runs_and_nothing_is_written(world: World) -> None:
    watcher = world.watcher()
    assert [await watcher.step() for _ in range(3)] == [INTERVAL] * 3
    assert world.runs == []
    assert not world.state.exists()  # polls only read


async def test_a_new_file_is_indexed_once_its_change_stays_quiet(world: World) -> None:
    watcher = world.watcher()
    world.write("a.md", "alpha\n")
    assert await watcher.step() == QUIET  # seen: wait whether it changes again
    assert world.runs == []
    assert await watcher.step() == INTERVAL  # the same: indexed
    assert world.runs == [IngestOptions(sources=("s",))]
    assert world.rows()["s/a.md"].status == "ok"
    assert await watcher.step() == INTERVAL
    assert len(world.runs) == 1


async def test_a_file_that_keeps_changing_waits_until_it_is_quiet(world: World) -> None:
    watcher = world.watcher()
    world.write("a.md", "one\n")
    assert await watcher.step() == QUIET
    world.write("a.md", "one two\n")
    assert await watcher.step() == QUIET
    world.write("a.md", "one two three\n")
    assert await watcher.step() == QUIET
    assert world.runs == []
    await watcher.step()
    assert len(world.runs) == 1
    assert world.rows()["s/a.md"].size == len("one two three\n")


async def test_changes_that_never_settle_are_indexed_after_the_longest_wait(
    world: World,
) -> None:
    watcher = world.watcher(max_wait_s=60)
    for i in range(4):  # 0, 20, 40 s: still changing, still waiting
        world.write("a.md", "x" * (i + 1))
        if i < 3:
            assert await watcher.step() == QUIET
            world.clock.now += 20
    assert world.clock.now - 1000 == 60
    await watcher.step()  # 60 s after the first change: indexed although it changed again
    assert len(world.runs) == 1


async def test_only_the_sources_that_changed_are_ingested(tmp_path: Path) -> None:
    world = make_world(tmp_path, "a", "b")
    world.write("x.md", "in a\n", "a")
    world.write("y.md", "in b\n", "b")
    watcher = world.watcher()
    await world.settle(watcher)
    assert world.runs == [IngestOptions(sources=("a", "b"))]
    world.write("y.md", "in b, changed\n", "b")
    await world.settle(watcher)
    assert world.runs[-1] == IngestOptions(sources=("b",))


async def test_a_deleted_file_leaves_the_index(world: World) -> None:
    world.write("a.md", "alpha\n")
    world.write("b.md", "beta\n")
    watcher = world.watcher()
    await world.settle(watcher)
    (world.root() / "b.md").unlink()
    await world.settle(watcher)
    assert len(world.runs) == 2
    assert list(world.rows()) == ["s/a.md"]


async def test_a_touched_file_reaches_the_manifest_once_without_embedding(
    world: World,
) -> None:
    world.write("a.md", "alpha\n")
    watcher = world.watcher()
    await world.settle(watcher)
    touched = world.touch("a.md")  # the same content, a new mtime: every poll would hash it
    calls = world.embedder.calls
    await world.settle(watcher)
    assert len(world.runs) == 2
    assert world.rows()["s/a.md"].mtime == touched.stat().st_mtime
    assert world.embedder.calls == calls
    assert await watcher.step() == INTERVAL  # the manifest has caught up: nothing pending
    assert len(world.runs) == 2


async def test_every_new_change_waits_for_quiet_again(world: World) -> None:
    watcher = world.watcher(max_wait_s=60)
    world.write("a.md", "alpha\n")
    await world.settle(watcher)
    world.clock.now += 600  # long after the first change
    world.write("b.md", "beta\n")
    assert await watcher.step() == QUIET
    assert len(world.runs) == 1


async def test_a_change_made_during_a_run_waits_for_quiet_too(world: World) -> None:
    watcher = world.watcher(max_wait_s=60)
    world.write("a.md", "alpha\n")
    await watcher.step()
    world.embedder.gate = asyncio.Event()
    step = asyncio.create_task(watcher.step())
    await world.embedder.entered.wait()
    world.write("b.md", "beta\n")  # written while a.md is being indexed
    world.clock.now += 600
    world.embedder.gate.set()
    await step
    assert len(world.runs) == 1
    assert await watcher.step() == QUIET
    assert len(world.runs) == 1


async def test_a_slow_poll_lengthens_the_pause(world: World) -> None:
    class SlowClock(Clock):
        def __call__(self) -> float:
            self.now += 0.5  # every reading: a poll between two readings takes 0.5 s
            return self.now

    world.clock = SlowClock()
    watcher = world.watcher()
    assert await watcher.step() == pytest.approx(0.5 / POLL_SHARE)


# --- failures ----------------------------------------------------------------------------


async def test_a_document_that_fails_by_itself_waits_until_its_file_changes(
    world: World,
) -> None:
    world.write("a.md", "alpha\n")
    world.write("bad.md", "beta\n")
    world.broken.add("bad.md")
    watcher = world.watcher()
    await world.settle(watcher)
    assert len(world.runs) == 1
    assert world.rows()["s/bad.md"].status == "error"
    for _ in range(3):  # TS§5.5 would redo the error row; the watcher does not ask it to
        assert await watcher.step() == INTERVAL
    assert len(world.runs) == 1
    world.broken.clear()
    world.write("bad.md", "beta, fixed\n")
    await world.settle(watcher)
    assert len(world.runs) == 2
    assert world.rows()["s/bad.md"].status == "ok"


async def test_a_failed_file_restored_as_it_was_is_indexed(world: World) -> None:
    world.write("a.md", "alpha\n")
    bad = world.write("bad.md", "beta\n")
    mtime = bad.stat().st_mtime
    world.broken.add("bad.md")
    watcher = world.watcher()
    await world.settle(watcher)
    bad.unlink()  # the failure is forgotten with the file ...
    await world.settle(watcher)
    assert list(world.rows()) == ["s/a.md"]
    world.broken.clear()
    bad.write_text("beta\n")  # ... so a copy with the same mtime and size is new again
    os.utime(bad, (mtime, mtime))
    await world.settle(watcher)
    assert world.rows()["s/bad.md"].status == "ok"


async def test_a_service_failure_is_retried_with_a_growing_pause(world: World) -> None:
    world.write("a.md", "alpha\n")
    world.embedder.down = True
    watcher = world.watcher(max_backoff_s=20)
    assert await watcher.step() == QUIET
    pauses = [await watcher.step() for _ in range(4)]
    assert pauses == [5, 10, 20, 20]  # doubling from the interval, up to the cap
    assert len(world.runs) == 4
    assert world.rows()["s/a.md"].status == "error"  # a service error: retried all the same
    world.embedder.down = False
    assert await watcher.step() == INTERVAL
    assert world.rows()["s/a.md"].status == "ok"
    world.write("b.md", "beta\n")  # the streak is over: the next failure starts from 5 s again
    world.embedder.down = True
    await watcher.step()
    assert await watcher.step() == INTERVAL


async def test_the_default_backoff_stops_growing_at_five_minutes(world: World) -> None:
    world.write("a.md", "alpha\n")
    world.fail_start = StoreError("qdrant at http://fake: connection refused")
    watcher = world.watcher()
    await watcher.step()
    pauses = [await watcher.step() for _ in range(30)]
    assert pauses[:3] == [5, 10, 20] and pauses[-1] == MAX_BACKOFF_S


async def test_a_run_that_cannot_start_is_retried_and_logged(
    world: World, caplog: pytest.LogCaptureFixture
) -> None:
    world.write("a.md", "alpha\n")
    world.fail_start = StoreError("qdrant at http://fake: connection refused")
    watcher = world.watcher()
    await watcher.step()
    with caplog.at_level(logging.WARNING, logger="rag.ingest.watch"):
        assert await watcher.step() == INTERVAL
    assert [r.getMessage() for r in caplog.records] == [
        "watch: StoreError: qdrant at http://fake: connection refused; trying again in 5 s"
    ]
    world.fail_start = None
    await watcher.step()
    assert world.rows()["s/a.md"].status == "ok"


async def test_an_unexpected_error_does_not_end_the_watch(
    world: World, caplog: pytest.LogCaptureFixture
) -> None:
    world.write("a.md", "alpha\n")
    world.fail_start = RuntimeError("a bug")
    watcher = world.watcher()
    await watcher.step()
    with caplog.at_level(logging.WARNING, logger="rag.ingest.watch"):
        assert await watcher.step() == INTERVAL
    assert caplog.records[0].exc_info is not None  # the traceback is in the log


async def test_a_held_lock_is_retried_at_the_next_poll_without_backoff(world: World) -> None:
    world.write("a.md", "alpha\n")
    watcher = world.watcher()
    await watcher.step()
    with ingest_lock(world.lock):  # `rag ingest` or the MCP `reindex` is running
        assert [await watcher.step() for _ in range(3)] == [INTERVAL] * 3
    assert len(world.runs) == 3 and "s/a.md" not in world.rows()
    assert await watcher.step() == INTERVAL
    assert world.rows()["s/a.md"].status == "ok"


async def test_an_unreadable_manifest_is_retried(world: World) -> None:
    world.state.parent.mkdir(parents=True)
    world.state.write_text("not a database")
    watcher = world.watcher()
    assert [await watcher.step() for _ in range(2)] == [5, 10]
    assert world.runs == []


async def test_a_source_that_cannot_be_scanned_leaves_the_others_alone(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    world = make_world(tmp_path, "a", "b")
    world.write("x.md", "in a\n", "a")
    watcher = world.watcher()
    await world.settle(watcher)
    gone = world.root("a")
    shutil.rmtree(gone)
    world.write("y.md", "in b\n", "b")
    with caplog.at_level(logging.INFO, logger="rag.ingest.watch"):
        await world.settle(watcher)
        await watcher.step()
        assert world.runs[-1] == IngestOptions(sources=("b",))
        assert "a/x.md" in world.rows()  # not deleted: its source is only unreachable
        gone.mkdir()
        world.write("x.md", "in a\n", "a")
        await watcher.step()
    notes = [r.getMessage() for r in caplog.records if "scan" in r.getMessage()]
    assert notes == [
        f"watch: cannot scan source a: SourceError: source 'a': {gone} is not a directory",
        "watch: source a can be scanned again",
    ]


async def test_a_source_with_no_files_left_is_not_emptied(
    world: World, caplog: pytest.LogCaptureFixture
) -> None:
    world.write("a.md", "alpha\n")
    world.write("b.md", "beta\n")
    watcher = world.watcher()
    await world.settle(watcher)
    for name in ("a.md", "b.md"):  # an empty mount point looks like this
        (world.root() / name).unlink()
    with caplog.at_level(logging.WARNING, logger="rag.ingest.watch"):
        assert [await watcher.step() for _ in range(3)] == [INTERVAL] * 3
    assert len(world.runs) == 1 and len(world.rows()) == 2
    assert [r.getMessage() for r in caplog.records] == [
        "watch: cannot scan source s: no files, but 2 documents in the index; to delete them, "
        "run `rag ingest --source s`"
    ]


# --- the loop ----------------------------------------------------------------------------


async def test_run_marks_itself_ready_and_cleans_up_when_cancelled(world: World) -> None:
    world.write("a.md", "alpha\n")
    ready = world.tmp / "data" / "run" / "watch.ready"
    watcher = Watcher(
        sources=world.sources,
        state=world.state,
        ingester=world.ingester,
        config=WatchConfig(interval_s=0.01, quiet_s=0.01),
    )
    task = asyncio.create_task(watcher.run(ready))
    await asyncio.wait_for(world.finished.wait(), 10)
    assert world.rows()["s/a.md"].status == "ok"
    assert ready.read_text() == f"{os.getpid()}\n"
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not ready.exists()


async def test_a_cancelled_run_records_its_job_and_frees_the_lock(world: World) -> None:
    world.write("a.md", "alpha\n")
    world.embedder.gate = asyncio.Event()  # never set: the run hangs in the embedding
    watcher = world.watcher()
    await watcher.step()
    step = asyncio.create_task(watcher.step())
    await world.embedder.entered.wait()
    step.cancel()  # SIGTERM in `rag watch`
    with pytest.raises(asyncio.CancelledError):
        await step
    with Manifest.read_only(world.state) as manifest:
        job = manifest.last_job()
    assert job is not None and job.status == "error" and "CancelledError" in (job.error or "")
    with ingest_lock(world.lock):
        pass  # free again


def test_the_pid_of_a_running_watcher(tmp_path: Path) -> None:
    ready = ready_file(tmp_path)
    assert ready == tmp_path / "run" / "watch.ready"
    assert running_pid(ready) is None  # never started
    ready.parent.mkdir()
    ready.write_text(f"{os.getpid()}\n")
    assert running_pid(ready) == os.getpid()
    ready.write_text("999999999\n")  # gone
    assert running_pid(ready) is None
    ready.write_text("garbage\n")
    assert running_pid(ready) is None
    ready.write_text("1\n")  # init: alive, but not ours to signal
    assert running_pid(ready) == 1
