"""Ingest pipeline (TS§5.5, ADR-008) on fakes: diff, writes, failures, avgdl, modes, lock."""

import asyncio
import itertools
import logging
import os
import sqlite3
from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import pytest
from qdrant_client import models as qm

from rag.core.config import SourceConfig
from rag.core.errors import IngestLocked, LoaderError, ProviderUnavailable, StoreError
from rag.core.fakes import HashEmbedder, MemoryIndex, MemoryVectorStore
from rag.core.ids import chunk_id, doc_id, sha256_hex
from rag.core.types import Candidate, Chunk, ChunkPayload, Document, EmbeddedChunk, StoreQuery
from rag.ingest.loaders import load_file
from rag.ingest.manifest import DocRow, DocText, Manifest
from rag.ingest.pipeline import (
    MAX_SERVICE_FAILURES,
    UNFINISHED,
    Ingester,
    IngestOptions,
    IngestReport,
    Planner,
    ingest_lock,
)
from rag.sparse.encoder import Bm25Encoder

# (operation, collection, doc ids or point ids) -> an error to raise, or None
Failure = Callable[[str, str, list[str]], Exception | None]


class ParagraphChunker:
    """One chunk per paragraph (lines between blank lines): tests choose the chunk count."""

    def chunk(self, doc: Document) -> list[Chunk]:
        rows = doc.text.split("\n")
        chunks: list[Chunk] = []
        i = 0
        while i < len(rows):
            if not rows[i].strip():
                i += 1
                continue
            j = i
            while j < len(rows) and rows[j].strip():
                j += 1
            text = "\n".join(rows[i:j])
            embed = f"File: {doc.path}\n\n{text}"
            n = len(chunks)
            chunks.append(
                Chunk(
                    chunk_id=chunk_id(doc.doc_id, n),
                    doc_id=doc.doc_id,
                    chunk_index=n,
                    text=text,
                    embed_text=embed,
                    token_count=len(embed.split()),
                    content_hash=sha256_hex(embed),
                    start_line=i + 1,
                    end_line=j,
                    page_start=None,
                    page_end=None,
                    symbol=None,
                )
            )
            i = j
        return chunks


class FlakyEmbedder(HashEmbedder):
    """`HashEmbedder` that records each call and fails when `fail(texts)` says so."""

    def __init__(self) -> None:
        super().__init__(dim=8)
        self.batches: list[list[str]] = []
        self.fail: Callable[[Sequence[str]], bool] = lambda texts: False
        self.gate: asyncio.Event | None = None  # when set, every call waits for it
        self.entered = asyncio.Event()  # set by the first call

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        self.batches.append(list(texts))
        self.entered.set()
        if self.gate is not None:
            await self.gate.wait()
        if self.fail(texts):
            self.calls += 1
            raise ProviderUnavailable("model server at http://fake: connection refused")
        return await super().embed_documents(texts)


class RecordingStore:
    """A `MemoryVectorStore` that logs every write and can fail it (before or after writing)."""

    def __init__(self, inner: MemoryVectorStore, index: "RecordingIndex") -> None:
        self._inner = inner
        self._index = index

    async def _guard(self, op: str, ids: list[str]) -> Exception | None:
        self._index.calls.append((op, self._inner.collection, ids))
        return self._index.fail(op, self._inner.collection, ids)

    async def upsert(self, chunks: Sequence[EmbeddedChunk]) -> None:
        exc = await self._guard("upsert", sorted({c.payload["doc_id"] for c in chunks}))
        if exc is not None and self._index.write_before_failing:
            await self._inner.upsert(chunks)
        if exc is not None:
            raise exc
        await self._inner.upsert(chunks)
        if self._index.hang is not None:  # the points are written, the answer never comes
            self._index.hang.set()
            await asyncio.Event().wait()

    async def delete_docs(self, doc_ids: Sequence[str]) -> None:
        exc = await self._guard("delete_docs", list(doc_ids))
        if exc is not None:
            raise exc
        await self._inner.delete_docs(doc_ids)

    async def delete_points(self, point_ids: Sequence[str]) -> None:
        exc = await self._guard("delete_points", list(point_ids))
        if exc is not None:
            raise exc
        await self._inner.delete_points(point_ids)

    async def retrieve(self, point_ids: Sequence[str]) -> list[ChunkPayload]:
        return await self._inner.retrieve(point_ids)

    async def search(self, q: StoreQuery) -> list[Candidate]:
        return await self._inner.search(q)


class RecordingIndex(MemoryIndex):
    """`MemoryIndex` that logs admin calls and hands out `RecordingStore`s."""

    def __init__(self) -> None:
        super().__init__(dim=8)
        self.calls: list[tuple[str, str, list[str]]] = []
        self.fail: Failure = lambda op, collection, ids: None
        self.write_before_failing = False
        self.hang: asyncio.Event | None = None  # set: upserts hang after writing, and set it

    async def ensure_collection(self, name: str) -> None:
        self.calls.append(("ensure_collection", name, []))
        await super().ensure_collection(name)

    async def switch_alias(self, name: str) -> None:
        self.calls.append(("switch_alias", name, []))
        exc = self.fail("switch_alias", name, [])
        if exc is not None:
            raise exc
        await super().switch_alias(name)

    async def drop_collection(self, name: str) -> None:
        self.calls.append(("drop_collection", name, []))
        await super().drop_collection(name)

    def store(self, collection: str | None = None) -> RecordingStore:  # type: ignore[override]
        return RecordingStore(super().store(collection), self)

    def writes(self) -> list[tuple[str, str, list[str]]]:
        return [c for c in self.calls if c[0] in ("upsert", "delete_docs", "delete_points")]

    async def points(self, collection: str | None = None) -> dict[str, dict[str, Any]]:
        """Every point of a collection (the alias by default): id -> payload."""
        records, _ = await self.client.scroll(
            collection or self.alias, limit=10_000, with_payload=True, with_vectors=True
        )
        return {str(r.id): {**(r.payload or {}), "_vector": r.vector} for r in records}

    async def collections(self) -> set[str]:
        return {c.name for c in (await self.client.get_collections()).collections}


@dataclass
class Env:
    """Sources in a temporary directory plus every fake the pipeline needs."""

    tmp: Path
    manifest: Manifest
    sources: list[SourceConfig]
    index: RecordingIndex = field(default_factory=RecordingIndex)
    embedder: FlakyEmbedder = field(default_factory=FlakyEmbedder)
    loads: list[str] = field(default_factory=list[str])
    encoders: list[float] = field(default_factory=list[float])  # avgdl of each encoder made
    load_error: Callable[[Path], Exception | None] = lambda path: None
    batch: int = 32
    ticks: Iterator[float] = field(default_factory=lambda: itertools.count(100.0, 0.25))
    _mtime: int = 1_000_000

    def source(self, source_id: str = "s") -> SourceConfig:
        return next(s for s in self.sources if s.id == source_id)

    def write(self, rel: str, text: str, source_id: str = "s") -> Path:
        """Write a file with a new, strictly later mtime (no same-tick ambiguity)."""
        path = self.source(source_id).path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        self._mtime += 10
        os.utime(path, (self._mtime, self._mtime))
        return path

    def _load(self, path: Path, source: SourceConfig) -> Document:
        self.loads.append(path.relative_to(source.path).as_posix())
        exc = self.load_error(path)
        if exc is not None:
            raise exc
        return load_file(path, source)

    def _encoder(self, avgdl: float) -> Bm25Encoder:
        self.encoders.append(avgdl)
        return Bm25Encoder(avgdl=avgdl, k1=1.2, b=0.75)

    def ingester(self, configured: list[SourceConfig] | None = None) -> Ingester:
        """An ingester over `configured` sources (default: all of this env)."""
        return Ingester(
            planner=Planner(self.sources if configured is None else configured, self.manifest),
            index=self.index,
            embedder=self.embedder,
            chunker=ParagraphChunker(),
            encoder=self._encoder,
            lock_path=self.tmp / "data" / "run" / "ingest.lock",
            collection_prefix="kb_v",
            embed_batch_size=self.batch,
            load=self._load,
            clock=lambda: next(self.ticks),
            now=lambda: "2026-12-04T10:00:00Z",
        )

    async def run(
        self, *, configured: list[SourceConfig] | None = None, **options: Any
    ) -> IngestReport:
        return await self.ingester(configured).run(IngestOptions(**options))

    def reset(self) -> None:
        """Forget what earlier runs did, keep the state."""
        self.index.calls.clear()
        self.embedder.batches.clear()
        self.embedder.calls = 0
        self.loads.clear()
        self.encoders.clear()


def make_env(tmp: Path, *source_ids: str) -> Env:
    sources: list[SourceConfig] = []
    for source_id in source_ids or ("s",):
        root = tmp / "sources" / source_id
        root.mkdir(parents=True)
        sources.append(SourceConfig(id=source_id, kind="files", path=root, respect_gitignore=False))
    return Env(tmp=tmp, manifest=Manifest.open(tmp / "data" / "state.db"), sources=sources)


# --- tests -------------------------------------------------------------------------------

NOW = "2026-12-04T10:00:00Z"


@pytest.fixture
def env(tmp_path: Path) -> Env:
    return make_env(tmp_path)


def did(path: str, source_id: str = "s") -> str:
    return doc_id(source_id, path)


def rows(env: Env) -> dict[str, DocRow]:
    return {f"{r.source_id}/{r.path}": r for r in env.manifest.documents()}


def terms_of(path: str, *texts: str) -> int:
    counter = Bm25Encoder(avgdl=1.0, k1=1.2, b=0.75)
    return sum(counter.count_terms(f"File: {path}\n\n{t}", "markdown") for t in texts)


async def test_the_first_run_indexes_every_file_into_a_new_collection(env: Env) -> None:
    env.write("a.md", "one\n\ntwo\n")
    env.write("b.md", "three\n")
    report = await env.run()
    assert (report.status, report.exit_code, report.error) == ("ok", 0, None)
    assert asdict(report.stats) == {
        "added": 2, "updated": 0, "deleted": 0, "unchanged": 0, "skipped": 0, "errors": 0,
        "duration_s": 0.25, "not_processed": 0,
    }  # fmt: skip
    assert (report.collection, await env.index.alias_target()) == ("kb_v1", "kb_v1")
    assert report.index_version == env.manifest.index_version() == 1
    points = await env.index.points()
    a0, a1, b0 = chunk_id(did("a.md"), 0), chunk_id(did("a.md"), 1), chunk_id(did("b.md"), 0)
    assert set(points) == {a0, a1, b0}
    for point_id, text in ((a1, "File: a.md\n\ntwo"), (b0, "File: b.md\n\nthree")):
        assert points[point_id]["_vector"]["dense"] == pytest.approx(env.embedder.vector(text))
    assert {k: points[a1][k] for k in ("text", "chunk_index", "index_version", "indexed_at")} == {
        "text": "two", "chunk_index": 1, "index_version": 1, "indexed_at": NOW,
    }  # fmt: skip
    row = rows(env)["s/a.md"]
    assert (row.status, row.chunk_count, row.indexed_at, row.error) == ("ok", 2, NOW, None)
    assert row.content_hash == sha256_hex(b"one\n\ntwo\n")
    assert row.bm25_terms == terms_of("a.md", "one", "two")
    assert env.manifest.text(did("a.md")) == DocText("one\n\ntwo\n")
    assert env.manifest.meta("collection") == "kb_v1"


async def test_a_second_run_without_changes_reads_embeds_and_writes_nothing(env: Env) -> None:
    env.write("a.md", "one\n\ntwo\n")
    env.write("b.md", "three\n")
    await env.run()
    env.reset()
    report = await env.run()
    assert (env.embedder.calls, env.loads) == (0, [])
    assert env.index.calls == [("ensure_collection", "kb_v1", [])]  # the schema check only
    assert (report.stats.unchanged, report.stats.added, report.stats.updated) == (2, 0, 0)
    assert report.index_version == env.manifest.index_version() == 1


async def test_only_the_changed_file_is_processed_again(env: Env) -> None:
    env.write("a.md", "one\n\ntwo\n")
    env.write("b.md", "three\n")
    await env.run()
    env.reset()
    env.write("a.md", "one\n\nTWO\n")
    report = await env.run()
    assert env.loads == ["a.md"]
    assert all(t.startswith("File: a.md") for batch in env.embedder.batches for t in batch)
    assert env.index.writes() == [("upsert", "kb", [did("a.md")])]  # through the alias
    assert (report.stats.updated, report.stats.unchanged) == (1, 1)
    assert report.index_version == env.manifest.index_version() == 2
    points = await env.index.points()
    assert points[chunk_id(did("a.md"), 1)]["text"] == "TWO"
    assert points[chunk_id(did("a.md"), 1)]["index_version"] == 2
    assert points[chunk_id(did("b.md"), 0)]["index_version"] == 1


async def test_an_mtime_change_alone_skips_embedding_and_stores_the_new_mtime(env: Env) -> None:
    path = env.write("a.md", "one\n")
    await env.run()
    env.reset()
    os.utime(path, (2_000_000, 2_000_000))
    report = await env.run()
    assert (env.embedder.calls, env.index.writes(), env.loads) == (0, [], [])
    assert rows(env)["s/a.md"].mtime == 2_000_000
    assert report.stats.unchanged == 1
    assert report.index_version == env.manifest.index_version() == 1


async def test_fewer_chunks_overwrite_the_head_and_then_delete_the_tail(env: Env) -> None:
    env.write("a.md", "1\n\n2\n\n3\n")
    await env.run()
    env.reset()
    env.write("a.md", "1b\n")
    await env.run()
    a = did("a.md")
    assert env.index.writes() == [
        ("upsert", "kb", [a]),
        ("delete_points", "kb", [chunk_id(a, 1), chunk_id(a, 2)]),
    ]
    points = await env.index.points()
    assert list(points) == [chunk_id(a, 0)]
    assert points[chunk_id(a, 0)]["text"] == "1b"
    assert rows(env)["s/a.md"].chunk_count == 1


async def test_a_deleted_file_loses_its_points_row_and_text(env: Env) -> None:
    env.write("a.md", "one\n")
    env.write("b.md", "two\n\nthree\n")
    await env.run()
    env.reset()
    (env.source().path / "b.md").unlink()
    report = await env.run()
    assert env.index.writes() == [("delete_docs", "kb", [did("b.md")])]
    assert list(rows(env)) == ["s/a.md"]
    assert env.manifest.text(did("b.md")) is None
    assert {p["doc_id"] for p in (await env.index.points()).values()} == {did("a.md")}
    assert (report.stats.deleted, report.index_version) == (1, 2)


async def test_an_empty_file_is_indexed_without_embedding(env: Env) -> None:
    env.write("empty.md", "\n\n")
    report = await env.run()
    assert (env.embedder.calls, env.index.writes()) == (0, [])
    assert rows(env)["s/empty.md"].chunk_count == 0
    assert (report.stats.added, report.index_version) == (1, 0)  # the index did not change


async def test_an_error_in_one_document_keeps_the_rest_and_exits_3(
    env: Env, caplog: pytest.LogCaptureFixture
) -> None:
    for name in ("a.md", "b.md", "c.md"):
        env.write(name, f"{name} text\n")
    bad = env.source().path / "b.md"
    env.load_error = lambda path: LoaderError(path, "broken") if path == bad else None
    with caplog.at_level(logging.INFO, logger="rag.ingest.pipeline"):
        report = await env.run()
    assert (report.status, report.exit_code) == ("partial", 3)
    assert (report.stats.added, report.stats.errors) == (2, 1)
    assert [(e.path, e.error) for e in report.errors] == [("b.md", f"LoaderError: {bad}: broken")]
    row = rows(env)["s/b.md"]
    assert (row.status, row.chunk_count, row.indexed_at) == ("error", 0, None)
    assert row.error == f"LoaderError: {bad}: broken"
    assert env.manifest.text(did("b.md")) is None
    assert {p["doc_id"] for p in (await env.index.points()).values()} == {did("a.md"), did("c.md")}
    job = env.manifest.last_job()
    assert job is not None and (job.status, job.stats["errors"]) == ("partial", 1)
    assert [r.message for r in caplog.records if "failed" in r.message] == [
        f"ingest: s/b.md failed: LoaderError: {bad}: broken"
    ]
    # The file did not change, but an error row is processed again.
    env.load_error = lambda path: None
    env.reset()
    report = await env.run()
    assert (report.status, env.loads, report.stats.added) == ("ok", ["b.md"], 1)
    assert rows(env)["s/b.md"].status == "ok"


async def test_a_store_failure_keeps_the_indexed_version_and_the_next_run_repairs_it(
    env: Env,
) -> None:
    env.write("a.md", "one\n")
    await env.run()
    before = rows(env)["s/a.md"]
    env.write("a.md", "one\n\ntwo\n\nthree\n")
    env.index.fail = lambda op, coll, ids: StoreError("qdrant down") if op == "upsert" else None
    env.index.write_before_failing = True  # the points land, the answer is lost
    report = await env.run()
    assert (report.status, report.stats.errors) == ("partial", 1)
    row = rows(env)["s/a.md"]
    assert row == replace(
        before, status="error", error="StoreError: qdrant down", chunk_count=3
    )  # what is indexed stays; chunk_count bounds the points the attempt may have left
    assert env.manifest.text(did("a.md")) == DocText("one\n")
    assert report.index_version == 2  # the store may have changed
    # The store is back and the file shrank meanwhile: the tail of the failed attempt goes too.
    env.index.fail = lambda op, coll, ids: None
    env.write("a.md", "only\n")
    report = await env.run()
    assert report.status == "ok"
    assert list(await env.index.points()) == [chunk_id(did("a.md"), 0)]
    assert rows(env)["s/a.md"].chunk_count == 1
    assert env.manifest.text(did("a.md")) == DocText("only\n")


async def test_a_new_document_that_fails_to_write_gets_an_error_row_without_text(
    env: Env,
) -> None:
    env.write("a.md", "one\n\ntwo\n")
    env.index.fail = lambda op, coll, ids: StoreError("qdrant down") if op == "upsert" else None
    report = await env.run()
    assert report.status == "partial"
    row = rows(env)["s/a.md"]
    assert (row.status, row.chunk_count, row.bm25_terms, row.indexed_at) == ("error", 2, 0, None)
    assert row.content_hash == sha256_hex(b"one\n\ntwo\n")
    assert env.manifest.text(did("a.md")) is None
    env.index.fail = lambda op, coll, ids: None
    report = await env.run()
    assert (report.status, report.stats.added) == ("ok", 1)


async def test_document_errors_do_not_count_as_service_failures(env: Env) -> None:
    for name in "abcde":
        env.write(f"{name}.md", f"{name}\n")
    env.load_error = lambda path: LoaderError(path, "broken") if path.stem in "abcd" else None
    report = await env.run()
    assert (report.status, report.stats.errors, report.stats.added) == ("partial", 4, 1)
    assert [e.service for e in report.errors] == [False] * 4  # the documents themselves failed


async def test_a_failed_deletion_keeps_the_row_for_the_next_run(env: Env) -> None:
    env.write("a.md", "one\n")
    await env.run()
    (env.source().path / "a.md").unlink()
    env.index.fail = lambda op, coll, ids: StoreError("down") if op == "delete_docs" else None
    report = await env.run()
    assert (report.status, report.stats.deleted, report.stats.errors) == ("partial", 0, 1)
    row = rows(env)["s/a.md"]
    assert (row.status, row.error, row.chunk_count) == ("error", "StoreError: down", 1)
    assert env.manifest.text(did("a.md")) == DocText("one\n")
    env.index.fail = lambda op, coll, ids: None
    report = await env.run()
    assert (report.status, report.stats.deleted, rows(env)) == ("ok", 1, {})
    assert await env.index.points() == {}


async def test_three_service_failures_in_a_row_stop_the_run(env: Env) -> None:
    for name in "abcde":
        env.write(f"{name}.md", f"{name}\n")
    env.batch = 1
    env.embedder.fail = lambda texts: True
    report = await env.run()
    assert (report.status, report.exit_code) == ("error", 1)
    assert (report.stats.errors, report.stats.not_processed, report.stats.added) == (3, 2, 0)
    assert report.error is not None
    assert report.error.startswith(f"stopped after {MAX_SERVICE_FAILURES} documents in a row")
    assert {k: r.status for k, r in rows(env).items()} == {
        "s/a.md": "error", "s/b.md": "error", "s/c.md": "error",
    }  # fmt: skip
    job = env.manifest.last_job()
    assert job is not None and (job.status, job.error) == ("error", report.error)
    env.embedder.fail = lambda texts: False
    report = await env.run()
    assert (report.status, report.stats.added) == ("ok", 5)


async def test_a_store_outage_stops_the_run_before_the_deletions(env: Env) -> None:
    for name in "abcdz":
        env.write(f"{name}.md", f"{name}\n")
    await env.run()
    for name in "abcd":
        env.write(f"{name}.md", f"{name} changed\n")
    (env.source().path / "z.md").unlink()
    env.batch = 1
    env.index.fail = lambda op, coll, ids: StoreError("qdrant down")
    report = await env.run()
    assert (report.status, report.stats.errors, report.stats.not_processed) == ("error", 3, 2)
    assert [e.service for e in report.errors] == [True] * 3  # Qdrant was down
    assert rows(env)["s/z.md"].status == "ok"  # left for the next run
    assert rows(env)["s/d.md"].status == "ok"
    assert [c[0] for c in env.index.writes()].count("delete_docs") == 0


async def test_a_poison_document_alone_does_not_stop_the_run(env: Env) -> None:
    for name in "abcde":
        env.write(f"{name}.md", f"{name}\n")
    env.embedder.fail = lambda texts: any(t.startswith("File: c.md") for t in texts)
    report = await env.run()
    assert (report.status, report.stats.errors, report.stats.added) == ("partial", 1, 4)
    assert len(env.embedder.batches[0]) == 5  # one call for the group, then one per document
    assert [len(b) for b in env.embedder.batches[1:]] == [1] * 5
    assert rows(env)["s/c.md"].status == "error"


async def test_a_success_resets_the_count_of_service_failures(env: Env) -> None:
    for name in "abcdef":
        env.write(f"{name}.md", f"{name}\n")
    env.batch = 1
    env.embedder.fail = lambda texts: texts[0][len("File: ")] in "abde"
    report = await env.run()
    assert (report.status, report.stats.errors, report.stats.added) == ("partial", 4, 2)
    assert report.stats.not_processed == 0
    assert [e.service for e in report.errors] == [True] * 4  # the model server was down


async def test_documents_are_embedded_in_groups_of_the_batch_size(env: Env) -> None:
    for name in "abcde":
        env.write(f"{name}.md", f"{name}\n")
    env.batch = 3
    await env.run()
    assert [len(b) for b in env.embedder.batches] == [3, 2]


async def test_a_run_is_refused_while_another_holds_the_lock(env: Env) -> None:
    env.write("a.md", "one\n")
    lock = env.tmp / "data" / "run" / "ingest.lock"
    with ingest_lock(lock), pytest.raises(IngestLocked, match="another ingest is running"):
        await env.run()
    assert env.manifest.last_job() is None  # refused before anything was recorded
    assert (await env.run()).status == "ok"


async def test_a_concurrent_run_is_locked_out(env: Env) -> None:
    env.write("a.md", "one\n")
    env.embedder.gate = asyncio.Event()
    first = asyncio.create_task(env.run())
    await env.embedder.entered.wait()  # the first run holds the lock and waits in embedding
    with pytest.raises(IngestLocked):
        await env.run()
    env.embedder.gate.set()
    assert (await first).status == "ok"


async def test_a_run_that_cannot_start_records_the_error_and_frees_the_lock(env: Env) -> None:
    env.write("a.md", "one\n")
    await env.run()
    await env.index.client.delete_collection("kb_v1")  # takes the alias with it
    with pytest.raises(StoreError, match="alias is missing"):
        await env.run()
    job = env.manifest.last_job()
    assert job is not None and job.status == "error"
    assert job.error is not None and "alias is missing" in job.error
    with ingest_lock(env.tmp / "data" / "run" / "ingest.lock"):
        pass


async def test_the_first_run_computes_avgdl_before_encoding(env: Env) -> None:
    env.write("a.md", "alpha beta gamma\n\ndelta\n")
    env.write("b.md", "epsilon zeta\n")
    await env.run()
    terms = terms_of("a.md", "alpha beta gamma", "delta") + terms_of("b.md", "epsilon zeta")
    avgdl = terms / 3
    assert env.encoders == [1.0, avgdl]  # a counter first, then the encoder with the real avgdl
    assert float(env.manifest.meta("bm25_avgdl") or 0) == avgdl
    assert env.manifest.meta("bm25_total_terms") == str(terms)
    assert env.manifest.meta("bm25_chunk_count") == "3"
    point = (await env.index.points())[chunk_id(did("b.md"), 0)]
    expected = Bm25Encoder(avgdl=avgdl, k1=1.2, b=0.75).encode_documents(
        ["File: b.md\n\nepsilon zeta"], ["markdown"]
    )[0]
    sparse = point["_vector"]["bm25"]
    assert (tuple(sparse.indices), tuple(sparse.values)) == (expected.indices, expected.values)


async def test_an_incremental_run_keeps_the_stored_avgdl_and_exact_totals(env: Env) -> None:
    env.write("a.md", "alpha beta\n")
    env.write("b.md", "gamma delta epsilon\n\nzeta\n")
    env.write("c.md", "eta\n")
    await env.run()
    stored = float(env.manifest.meta("bm25_avgdl") or 0)
    env.reset()
    env.write("a.md", "alpha beta gamma delta epsilon zeta eta theta\n\niota\n")
    (env.source().path / "b.md").unlink()
    env.write("d.md", "kappa lambda\n")
    await env.run()
    assert env.encoders == [1.0, stored]
    assert float(env.manifest.meta("bm25_avgdl") or 0) == stored
    terms = (
        terms_of("a.md", "alpha beta gamma delta epsilon zeta eta theta", "iota")
        + terms_of("c.md", "eta")
        + terms_of("d.md", "kappa lambda")
    )
    assert env.manifest.meta("bm25_total_terms") == str(terms)
    assert env.manifest.meta("bm25_chunk_count") == "4"


async def test_full_reprocesses_the_scope_and_recomputes_avgdl_over_the_index(
    tmp_path: Path,
) -> None:
    env = make_env(tmp_path, "s", "t")
    env.write("a.md", "alpha beta\n")
    env.write("c.md", "gamma delta epsilon\n", source_id="t")
    await env.run()
    exact = float(env.manifest.meta("bm25_avgdl") or 0)
    env.manifest.finish(avgdl=99.0)  # pretend it drifted
    env.reset()
    report = await env.run(sources=("s",), full=True)
    assert env.loads == ["a.md"]  # t is outside the scope
    assert (report.stats.updated, report.stats.unchanged) == (1, 0)
    assert env.embedder.calls == 1
    assert env.encoders == [1.0, exact]  # counted over a.md and the untouched t/c.md
    assert float(env.manifest.meta("bm25_avgdl") or 0) == exact
    assert report.index_version == 2


async def test_rebuild_fills_a_new_collection_then_switches_the_alias(env: Env) -> None:
    env.write("a.md", "one\n")
    env.write("b.md", "two\n")
    await env.run()
    env.reset()
    env.write("a.md", "changed\n")
    (env.source().path / "b.md").unlink()
    env.write("c.md", "three\n")
    report = await env.run(rebuild=True)
    names = [(op, name) for op, name, _ in env.index.calls]
    assert names[:2] == [("drop_collection", "kb_v2"), ("ensure_collection", "kb_v2")]
    assert names[-2:] == [("switch_alias", "kb_v2"), ("drop_collection", "kb_v1")]
    assert {name for op, name in names if op == "upsert"} == {"kb_v2"}
    assert (await env.index.alias_target(), await env.index.collections()) == ("kb_v2", {"kb_v2"})
    points = await env.index.points()
    assert {p["doc_id"] for p in points.values()} == {did("a.md"), did("c.md")}
    assert points[chunk_id(did("a.md"), 0)]["text"] == "changed"
    assert list(rows(env)) == ["s/a.md", "s/c.md"]
    assert (env.manifest.meta("collection"), env.manifest.index_version()) == ("kb_v2", 2)
    stats = report.stats
    assert (stats.added, stats.updated, stats.deleted, stats.unchanged) == (1, 1, 1, 0)
    assert (report.collection, report.index_version) == ("kb_v2", 2)


async def test_a_rebuild_that_stops_keeps_the_old_collection_and_manifest(env: Env) -> None:
    for name in "abcd":
        env.write(f"{name}.md", f"{name}\n")
    await env.run()
    before = rows(env)
    env.batch = 1
    env.embedder.fail = lambda texts: True
    report = await env.run(rebuild=True)
    assert (report.status, report.exit_code, report.collection) == ("error", 1, "kb_v1")
    assert (await env.index.alias_target(), await env.index.collections()) == ("kb_v1", {"kb_v1"})
    assert rows(env) == before
    assert (env.manifest.meta("collection"), env.manifest.index_version()) == ("kb_v1", 1)
    assert len(await env.index.points()) == 4


async def test_a_rebuild_drops_a_leftover_collection_first(env: Env) -> None:
    env.write("a.md", "one\n")
    await env.run()
    await env.index.ensure_collection("kb_v2")  # a crashed rebuild left a stale point there
    stale = qm.PointStruct(
        id=chunk_id(did("gone.md"), 0),
        vector={"dense": [1.0] + [0.0] * 7, "bm25": qm.SparseVector(indices=[1], values=[1.0])},
        payload={"doc_id": did("gone.md")},
    )
    await env.index.client.upsert("kb_v2", points=[stale])
    env.reset()
    await env.run(rebuild=True)  # kb_v1 -> kb_v2 again
    assert {p["doc_id"] for p in (await env.index.points()).values()} == {did("a.md")}


async def test_a_source_removed_from_the_config_stays_until_a_rebuild(tmp_path: Path) -> None:
    env = make_env(tmp_path, "s", "t")
    env.write("a.md", "one\n")
    env.write("c.md", "three\n", source_id="t")
    await env.run()
    only_s = [env.source("s")]
    assert Planner(only_s, env.manifest).plan(IngestOptions()).dropped == ()
    report = await env.run(configured=only_s)
    assert report.stats.deleted == 0
    assert "t/c.md" in rows(env)
    assert {p["source_id"] for p in (await env.index.points()).values()} == {"s", "t"}
    plan = Planner(only_s, env.manifest).plan(IngestOptions(rebuild=True))
    assert [(r.source_id, r.path) for r in plan.dropped] == [("t", "c.md")]
    report = await env.run(configured=only_s, rebuild=True)
    assert report.stats.deleted == 1
    assert list(rows(env)) == ["s/a.md"]
    assert {p["source_id"] for p in (await env.index.points()).values()} == {"s"}


async def test_source_limits_the_diff_to_that_source(tmp_path: Path) -> None:
    env = make_env(tmp_path, "s", "t")
    env.write("a.md", "one\n")
    env.write("c.md", "three\n", source_id="t")
    await env.run()
    (env.source("s").path / "a.md").unlink()
    (env.source("t").path / "c.md").unlink()
    report = await env.run(sources=("t",))
    assert report.stats.deleted == 1
    assert list(rows(env)) == ["s/a.md"]
    job = env.manifest.last_job()
    assert job is not None and job.source_id == "t"


async def test_path_limits_the_diff_to_a_file_or_a_directory(env: Env) -> None:
    root = env.source().path
    env.write("docs/x.md", "x\n")
    env.write("docs/y.md", "y\n")
    env.write("docsx/w.md", "w\n")
    env.write("other/z.md", "z\n")
    await env.run()
    env.reset()
    env.write("docs/x.md", "x2\n")
    env.write("docsx/w.md", "w2\n")
    env.write("other/z.md", "z2\n")
    (root / "docs/y.md").unlink()
    report = await env.run(path=root / "docs")
    assert env.loads == ["docs/x.md"]  # not docsx/: whole path components only
    assert (report.stats.updated, report.stats.deleted) == (1, 1)
    assert rows(env)["s/other/z.md"].content_hash == sha256_hex(b"z\n")
    env.reset()
    report = await env.run(path=root / "other" / "z.md")
    assert (env.loads, report.stats.updated) == (["other/z.md"], 1)
    env.reset()
    report = await env.run(path=root)  # the source root: everything
    assert (env.loads, report.stats.updated) == (["docsx/w.md"], 1)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"sources": ("nope",)}, "unknown source 'nope'"),
        ({"path": Path("/somewhere/else")}, "is not inside a selected source"),
        ({"rebuild": True, "sources": ("s",)}, "--rebuild indexes every source"),
        ({"rebuild": True, "path": Path("/x")}, "--rebuild indexes every source"),
        ({"full": True, "rebuild": True}, "mutually exclusive"),
        ({"dry_run": True}, "only plans"),
    ],
)
async def test_bad_options_are_refused_before_anything_runs(
    env: Env, options: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        await env.run(**options)
    assert env.manifest.last_job() is None
    assert not (env.tmp / "data" / "run" / "ingest.lock").exists()


async def test_the_plan_shows_the_diff_and_changes_nothing(env: Env) -> None:
    env.write("a.md", "one\n")
    b = env.write("b.md", "two\n")
    env.write("c.md", "three\n")
    await env.run()
    env.write("a.md", "one changed\n")
    os.utime(b, (3_000_000, 3_000_000))
    (env.source().path / "c.md").unlink()
    env.write("d.md", "four\n")
    (env.source().path / "skip.bin").write_bytes(b"\0\0")
    before = env.manifest.documents()
    env.reset()
    plan = Planner(env.sources, env.manifest).plan(IngestOptions(dry_run=True))
    assert [p.path for p in plan.new] == ["d.md"]
    assert [p.path for p in plan.changed] == ["a.md"]
    assert [p.path for p in plan.deleted] == ["c.md"]
    assert [p.path for p in plan.touched] == ["b.md"]
    assert (plan.unchanged, plan.skipped) == (1, 1)
    assert env.manifest.documents() == before
    assert (env.loads, env.embedder.calls, env.index.calls) == ([], 0, [])
    full = Planner(env.sources, env.manifest).plan(IngestOptions(full=True, dry_run=True))
    assert [p.path for p in full.process] == ["a.md", "b.md", "d.md"]


async def test_a_loader_warning_is_kept_on_an_ok_row(env: Env) -> None:
    path = env.source().path / "latin1.txt"
    path.write_bytes(b"caf\xe9\n")
    report = await env.run()
    row = rows(env)["s/latin1.txt"]
    assert (report.status, row.status, row.error) == ("ok", "ok", "not valid UTF-8; bytes replaced")


async def test_the_summary_is_logged_and_stored_with_the_job(
    env: Env, caplog: pytest.LogCaptureFixture
) -> None:
    env.write("a.md", "one\n")
    with caplog.at_level(logging.INFO, logger="rag.ingest.pipeline"):
        report = await env.run()
    job = env.manifest.last_job()
    assert job is not None
    assert (job.status, job.stats, job.started_at, job.finished_at) == (
        "ok", asdict(report.stats), NOW, NOW,
    )  # fmt: skip
    assert caplog.messages[-1] == (
        "ingest ok: added 1, updated 0, deleted 0, unchanged 0, skipped 0, errors 0, 0.25 s"
    )


# --- findings of the test report on a636d0d ----------------------------------------------


async def test_a_cancelled_write_leaves_a_trace_that_the_next_run_cleans_up(env: Env) -> None:
    env.write("a.md", "ghost\n\nmore\n")
    env.write("b.md", "kept\n")
    await env.run()
    env.write("c.md", "new\n")
    env.index.hang = asyncio.Event()
    task = asyncio.create_task(env.run())
    await env.index.hang.wait()  # c.md's points are in the store, its outcome is not recorded
    row = rows(env)["s/c.md"]
    assert (row.status, row.error, row.chunk_count, row.indexed_at) == (
        "error", UNFINISHED, 1, None,
    )  # fmt: skip
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    job = env.manifest.last_job()
    assert job is not None and job.status == "error"
    env.index.hang = None
    (env.source().path / "c.md").unlink()
    report = await env.run()
    assert (report.status, report.stats.deleted) == ("ok", 1)
    assert {p["doc_id"] for p in (await env.index.points()).values()} == {did("a.md"), did("b.md")}
    assert sorted(rows(env)) == ["s/a.md", "s/b.md"]


async def test_a_cancelled_update_is_redone_by_the_next_run(env: Env) -> None:
    env.write("a.md", "one\n")
    await env.run()
    before = rows(env)["s/a.md"]
    env.write("a.md", "one\n\ntwo\n\nthree\n")
    env.index.hang = asyncio.Event()
    task = asyncio.create_task(env.run())
    await env.index.hang.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert rows(env)["s/a.md"] == replace(before, status="error", error=UNFINISHED, chunk_count=3)
    assert env.manifest.text(did("a.md")) == DocText("one\n")
    env.index.hang = None
    env.write("a.md", "only\n")  # shrank meanwhile: the tail of the cancelled write goes too
    report = await env.run()
    assert (report.status, report.stats.updated) == ("ok", 1)
    assert list(await env.index.points()) == [chunk_id(did("a.md"), 0)]


async def test_a_rebuild_whose_manifest_write_fails_points_the_alias_back(env: Env) -> None:
    env.write("doc.md", "hello\n")
    await env.run()
    db = sqlite3.connect(env.tmp / "data" / "state.db")
    db.execute(
        "CREATE TRIGGER broken BEFORE DELETE ON documents "
        "BEGIN SELECT RAISE(ABORT, 'injected sqlite failure'); END"
    )
    db.commit()
    with pytest.raises(sqlite3.IntegrityError, match="injected sqlite failure"):
        await env.run(rebuild=True)
    assert (await env.index.alias_target(), await env.index.collections()) == ("kb_v1", {"kb_v1"})
    assert (env.manifest.meta("collection"), env.manifest.index_version()) == ("kb_v1", 1)
    db.execute("DROP TRIGGER broken")
    db.commit()
    report = await env.run()
    assert (report.status, report.stats.unchanged, report.collection) == ("ok", 1, "kb_v1")


async def test_an_interrupted_rebuild_is_refused_until_a_new_rebuild(env: Env) -> None:
    env.write("doc.md", "hello\n")
    await env.run()
    db = sqlite3.connect(env.tmp / "data" / "state.db")
    db.execute(
        "CREATE TRIGGER broken BEFORE DELETE ON documents "
        "BEGIN SELECT RAISE(ABORT, 'injected sqlite failure'); END"
    )
    db.commit()
    # Neither the manifest nor the way back: the alias stays on kb_v2, the manifest on kb_v1.
    env.index.fail = lambda op, name, ids: StoreError("down") if name == "kb_v1" else None
    with pytest.raises(sqlite3.IntegrityError):
        await env.run(rebuild=True)
    assert (await env.index.alias_target(), env.manifest.meta("collection")) == ("kb_v2", "kb_v1")
    db.execute("DROP TRIGGER broken")
    db.commit()
    env.index.fail = lambda op, name, ids: None
    with pytest.raises(StoreError, match="rebuild into kb_v2 was interrupted"):
        await env.run()
    report = await env.run(rebuild=True)
    assert (report.status, report.collection, report.index_version) == ("ok", "kb_v3", 2)
    assert await env.index.collections() == {"kb_v3"}  # both older collections are gone
    assert (await env.run()).status == "ok"


async def test_an_alias_moved_by_hand_is_refused(env: Env) -> None:
    env.write("doc.md", "hello\n")
    await env.run()
    await env.index.ensure_collection("kb_v2")
    await env.index.switch_alias("kb_v2")
    with pytest.raises(StoreError, match="alias points at kb_v2 but the manifest describes kb_v1"):
        await env.run()


@pytest.mark.parametrize("batch", [1, 32])  # the stop between groups and inside one
async def test_after_a_stop_failed_preparations_are_left_for_the_next_run(
    env: Env, batch: int
) -> None:
    for name in "abcd":
        env.write(f"{name}.md", f"{name}\n")
    env.batch = batch
    env.embedder.fail = lambda texts: True
    bad = env.source().path / "d.md"
    env.load_error = lambda path: LoaderError(path, "broken") if path == bad else None
    report = await env.run()
    assert (report.status, report.stats.errors, report.stats.not_processed) == ("error", 3, 1)
    assert sorted(rows(env)) == ["s/a.md", "s/b.md", "s/c.md"]


async def test_a_document_error_ends_a_run_of_service_failures(env: Env) -> None:
    for name in "abcde":
        env.write(f"{name}.md", f"{name}\n")
    env.batch = 1
    env.embedder.fail = lambda texts: texts[0][len("File: ")] in "abd"
    bad = env.source().path / "c.md"
    env.load_error = lambda path: LoaderError(path, "broken") if path == bad else None
    report = await env.run()
    assert (report.status, report.stats.errors, report.stats.added) == ("partial", 4, 1)
    assert report.stats.not_processed == 0


# --- findings of the second check on c6c9f98 ----------------------------------------------


def _fault(env: Env, trigger: str) -> sqlite3.Connection:
    """Make SQLite fail on `trigger` (e.g. "BEFORE INSERT ON documents"); returns the connection
    that can drop it again with `DROP TRIGGER fault`."""
    db = sqlite3.connect(env.tmp / "data" / "state.db")
    db.execute(f"CREATE TRIGGER fault {trigger} BEGIN SELECT RAISE(ABORT, 'sqlite fault'); END")
    db.commit()
    return db


async def test_a_failed_first_rebuild_is_refused_until_a_new_rebuild(env: Env) -> None:
    env.write("doc.md", "hello\n")
    db = _fault(env, "BEFORE INSERT ON documents")
    with pytest.raises(sqlite3.IntegrityError, match="sqlite fault"):
        await env.run(rebuild=True)  # there was no alias to point back at
    assert await env.index.alias_target() == "kb_v1"
    assert env.manifest.documents() == []
    db.execute("DROP TRIGGER fault")
    db.commit()
    (env.source().path / "doc.md").unlink()
    with pytest.raises(StoreError, match="rebuild into kb_v1 was interrupted"):
        await env.run()  # it would leave the point of the deleted file in search
    report = await env.run(rebuild=True)
    assert (report.status, report.collection) == ("ok", "kb_v2")
    assert await env.index.collections() == {"kb_v2"}
    assert await env.index.points() == {}
    assert (await env.run()).status == "ok"  # the note is gone


async def test_a_rebuild_that_cannot_note_the_switch_does_not_switch(env: Env) -> None:
    env.write("doc.md", "hello\n")
    await env.run()
    db = _fault(env, "BEFORE INSERT ON meta WHEN NEW.key = 'switch_pending'")
    with pytest.raises(sqlite3.IntegrityError):
        await env.run(rebuild=True)
    assert (await env.index.alias_target(), await env.index.collections()) == ("kb_v1", {"kb_v1"})
    db.execute("DROP TRIGGER fault")
    db.commit()
    assert (await env.run()).status == "ok"


async def test_a_failed_version_bump_is_finished_by_the_next_run(env: Env) -> None:
    env.write("doc.md", "hello\n")
    await env.run()
    env.write("doc.md", "hello again\n")
    db = _fault(env, "BEFORE UPDATE ON meta WHEN NEW.key = 'index_version'")
    with pytest.raises(sqlite3.IntegrityError):
        await env.run()
    assert rows(env)["s/doc.md"].status == "ok"  # the document itself is done
    assert env.manifest.index_version() == 1
    assert [p["index_version"] for p in (await env.index.points()).values()] == [2]
    db.execute("DROP TRIGGER fault")
    db.commit()
    env.reset()
    report = await env.run()
    assert (report.stats.unchanged, env.index.writes()) == (1, [])
    assert report.index_version == env.manifest.index_version() == 2
    assert not env.manifest.writes_pending()
    assert (await env.run()).index_version == 2  # bumped once, not on every run
