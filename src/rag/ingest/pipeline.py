"""Incremental ingest (TS§5.5, ADR-008): scan, diff with the manifest, then load, chunk, encode,
embed and write the documents that changed.

A document's manifest row and text change only after its points are written, so the manifest
never runs ahead of the index and the next run redoes whatever is missing. An update overwrites
the points 0..n-1 and then deletes the tail, so a document never disappears from search midway.
"""

import fcntl
import logging
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from rag.core.config import SourceConfig
from rag.core.errors import IngestLocked, ProviderUnavailable, RagError, StoreError
from rag.core.ids import chunk_id, doc_id, normalize_path, sha256_hex
from rag.core.protocols import Chunker, DenseEmbedder, IndexAdmin, SparseEncoder, VectorStore
from rag.core.types import Chunk, DocType, Document, EmbeddedChunk, chunk_payload
from rag.ingest.loaders import load_file
from rag.ingest.loaders.base import WARNING_KEY
from rag.ingest.manifest import DocRow, DocText, Manifest
from rag.ingest.scanner import ScannedFile, ScanResult, scan

log = logging.getLogger(__name__)

# ADR-008: this many documents in a row failing because a service is down stop the run.
MAX_SERVICE_FAILURES = 3
_SERVICE_ERRORS = (ProviderUnavailable, StoreError)
# The error of the row written just before a document's points (ADR-008): if the run dies before
# the outcome is recorded, the next run redoes the document, or deletes its points if it is gone.
UNFINISHED = "the write to the store did not finish; the next run redoes it"

RunStatus = Literal["ok", "partial", "error"]


@dataclass(frozen=True, slots=True)
class IngestOptions:
    """What to index and how (TS§12 `rag ingest`)."""

    sources: tuple[str, ...] = ()  # source ids; empty: every configured source
    path: Path | None = None  # absolute; a file or directory inside a selected source
    full: bool = False
    rebuild: bool = False
    dry_run: bool = False


@dataclass(slots=True)
class IngestStats:
    """The run summary of TS§5.5 step 9, plus documents a stopped run left for the next one."""

    added: int = 0
    updated: int = 0
    deleted: int = 0
    unchanged: int = 0
    skipped: int = 0  # files and directories the scanner left out
    errors: int = 0
    duration_s: float = 0.0
    not_processed: int = 0


@dataclass(frozen=True, slots=True)
class DocError:
    """A document that failed in this run."""

    source_id: str
    path: str
    error: str
    service: bool = False  # a service was unavailable: the document itself may be fine


@dataclass(frozen=True, slots=True)
class IngestReport:
    """How a run ended."""

    status: RunStatus
    stats: IngestStats
    errors: tuple[DocError, ...]
    error: str | None  # why the run stopped early
    collection: str | None  # behind the alias after the run
    index_version: int

    @property
    def exit_code(self) -> int:
        """TS§12: 0 ok, 3 some documents failed, 1 the run stopped."""
        return {"ok": 0, "partial": 3, "error": 1}[self.status]


@dataclass(frozen=True, slots=True)
class PlannedDoc:
    """A file to process, a document to delete or one whose mtime only changed."""

    source_id: str
    path: str
    file: ScannedFile | None  # None: the file is gone
    row: DocRow | None  # None: new


@dataclass(frozen=True, slots=True)
class Plan:
    """The diff of TS§5.5 step 3 for the selected sources and path."""

    process: tuple[PlannedDoc, ...]  # new and changed (every file with --full / --rebuild)
    deleted: tuple[PlannedDoc, ...]
    touched: tuple[PlannedDoc, ...]  # same content, new mtime or size: counted as unchanged
    unchanged: int  # includes `touched`
    skipped: int
    dropped: tuple[DocRow, ...] = ()  # --rebuild: documents of sources not in sources.yaml

    @property
    def new(self) -> tuple[PlannedDoc, ...]:
        """Files not in the manifest yet."""
        return tuple(p for p in self.process if p.row is None)

    @property
    def changed(self) -> tuple[PlannedDoc, ...]:
        """Files in the manifest that are processed again."""
        return tuple(p for p in self.process if p.row is not None)


@contextmanager
def ingest_lock(path: Path) -> Iterator[None]:
    """Hold `flock(LOCK_EX | LOCK_NB)` on `path`; `IngestLocked` if another run holds it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        try:
            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise IngestLocked(f"another ingest is running (lock {path})") from None
        try:
            yield
        finally:
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def utc_now() -> str:
    """The current time as ISO-8601 UTC with seconds, e.g. 2026-11-23T20:00:00Z."""
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass(slots=True)
class _Prepared:
    planned: PlannedDoc
    doc: Document | None
    chunks: list[Chunk]
    terms: list[int]  # BM25 terms of each chunk
    error: Exception | None = None  # loading or chunking failed; recorded in document order


@dataclass(slots=True)
class _Run:
    """State of one run that is not a dry run."""

    options: IngestOptions
    plan: Plan
    store: VectorStore
    collection: str
    version: int  # index_version this run writes into payloads
    indexed_at: str
    stats: IngestStats = field(default_factory=IngestStats)
    errors: list[DocError] = field(default_factory=list[DocError])
    rows: list[tuple[DocRow, DocText | None]] = field(
        default_factory=list[tuple[DocRow, DocText | None]]
    )  # --rebuild: the new manifest, written after the alias switch
    wrote: bool = False  # a store write was attempted: the index may have changed
    pending: bool = False  # an earlier run changed the index but did not bump index_version
    failures: int = 0  # documents in a row that failed because a service is down
    stop: str | None = None


class Planner:
    """Selects sources and diffs them with the manifest; needs no service (`--dry-run`)."""

    def __init__(
        self,
        sources: Sequence[SourceConfig],
        manifest: Manifest,
        scanner: Callable[[SourceConfig], ScanResult] = scan,
    ) -> None:
        self.sources = {s.id: s for s in sources}
        self.manifest = manifest
        self._scan = scanner

    def scopes(self, options: IngestOptions) -> list[tuple[SourceConfig, str | None]]:
        """The selected sources and, with `--path`, the path inside each (None: all of it).

        Raises `ValueError` for an unknown source id, a path outside every selected source and
        `--rebuild` with `--source` or `--path` (a rebuild always covers every source).
        """
        if options.full and options.rebuild:
            raise ValueError("--full and --rebuild are mutually exclusive")
        if options.rebuild and (options.sources or options.path is not None):
            raise ValueError("--rebuild indexes every source; drop --source and --path")
        unknown = [s for s in options.sources if s not in self.sources]
        if unknown:
            raise ValueError(f"unknown source {', '.join(map(repr, unknown))}")
        selected = [self.sources[s] for s in dict.fromkeys(options.sources)] or list(
            self.sources.values()
        )
        if options.path is None:
            return [(s, None) for s in selected]
        target = options.path.resolve()
        scopes: list[tuple[SourceConfig, str | None]] = []
        for source in selected:
            root = source.path.resolve()
            if target == root:
                scopes.append((source, None))
            elif target.is_relative_to(root):
                scopes.append((source, normalize_path(target.relative_to(root).as_posix())))
        if not scopes:
            raise ValueError(f"--path {options.path} is not inside a selected source")
        return scopes

    def plan(self, options: IngestOptions) -> Plan:
        """Scan and diff with the manifest (TS§5.5 steps 2 and 3); reads files, writes nothing."""
        scopes = self.scopes(options)
        rows = self.manifest.documents()
        by_key = {(r.source_id, r.path): r for r in rows}
        reprocess = options.full or options.rebuild
        process: list[PlannedDoc] = []
        deleted: list[PlannedDoc] = []
        touched: list[PlannedDoc] = []
        unchanged = skipped = 0
        for source, prefix in scopes:
            result = self._scan(source)
            skipped += sum(1 for s in result.skipped if _within(s.path.rstrip("/"), prefix))
            on_disk = {f.path: f for f in result.files if _within(f.path, prefix)}
            for path, file in on_disk.items():
                row = by_key.get((source.id, path))
                item = PlannedDoc(source.id, path, file, row)
                if row is None or reprocess or row.status == "error":
                    process.append(item)
                elif row.mtime == file.mtime and row.size == file.size:
                    unchanged += 1
                elif _file_hash(file) == row.content_hash:
                    touched.append(item)
                    unchanged += 1
                else:
                    process.append(item)
            deleted += [
                PlannedDoc(source.id, r.path, None, r)
                for r in rows
                if r.source_id == source.id and r.path not in on_disk and _within(r.path, prefix)
            ]
        dropped = (
            tuple(r for r in rows if r.source_id not in self.sources) if options.rebuild else ()
        )
        return Plan(tuple(process), tuple(deleted), tuple(touched), unchanged, skipped, dropped)


class Ingester:
    """Runs ingest (TS§5.5); every dependency comes in through here."""

    def __init__(
        self,
        *,
        planner: Planner,
        index: IndexAdmin,
        embedder: DenseEmbedder,
        chunker: Chunker,
        encoder: Callable[[float], SparseEncoder],
        lock_path: Path,
        collection_prefix: str,
        embed_batch_size: int,
        load: Callable[[Path, SourceConfig], Document] = load_file,
        clock: Callable[[], float] = time.monotonic,
        now: Callable[[], str] = utc_now,
    ) -> None:
        self._planner = planner
        self._sources = planner.sources
        self._manifest = planner.manifest
        self._index = index
        self._embedder = embedder
        self._chunker = chunker
        self._encoder = encoder  # avgdl -> encoder
        self._lock_path = lock_path
        self._prefix = collection_prefix
        self._batch = embed_batch_size
        self._load = load
        self._clock = clock
        self._now = now

    # --- the run -----------------------------------------------------------------------

    async def run(self, options: IngestOptions, *, job_id: str | None = None) -> IngestReport:
        """Index the selected sources (TS§5.5). Not for `--dry-run`: use `Planner.plan`.

        `job_id` names the row in `jobs` (MCP `reindex` returns it before the run ends). Up to
        the first await the run is synchronous: options checked, lock taken, job recorded.

        Raises `IngestLocked` if another run is active, `ValueError` for bad options and
        `RagError` if the index cannot be prepared; the job is then recorded as an error.
        """
        if options.dry_run:
            raise ValueError("a dry run only plans: call Planner.plan()")
        self._planner.scopes(options)  # bad options fail before the lock and the job
        started = self._clock()
        with ingest_lock(self._lock_path):
            job = self._manifest.start_job(
                source_id=",".join(options.sources) or None,
                path=str(options.path) if options.path is not None else None,
                started_at=self._now(),
                job_id=job_id,
            )
            try:
                report = await self._run(options, started)
            except BaseException as exc:
                self._manifest.finish_job(
                    job,
                    status="error",
                    finished_at=self._now(),
                    stats={},
                    error=f"{type(exc).__name__}: {exc}",
                )
                raise
            self._manifest.finish_job(
                job,
                status=report.status,
                finished_at=self._now(),
                stats=asdict(report.stats),
                error=report.error,
            )
        log.info("ingest %s: %s", report.status, summary(report.stats))
        return report

    async def _run(self, options: IngestOptions, started: float) -> IngestReport:
        plan = self._planner.plan(options)
        if plan.touched:
            self._manifest.touch([_touched_row(p) for p in plan.touched])
        target = await self._index.alias_target()
        if options.rebuild:
            collection = self._name(self._version_of(target) + 1)
            await self._index.drop_collection(collection)  # a leftover of a failed rebuild
            await self._index.ensure_collection(collection)
            store = self._index.store(collection)
        elif target is None:
            if self._manifest.documents():
                raise StoreError(
                    "the collection alias is missing but the manifest lists documents; "
                    "run `rag ingest --rebuild`"
                )
            collection = self._name(self._version_of(None) + 1)
            await self._index.ensure_collection(collection)
            await self._index.switch_alias(collection)
            store = self._index.store()
        else:
            if self._manifest.switch_pending() == target:
                raise StoreError(
                    f"a rebuild into {target} was interrupted after the alias switch, so the "
                    "manifest does not describe it; run `rag ingest --rebuild`"
                )
            recorded = self._manifest.meta("collection")
            if recorded is not None and recorded != target:
                raise StoreError(
                    f"the alias points at {target} but the manifest describes {recorded}, "
                    "probably after an interrupted rebuild; run `rag ingest --rebuild`"
                )
            collection = target
            await self._index.ensure_collection(collection)  # checks its schema (TS§8.1)
            store = self._index.store()

        run = _Run(
            options=options,
            plan=plan,
            store=store,
            collection=collection,
            version=self._manifest.index_version() + 1,
            indexed_at=self._now(),
            pending=self._manifest.writes_pending(),
        )
        run.stats.unchanged = plan.unchanged
        run.stats.skipped = plan.skipped
        prepared = self._prepare(run)
        avgdl = self._avgdl(run, prepared)
        encoder = self._encoder(avgdl or float(self._manifest.meta("bm25_avgdl") or 1.0))
        await self._write_all(run, prepared, encoder)
        if not options.rebuild:
            await self._delete_all(run)
        return await self._finish(run, target, avgdl, started)

    def _prepare(self, run: _Run) -> list[_Prepared]:
        """Load, chunk and count terms of every document to process (CPU only)."""
        counter = self._encoder(1.0)
        prepared: list[_Prepared] = []
        for planned in run.plan.process:
            file = planned.file
            assert file is not None
            try:
                doc = self._load(file.abs_path, self._sources[planned.source_id])
                chunks = self._chunker.chunk(doc)
                terms = [counter.count_terms(c.embed_text, doc.doc_type) for c in chunks]
            except Exception as exc:  # recorded in its turn, unless the run stops before
                prepared.append(_Prepared(planned, None, [], [], error=exc))
                continue
            prepared.append(_Prepared(planned, doc, chunks, terms))
        return prepared

    def _avgdl(self, run: _Run, prepared: Sequence[_Prepared]) -> float | None:
        """Two-pass avgdl on the first, `--full` and `--rebuild` run (TS§5.5); else None."""
        if not (
            run.options.full or run.options.rebuild or self._manifest.meta("bm25_avgdl") is None
        ):
            return None
        terms = sum(sum(p.terms) for p in prepared)
        chunks = sum(len(p.chunks) for p in prepared)
        if not run.options.rebuild:  # documents this run neither rewrites nor deletes stay
            redone = {(p.source_id, p.path) for p in (*run.plan.process, *run.plan.deleted)}
            for row in self._manifest.documents():
                if row.status == "ok" and (row.source_id, row.path) not in redone:
                    terms += row.bm25_terms
                    chunks += row.chunk_count
        if chunks == 0:
            return None
        return terms / chunks if terms > 0 else 1.0  # no terms at all: avgdl does not matter

    async def _write_all(
        self, run: _Run, prepared: Sequence[_Prepared], encoder: SparseEncoder
    ) -> None:
        start = done = 0
        while start < len(prepared) and run.stop is None:
            end, texts = start, 0
            while end < len(prepared) and (end == start or texts < self._batch):
                texts += len(prepared[end].chunks)
                end += 1
            group = prepared[start:end]
            vectors = await self._embed_group(group)
            for item, dense in zip(group, vectors, strict=True):
                if run.stop is not None:
                    break
                if item.error is not None:
                    self._failed(run, item.planned, None, item.error, attempted=None)
                else:
                    await self._write(run, item, dense, encoder)
                done += 1
            start = end
        run.stats.not_processed += len(prepared) - done

    async def _embed_group(self, group: Sequence[_Prepared]) -> list[list[list[float]] | None]:
        """One embedding call for a group of small documents. If it fails, each document is
        embedded alone, so one bad document fails alone."""
        texts = [c.embed_text for p in group for c in p.chunks]
        if len(group) == 1 or not texts:
            return [None] * len(group)
        try:
            vectors = await self._embedder.embed_documents(texts)
        except ProviderUnavailable:
            return [None] * len(group)
        if len(vectors) != len(texts):
            return [None] * len(group)
        result: list[list[list[float]] | None] = []
        offset = 0
        for p in group:
            result.append(vectors[offset : offset + len(p.chunks)])
            offset += len(p.chunks)
        return result

    async def _write(
        self,
        run: _Run,
        item: _Prepared,
        dense: list[list[float]] | None,
        encoder: SparseEncoder,
    ) -> None:
        """Embed (unless done), encode, upsert and delete the tail of one document."""
        doc, chunks = item.doc, item.chunks
        assert doc is not None
        old = 0 if run.options.rebuild or item.planned.row is None else item.planned.row.chunk_count
        attempted = False
        try:
            if dense is None:
                texts = [c.embed_text for c in chunks]
                dense = await self._embedder.embed_documents(texts) if texts else []
            doc_types: list[DocType] = [doc.doc_type] * len(chunks)
            sparse = encoder.encode_documents([c.embed_text for c in chunks], doc_types)
            points = [
                EmbeddedChunk(
                    point_id=c.chunk_id,
                    dense=d,
                    sparse=s,
                    payload=chunk_payload(
                        doc, c, indexed_at=run.indexed_at, index_version=run.version
                    ),
                )
                for c, d, s in zip(chunks, dense, sparse, strict=True)
            ]
            if points or old > len(chunks):
                self._will_write(run)
                if not run.options.rebuild:  # a trace that survives a crash or a cancel
                    unfinished = self._error_row(run, item.planned, doc, UNFINISHED, len(chunks))
                    self._manifest.save(unfinished)
                attempted = True
            if points:
                await run.store.upsert(points)
            if old > len(chunks):
                await run.store.delete_points(
                    [chunk_id(doc.doc_id, i) for i in range(len(chunks), old)]
                )
        except Exception as exc:
            self._failed(run, item.planned, doc, exc, attempted=len(chunks) if attempted else None)
            return
        run.failures = 0
        row = DocRow(
            doc_id=doc.doc_id,
            source_id=doc.source_id,
            path=doc.path,
            doc_type=doc.doc_type,
            content_hash=doc.content_hash,
            mtime=doc.mtime,
            size=doc.size,
            chunk_count=len(chunks),
            bm25_terms=sum(item.terms),
            indexed_at=run.indexed_at,
            status="ok",
            error=doc.meta.get(WARNING_KEY),
        )
        self._record(run, row, DocText(doc.text, doc.pages))
        old_row = item.planned.row
        if old_row is None or old_row.indexed_at is None:  # never indexed before
            run.stats.added += 1
        else:
            run.stats.updated += 1

    async def _delete_all(self, run: _Run) -> None:
        for i, planned in enumerate(run.plan.deleted):
            if run.stop is not None:
                run.stats.not_processed += len(run.plan.deleted) - i
                return
            row = planned.row
            assert row is not None
            try:
                self._will_write(run)
                await run.store.delete_docs([row.doc_id])
            except Exception as exc:
                self._failed(run, planned, None, exc, attempted=row.chunk_count)
                continue
            run.failures = 0
            self._manifest.delete(row.doc_id)
            run.stats.deleted += 1

    def _failed(
        self,
        run: _Run,
        planned: PlannedDoc,
        doc: Document | None,
        exc: Exception,
        *,
        attempted: int | None,
    ) -> None:
        """Record a failed document (TS§5.5 step 7) and count service failures (ADR-008).

        `attempted`: how many points a failed store write may have left, None if no write ran.
        """
        message = f"{type(exc).__name__}: {exc}"
        log.info("ingest: %s/%s failed: %s", planned.source_id, planned.path, message)
        service = isinstance(exc, _SERVICE_ERRORS)
        run.errors.append(DocError(planned.source_id, planned.path, message, service))
        run.stats.errors += 1
        self._record(run, self._error_row(run, planned, doc, message, attempted), None)
        if not service:
            run.failures = 0  # "in a row": any other outcome ends the streak
        else:
            run.failures += 1
            if run.failures >= MAX_SERVICE_FAILURES:
                run.stop = (
                    f"stopped after {run.failures} documents in a row failed because a service "
                    f"is unavailable; last: {message}"
                )
                log.warning("ingest: %s", run.stop)

    def _error_row(
        self,
        run: _Run,
        planned: PlannedDoc,
        doc: Document | None,
        message: str,
        attempted: int | None,
    ) -> DocRow:
        """The row of a failed document. A known one keeps what is indexed and only widens
        the bound of its possible points; a new one gets the bound of what was attempted."""
        old = None if run.options.rebuild else planned.row
        if old is not None:
            return replace(
                old,
                status="error",
                error=message,
                chunk_count=max(old.chunk_count, attempted or 0),
            )
        file = planned.file
        assert file is not None
        return DocRow(
            doc_id=doc.doc_id if doc else doc_id(planned.source_id, planned.path),
            source_id=planned.source_id,
            path=planned.path,
            doc_type=doc.doc_type if doc else None,
            content_hash=doc.content_hash if doc else "",
            mtime=file.mtime,
            size=file.size,
            chunk_count=attempted or 0,
            bm25_terms=0,
            indexed_at=None,
            status="error",
            error=message,
        )

    def _will_write(self, run: _Run) -> None:
        """Before the first store write of an incremental run, note that index_version is
        due, so a run that dies before `finish` leaves the bump to the next one."""
        if not run.wrote and not run.options.rebuild:
            self._manifest.begin_writes()
        run.wrote = True

    def _record(self, run: _Run, row: DocRow, text: DocText | None) -> None:
        """Commit a document now, or keep it for the manifest a rebuild writes at the end."""
        if run.options.rebuild:
            run.rows.append((row, text))
        else:
            self._manifest.save(row, text)

    async def _finish(
        self, run: _Run, target: str | None, avgdl: float | None, started: float
    ) -> IngestReport:
        version = self._manifest.index_version()
        if run.options.rebuild and run.stop is not None:
            await self._drop_quietly(run.collection)  # the alias still points at the old one
        elif run.options.rebuild:
            recorded = self._manifest.meta("collection")
            try:  # the next run must know, if the manifest is not rewritten after the switch
                self._manifest.begin_switch(run.collection)
            except Exception:
                await self._drop_quietly(run.collection)
                raise
            await self._index.switch_alias(run.collection)
            run.stats.deleted = len(run.plan.deleted) + len(run.plan.dropped)
            version += 1
            try:
                self._manifest.replace_all(
                    run.rows, index_version=version, collection=run.collection, avgdl=avgdl
                )
            except Exception:
                await self._switch_back(target, run.collection)
                raise
            # The old collection, and the one the manifest named if a rebuild was interrupted.
            for old in sorted({n for n in (target, recorded) if n and n != run.collection}):
                await self._drop_quietly(old)
        else:
            bump = run.wrote or run.pending
            if bump:
                version += 1
            self._manifest.finish(
                index_version=version if bump else None,
                collection=run.collection,
                avgdl=avgdl if run.wrote else None,
            )
        run.stats.duration_s = round(self._clock() - started, 3)
        status: RunStatus = (
            "error" if run.stop is not None else "partial" if run.stats.errors else "ok"
        )
        return IngestReport(
            status=status,
            stats=run.stats,
            errors=tuple(run.errors),
            error=run.stop,
            collection=target if run.options.rebuild and run.stop is not None else run.collection,
            index_version=version,
        )

    async def _switch_back(self, target: str | None, new: str) -> None:
        """The manifest still describes `target`: point the alias back at it. If that fails
        too, the next run sees the alias and the manifest disagree and asks for a rebuild."""
        if target is None:  # no alias to go back to; the next run refuses (switch_pending)
            log.warning("ingest: the manifest was not written; run `rag ingest --rebuild`")
            return
        try:
            await self._index.switch_alias(target)
        except RagError as exc:
            log.warning("ingest: could not point the alias back at %s: %s", target, exc)
            return
        await self._drop_quietly(new)

    async def _drop_quietly(self, name: str) -> None:
        try:
            await self._index.drop_collection(name)
        except RagError as exc:
            log.warning("ingest: could not drop collection %s: %s", name, exc)

    # --- naming ------------------------------------------------------------------------

    def _name(self, version: int) -> str:
        return f"{self._prefix}{version}"

    def _version_of(self, target: str | None) -> int:
        """Version number of the current collection: from the alias, else from the manifest."""
        name = target or self._manifest.meta("collection") or ""
        number = name.removeprefix(self._prefix)
        return int(number) if name.startswith(self._prefix) and number.isdigit() else 0


def _within(path: str, prefix: str | None) -> bool:
    return prefix is None or path == prefix or path.startswith(prefix + "/")


def _file_hash(file: ScannedFile) -> str | None:
    """sha256 of the file bytes, None if it cannot be read (then it is processed and the loader
    reports the error)."""
    try:
        return sha256_hex(file.abs_path.read_bytes())
    except OSError:
        return None


def _touched_row(planned: PlannedDoc) -> DocRow:
    assert planned.row is not None and planned.file is not None
    return replace(planned.row, mtime=planned.file.mtime, size=planned.file.size)


def summary(stats: IngestStats) -> str:
    """One line with the counts of TS§5.5 step 9."""
    return (
        f"added {stats.added}, updated {stats.updated}, deleted {stats.deleted}, "
        f"unchanged {stats.unchanged}, skipped {stats.skipped}, errors {stats.errors}, "
        f"{stats.duration_s:g} s"
        + (f", not processed {stats.not_processed}" if stats.not_processed else "")
    )
