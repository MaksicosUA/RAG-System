"""What the MCP tools do besides `search` (TS§11.1), without the MCP SDK: chunks with their
neighbours, document text, sources and reindex jobs. Wrong input is a `ValueError` with a
short message; the server turns it into a tool error."""

import asyncio
import logging
import uuid
from collections.abc import Callable, Sequence
from contextlib import AbstractAsyncContextManager
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from rag.core.api import SearchHit
from rag.core.config import SourceConfig
from rag.core.errors import IngestLocked
from rag.core.ids import chunk_id, normalize_path
from rag.core.protocols import VectorStore
from rag.core.types import ChunkPayload, DocType
from rag.ingest.manifest import DocRow, Manifest
from rag.ingest.pipeline import Ingester, IngestOptions, IngestStats, Planner, summary

log = logging.getLogger(__name__)

MAX_NEIGHBORS = 3
MAX_LINES = 2000  # lines of a document per get_document call


# --- get_chunk ---------------------------------------------------------------------------


class ChunkView(BaseModel):
    """One chunk as stored in the index."""

    chunk_id: str
    doc_id: str
    source_id: str
    path: str
    doc_type: DocType
    language: str | None
    symbol: str | None
    breadcrumbs: list[str]
    chunk_index: int
    start_line: int
    end_line: int
    page_start: int | None
    page_end: int | None
    text: str


class ChunkResult(BaseModel):
    """`get_chunk`: the chunk and its neighbours by `chunk_index`, in document order."""

    chunks: list[ChunkView]


async def get_chunk(store: VectorStore, wanted: str, neighbors: int) -> ChunkResult:
    """The chunk `wanted` and up to `neighbors` chunks on each side of it."""
    if not 0 <= neighbors <= MAX_NEIGHBORS:
        raise ValueError(f"neighbors must be 0..{MAX_NEIGHBORS}")
    found = await store.retrieve([wanted])
    if not found:
        raise ValueError(f"no chunk {wanted}")
    center = found[0]
    first = max(0, center["chunk_index"] - neighbors)
    ids = [
        chunk_id(center["doc_id"], i) for i in range(first, center["chunk_index"] + neighbors + 1)
    ]
    return ChunkResult(chunks=[_view(p) for p in await store.retrieve(ids)])


def _view(payload: ChunkPayload) -> ChunkView:
    return ChunkView(
        **{name: payload[name] for name in ChunkView.model_fields}  # type: ignore[literal-required]
    )


def chunk_hits(result: ChunkResult) -> list[SearchHit]:
    """The chunks as hits (no score), for `format_chunks`."""
    return [
        SearchHit(
            rank=rank,
            chunk_ids=[c.chunk_id],
            score=0.0,
            **c.model_dump(exclude={"chunk_id", "chunk_index"}),
        )
        for rank, c in enumerate(result.chunks, start=1)
    ]


# --- get_document ------------------------------------------------------------------------


class DocumentPage(BaseModel):
    """`get_document`: lines of the stored text of a document, at most `MAX_LINES` per call."""

    doc_id: str
    source_id: str
    path: str
    doc_type: str | None
    start_line: int
    end_line: int
    total_lines: int
    truncated: bool  # more lines of the asked range remain
    next_start_line: int | None
    text: str


def get_document(
    manifest: Manifest,
    *,
    doc_id: str | None = None,
    source_id: str | None = None,
    path: str | None = None,
    start_line: int | None = None,
    end_line: int | None = None,
) -> DocumentPage:
    """Lines of a document from `doc_text` (never from the disk), by id or by path."""
    row = _find(manifest.documents(), doc_id, source_id, path)
    stored = manifest.text(row.doc_id)
    if stored is None:
        raise ValueError(f"{row.source_id}/{row.path} has no stored text (status {row.status})")
    for name, value in (("start_line", start_line), ("end_line", end_line)):
        if value is not None and value < 1:  # 0 is a wrong value here, not "not given"
            raise ValueError(f"{name} must be >= 1, got {value}")
    lines = stored.text.split("\n")
    total = len(lines)
    start = 1 if start_line is None else start_line
    last = total if end_line is None else min(end_line, total)
    if start > last:
        raise ValueError(f"start_line {start} is past line {last} ({total} lines)")
    end = min(last, start + MAX_LINES - 1)
    truncated = end < last
    return DocumentPage(
        doc_id=row.doc_id,
        source_id=row.source_id,
        path=row.path,
        doc_type=row.doc_type,
        start_line=start,
        end_line=end,
        total_lines=total,
        truncated=truncated,
        next_start_line=end + 1 if truncated else None,
        text="\n".join(lines[start - 1 : end]),
    )


def _find(
    rows: Sequence[DocRow], doc_id: str | None, source_id: str | None, path: str | None
) -> DocRow:
    if (doc_id is None) == (path is None):
        raise ValueError("give doc_id, or path (with source_id if several sources have it)")
    if doc_id is not None:
        matches = [r for r in rows if r.doc_id == doc_id]
        wanted = doc_id
    else:
        assert path is not None
        normalized = normalize_path(path)
        matches = [
            r
            for r in rows
            if r.path == normalized and (source_id is None or r.source_id == source_id)
        ]
        wanted = f"{source_id}/{normalized}" if source_id else normalized
    if not matches:
        raise ValueError(f"no document {wanted}")
    if len(matches) > 1:
        ids = ", ".join(sorted(r.source_id for r in matches))
        raise ValueError(f"{path} is in several sources ({ids}); give source_id")
    return matches[0]


def format_document(page: DocumentPage) -> str:
    """`source/path:L{a}-{b} of N lines`, the lines, and where to continue if cut."""
    where = f"{page.source_id}/{page.path}:L{page.start_line}-{page.end_line}"
    head = f"{where} of {page.total_lines} lines"
    tail = (
        f"\n\n(more lines: continue with start_line={page.next_start_line})"
        if page.truncated
        else ""
    )
    return head + "\n" + page.text + tail


# --- list_sources ------------------------------------------------------------------------


class SourceInfo(BaseModel):
    """A source and its documents in the index."""

    id: str
    kind: str | None  # None: not in sources.yaml any more (ADR-008)
    configured: bool
    documents_ok: int
    documents_error: int
    chunks: int
    last_indexed_at: str | None


class ServiceInfo(BaseModel):
    """State of one service search depends on."""

    name: str
    where: str
    state: str


class JobInfo(BaseModel):
    """The most recent ingest run."""

    job_id: str
    status: str
    started_at: str
    finished_at: str | None
    stats: dict[str, Any]
    error: str | None


class SourcesInfo(BaseModel):
    """`list_sources`: sources, the index and the services."""

    sources: list[SourceInfo]
    index_version: int
    collection: str | None
    services: list[ServiceInfo]
    last_job: JobInfo | None


def list_sources(
    manifest: Manifest,
    configured: Sequence[SourceConfig],
    services: Sequence[tuple[str, str, str]],
) -> SourcesInfo:
    """Documents per source (also of sources removed from sources.yaml) and the index state."""
    stats: dict[str, dict[str, Any]] = {}
    for row in manifest.documents():
        s = stats.setdefault(row.source_id, {"ok": 0, "error": 0, "chunks": 0, "last": None})
        if row.status == "ok":
            s["ok"] += 1
            s["chunks"] += row.chunk_count
        elif row.status == "error":
            s["error"] += 1
        if row.indexed_at and (s["last"] is None or row.indexed_at > s["last"]):
            s["last"] = row.indexed_at
    kinds = {s.id: s.kind for s in configured}
    ids = [s.id for s in configured] + sorted(stats.keys() - kinds.keys())
    empty = {"ok": 0, "error": 0, "chunks": 0, "last": None}
    job = manifest.last_job()
    return SourcesInfo(
        sources=[
            SourceInfo(
                id=i,
                kind=kinds.get(i),
                configured=i in kinds,
                documents_ok=stats.get(i, empty)["ok"],
                documents_error=stats.get(i, empty)["error"],
                chunks=stats.get(i, empty)["chunks"],
                last_indexed_at=stats.get(i, empty)["last"],
            )
            for i in ids
        ],
        index_version=manifest.index_version(),
        collection=manifest.meta("collection"),
        services=[ServiceInfo(name=n, where=w, state=s) for n, w, s in services],
        last_job=None
        if job is None
        else JobInfo(**{f: getattr(job, f) for f in JobInfo.model_fields}),
    )


def format_sources(info: SourcesInfo) -> str:
    """A few lines: index, each source, services, the last run."""
    lines = [f"index v{info.index_version} · collection {info.collection or '-'}", "sources:"]
    for s in info.sources:
        kind = s.kind if s.configured else "not in sources.yaml"
        last = f", last indexed {s.last_indexed_at}" if s.last_indexed_at else ""
        lines.append(
            f"  {s.id} ({kind}): ok {s.documents_ok}, error {s.documents_error}, "
            f"chunks {s.chunks}{last}"
        )
    lines.append("services: " + " · ".join(f"{s.name} {s.state}" for s in info.services))
    if info.last_job is not None:
        job = info.last_job
        line = f"last job: {job.job_id} {job.status}, started {job.started_at}"
        if job.stats:
            known = {k: v for k, v in job.stats.items() if k in IngestStats.__dataclass_fields__}
            line += f": {summary(IngestStats(**known))}"
        lines.append(line + (f"; {job.error}" if job.error else ""))
    return "\n".join(lines)


# --- reindex -----------------------------------------------------------------------------


class ReindexStarted(BaseModel):
    """`reindex`: the job is running; its row in `jobs` has this id."""

    job_id: str


IngesterFactory = Callable[[Planner], AbstractAsyncContextManager[Ingester]]


class Reindexer:
    """Runs one incremental ingest at a time in the background (TS§11.1 `reindex`)."""

    def __init__(
        self, state: Path, sources: Sequence[SourceConfig], ingester: IngesterFactory
    ) -> None:
        self._state = state
        self._sources = list(sources)
        self._ingester = ingester
        self._task: asyncio.Task[None] | None = None

    async def start(self, source_id: str | None = None, path: str | None = None) -> str:
        """Start a job and return its id once it holds the ingest lock and is recorded."""
        if self._task is not None and not self._task.done():
            raise ValueError("a reindex job is already running")
        options = IngestOptions(
            sources=(source_id,) if source_id else (), path=self._path(source_id, path)
        )
        manifest = Manifest.open(self._state)
        try:
            Planner(self._sources, manifest).scopes(options)  # bad options fail here, at once
        except BaseException:
            manifest.close()
            raise
        job_id = uuid.uuid4().hex
        task = asyncio.create_task(self._run(manifest, options, job_id))
        # Up to its first await the run is synchronous (`Ingester.run`): one turn of the loop
        # and it either holds the lock with the job recorded, or failed on the lock.
        await asyncio.sleep(0)
        if task.done() and (exc := task.exception()) is not None:
            raise ValueError(str(exc))
        self._task = task
        return job_id

    def _path(self, source_id: str | None, path: str | None) -> Path | None:
        if path is None:
            return None
        given = Path(path)
        if given.is_absolute():
            return given
        source = next((s for s in self._sources if s.id == source_id), None)
        if source is None:
            raise ValueError("a relative path needs source_id")
        return source.path / given

    async def _run(self, manifest: Manifest, options: IngestOptions, job_id: str) -> None:
        try:
            async with self._ingester(Planner(self._sources, manifest)) as ingester:
                report = await ingester.run(options, job_id=job_id)
            log.info("reindex %s: %s", job_id, report.status)
        except IngestLocked:
            raise  # `start` reports it
        except Exception:
            log.exception("reindex %s failed", job_id)  # recorded in `jobs` as well
        finally:
            manifest.close()
