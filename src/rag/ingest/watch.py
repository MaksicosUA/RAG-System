"""Auto-reindex (ADR-013): `rag watch` polls the sources and runs an incremental ingest of the
ones that changed, once their changes have stayed the same for `watch.quiet_s`.

A poll is the read-only plan of `rag ingest --dry-run`: the same scanner rules and the same diff
with the manifest. So the watcher sees exactly what an ingest would do, including edits made
while it was not running, and needs nothing beyond the ingest itself.
"""

import asyncio
import logging
import os
import time
from collections.abc import Callable, Sequence
from contextlib import AbstractAsyncContextManager
from pathlib import Path
from typing import Protocol

from rag.core.config import SourceConfig, WatchConfig
from rag.core.errors import IngestLocked, RagError
from rag.ingest.manifest import Manifest
from rag.ingest.pipeline import IngestOptions, IngestReport, Plan, Planner

log = logging.getLogger(__name__)

POLL_SHARE = 0.05  # a poll takes at most this share of the time: a slow one lengthens the pause
MAX_WAIT_S = 60.0  # changes that never settle are indexed after this long anyway
MAX_BACKOFF_S = 300.0  # the longest pause before retrying after a service failure
_MAX_DOUBLINGS = 16  # keeps the backoff arithmetic finite however long an outage lasts

# A pending change: (source_id, path, mtime, size); mtime and size are None for a deleted file.
Change = tuple[str, str, float | None, int | None]


class IngestRunner(Protocol):
    """What the watcher needs of an `Ingester`."""

    async def run(self, options: IngestOptions, *, job_id: str | None = None) -> IngestReport:
        """Run one ingest (TS§5.5)."""
        ...


IngesterFactory = Callable[[Planner], AbstractAsyncContextManager[IngestRunner]]


class Watcher:
    """Keeps the index in step with the sources (ADR-013).

    Every pause it plans an incremental ingest of every source without writing anything. When
    the pending changes are the same at two polls `quiet_s` apart, it runs an ingest of the
    sources they are in. A document that failed by itself is not retried until its file
    changes; a run spoiled by a service is retried with a growing pause.
    """

    def __init__(
        self,
        *,
        sources: Sequence[SourceConfig],
        state: Path,
        ingester: IngesterFactory,
        config: WatchConfig,
        max_wait_s: float = MAX_WAIT_S,
        max_backoff_s: float = MAX_BACKOFF_S,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._sources = list(sources)
        self._state = state
        self._ingester = ingester
        self._interval = config.interval_s
        self._quiet = config.quiet_s
        self._max_wait = max_wait_s
        self._max_backoff = max_backoff_s
        self._clock = clock
        self._seen: frozenset[Change] = frozenset()  # what was pending at the last poll
        self._since: float | None = None  # when changes started to be pending
        self._settled: set[Change] = set()  # failed by themselves: not retried while unchanged
        self._failures = 0  # runs in a row that a service failure spoiled
        self._broken: dict[str, str] = {}  # source id -> why it cannot be scanned

    async def run(self, ready: Path | None = None) -> None:
        """Poll until cancelled. `ready` receives the pid once polling has begun and is removed
        on the way out (`scripts/proc.sh` checks it)."""
        names = ", ".join(s.id for s in self._sources)
        log.info("watch: polling %s every %g s", names, self._interval)
        pid = str(os.getpid())
        if ready is not None:
            _write(ready, pid)
        try:
            while True:
                pause = await self.step()
                await asyncio.sleep(pause)
        finally:
            if ready is not None:
                _remove(ready, pid)

    async def step(self) -> float:
        """Poll once and run an ingest if the changes are quiet; returns the pause to the next
        poll. Never raises, except `CancelledError`."""
        started = self._clock()
        try:
            changes = self.poll()
        except Exception as exc:  # the manifest cannot be read: nothing to compare with
            return self._retry(f"{type(exc).__name__}: {exc}")
        now = self._clock()
        pause = max(self._interval, (now - started) / POLL_SHARE)
        self._settled &= changes  # a document that changed again, or is gone, is retried
        pending = changes - self._settled
        if not pending:
            self._seen, self._since = frozenset(), None
            return pause
        if self._since is None:
            self._since = now
        if pending != self._seen and now - self._since < self._max_wait:
            self._seen = pending
            return self._quiet
        self._seen = pending
        return max(pause, await self._ingest(pending))

    def poll(self) -> frozenset[Change]:
        """Every pending change: new, changed, touched and deleted files and documents that
        failed before. A source that cannot be scanned is left out and logged once."""
        changes: set[Change] = set()
        with Manifest.read_only(self._state) as manifest:
            planner = Planner(self._sources, manifest)
            for source in self._sources:
                try:
                    plan = planner.plan(IngestOptions(sources=(source.id,)))
                except Exception as exc:  # e.g. its directory is gone with an unmounted disk
                    self._note(source.id, f"{type(exc).__name__}: {exc}")
                    continue
                if plan.deleted and not (plan.process or plan.touched or plan.unchanged):
                    # Every file gone at once is more likely an unmounted disk than an intent.
                    self._note(
                        source.id,
                        f"no files, but {len(plan.deleted)} documents in the index; to delete "
                        f"them, run `rag ingest --source {source.id}`",
                    )
                    continue
                self._note(source.id, None)
                changes |= _changes(plan)
        return frozenset(changes)

    async def _ingest(self, pending: frozenset[Change]) -> float:
        ids = tuple(sorted({c[0] for c in pending}))
        log.info("watch: %d change(s) in %s; indexing", len(pending), ", ".join(ids))
        try:
            report = await self._run(IngestOptions(sources=ids))
        except IngestLocked:
            log.info("watch: another ingest is running; trying again in %g s", self._interval)
            return self._interval
        except RagError as exc:  # a service is down, or the index needs a rebuild
            return self._retry(f"{type(exc).__name__}: {exc}")
        except Exception as exc:
            log.exception("watch: the ingest failed")
            return self._retry(f"{type(exc).__name__}: {exc}")
        if report.status == "error" or any(e.service for e in report.errors):
            return self._retry(report.error or "a service failed some documents")
        failed = {(e.source_id, e.path) for e in report.errors}
        self._settled |= {c for c in pending if (c[0], c[1]) in failed}
        self._failures = 0
        self._seen, self._since = frozenset(), None
        return self._interval

    async def _run(self, options: IngestOptions) -> IngestReport:
        manifest = Manifest.open(self._state)
        try:
            async with self._ingester(Planner(self._sources, manifest)) as ingester:
                return await ingester.run(options)
        finally:
            manifest.close()

    def _retry(self, why: str) -> float:
        pause = min(self._interval * 2 ** min(self._failures, _MAX_DOUBLINGS), self._max_backoff)
        self._failures += 1
        log.warning("watch: %s; trying again in %g s", why, pause)
        return pause

    def _note(self, source_id: str, problem: str | None) -> None:
        """Log a source that cannot be scanned when that starts or changes, and when it ends."""
        if self._broken.get(source_id) == problem:
            return
        if problem is None:
            del self._broken[source_id]
            log.info("watch: source %s can be scanned again", source_id)
        else:
            self._broken[source_id] = problem
            log.warning("watch: cannot scan source %s: %s", source_id, problem)


def ready_file(data_dir: Path) -> Path:
    """Where `scripts/proc.sh` has `rag watch` write its pid (`--ready-file`)."""
    return data_dir / "run" / "watch.ready"


def running_pid(ready: Path) -> int | None:
    """The pid in `ready` if that process is alive, else None (not started, or stopped)."""
    try:
        pid = int(ready.read_text().strip())
    except (OSError, ValueError):
        return None
    try:
        os.kill(pid, 0)
    except PermissionError:
        return pid  # alive, run by another user
    except OSError:
        return None
    return pid


def _changes(plan: Plan) -> set[Change]:
    found: set[Change] = set()
    for item in (*plan.process, *plan.touched):
        assert item.file is not None
        found.add((item.source_id, item.path, item.file.mtime, item.file.size))
    found |= {(item.source_id, item.path, None, None) for item in plan.deleted}
    return found


def _write(ready: Path, pid: str) -> None:
    ready.parent.mkdir(parents=True, exist_ok=True)
    ready.write_text(pid + "\n")


def _remove(ready: Path, pid: str) -> None:
    """Remove the file if it is still ours."""
    try:
        if ready.read_text().strip() == pid:
            ready.unlink()
    except OSError:
        pass
