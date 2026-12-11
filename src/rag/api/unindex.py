"""Documents the API deleted leave the index at once (ADR-014 §4.6): an ingest of only their
file or folder, which finds the files gone and deletes their chunks and manifest rows. It loads
and embeds nothing unless a file there was added or changed meanwhile.

`rag watch` would drop a deleted document as well, but not when a whole source is emptied: it
takes that for an unmounted disk. The ingest here is the API's own, so that guard stays as it
is and still catches a disk that went away.
"""

import asyncio
from collections.abc import Sequence

from rag.api.context import Unindex
from rag.core.config import Settings, SourceConfig
from rag.core.errors import RagError
from rag.ingest.manifest import Manifest
from rag.ingest.pipeline import IngestOptions, Planner
from rag.mcp_server.wiring import open_ingester, state_db


def ingest_unindex(settings: Settings, sources: Sequence[SourceConfig]) -> Unindex:
    """The `ApiContext.unindex` of `rag serve`: blocks the calling thread for one ingest run.
    Raises `IngestLocked` while another run holds the lock, `RagError` if the run failed."""

    def unindex(source: SourceConfig, prefix: str | None) -> None:
        asyncio.run(_run(settings, sources, source, prefix))

    return unindex


async def _run(
    settings: Settings, sources: Sequence[SourceConfig], source: SourceConfig, prefix: str | None
) -> None:
    path = source.path / prefix if prefix is not None else None
    manifest = Manifest.open(state_db(settings))
    try:
        async with open_ingester(settings, Planner(list(sources), manifest)) as ingester:
            report = await ingester.run(IngestOptions(sources=(source.id,), path=path))
    finally:
        manifest.close()
    if report.status == "error":
        raise RagError(report.error or "the ingest failed")
