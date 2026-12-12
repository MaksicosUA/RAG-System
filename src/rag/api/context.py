"""What the REST API works with (ADR-014): settings, sources, `api.db`, the token and the parts
tests replace. Shared by the routes (`rag.api.app`) and the background work
(`rag.api.tracking`)."""

import threading
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field

from rag.api.db import ApiDb
from rag.api.documents import Scanner
from rag.core.config import Settings, SourceConfig
from rag.ingest.scanner import scan
from rag.mcp_server.health import services as probe_services

PREFIX = "/api"
Probe = Callable[[Settings], Awaitable[list[tuple[str, str, str]]]]
# Drops from the index the documents of a source in a file or folder (None: all of it) whose
# files are gone: an ingest of only that path, which embeds nothing new (`rag.api.unindex`).
Unindex = Callable[[SourceConfig, str | None], None]


@dataclass(frozen=True)
class ApiContext:
    """Everything the routes use; tests pass their own."""

    settings: Settings
    sources: Sequence[SourceConfig]
    db: ApiDb
    token: str
    probe: Probe = probe_services
    scanner: Scanner = scan
    poll_s: float = 1.0  # how often `?wait=` looks at the manifest
    unindex: Unindex | None = None  # None: deleted documents leave the index with `rag watch`
    # `RAG_API_CALLBACK_SECRET` of `rag serve`; None: a `callback_url` is refused (ADR-015)
    callback_secret: str | None = None
    # One change of the sources at a time: If-Match compares with the file it replaces, and the
    # archive is never cleaned while a version is being written down.
    write_lock: threading.Lock = field(default_factory=threading.Lock)
