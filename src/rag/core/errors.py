"""Error hierarchy (TS§3.5)."""

from pathlib import Path


class RagError(Exception):
    """Base class for all errors raised by this package."""


class ConfigError(RagError):
    """Invalid or missing configuration; the message names the offending field."""


class SourceError(RagError):
    """A configured source is unavailable or its path does not exist."""


class LoaderError(RagError):
    """A single file could not be loaded; the scan of other files continues."""

    def __init__(self, path: Path | str, reason: str) -> None:
        self.path = str(path)
        self.reason = reason
        super().__init__(f"{self.path}: {reason}")


class ProviderUnavailable(RagError):
    """The model server is unreachable, timed out or kept failing after retries."""


class StoreError(RagError):
    """The vector store (Qdrant) failed."""


class CacheError(RagError):
    """The cache (Redis) failed. Never leaves the cache module: it degrades instead."""


class IngestLocked(RagError):
    """Another ingest run holds the lock."""
