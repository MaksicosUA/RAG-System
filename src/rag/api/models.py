"""Request and response bodies of the REST API (ADR-014, TS§11.5); the OpenAPI schema at
`/api/openapi.json` is generated from them."""

from typing import Literal

from pydantic import BaseModel, Field

from rag.core.config import DeletePolicy, SourceKind
from rag.mcp_server.tools import JobInfo, ServiceInfo


class ErrorBody(BaseModel):
    """What went wrong: a stable `code` for workflows and a message for people."""

    code: str = Field(examples=["unauthorized"])
    message: str


class ErrorResponse(BaseModel):
    """Every error of the API has this shape."""

    error: ErrorBody


class WatchInfo(BaseModel):
    """`rag watch`, which indexes what the API writes (ADR-013)."""

    state: Literal["running", "stopped"]
    pid: int | None


class StatusInfo(BaseModel):
    """`GET /api/status`: the index, the services, the indexer and the API's own queue."""

    index_version: int
    collection: str | None
    services: list[ServiceInfo]
    watch: WatchInfo
    last_job: JobInfo | None
    operations_pending: int


class SourceItem(BaseModel):
    """One source: what the API may do with it and what is indexed."""

    id: str
    kind: SourceKind | None  # None: no longer in sources.yaml, its documents still indexed
    configured: bool
    path: str | None
    write: bool
    delete: DeletePolicy | None
    documents_ok: int
    documents_error: int
    chunks: int
    last_indexed_at: str | None


class SourcesList(BaseModel):
    """`GET /api/sources`."""

    sources: list[SourceItem]
