"""Request and response bodies of the REST API (ADR-014, TS§11.5); the OpenAPI schema at
`/api/openapi.json` is generated from them."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from rag.api.db import OperationStatus
from rag.core.config import DeletePolicy, SourceKind
from rag.ingest.scanner import SkipReason
from rag.mcp_server.tools import JobInfo, ServiceInfo

DocumentStatus = Literal["indexed", "pending", "error", "skipped", "missing"]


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


class DocumentInfo(BaseModel):
    """A document: its file in the source compared with what the index holds."""

    source: str
    path: str  # relative to the source, POSIX
    status: DocumentStatus
    content_hash: str | None = Field(
        description="sha256 of the file on disk, also the ETag. In a list only when the "
        "manifest knows it or the file changed; ask for the document itself to have it always."
    )
    size: int | None  # bytes on disk; None: no file
    modified_at: str | None  # mtime of the file
    doc_type: str | None
    in_index: bool = Field(description="search can return a version of it now")
    chunks: int
    indexed_at: str | None  # when the version in the index was indexed
    error: str | None = Field(
        description="why the last ingest of it failed; for an indexed one, the loader's warning"
    )
    skip_reason: SkipReason | None  # why the source does not index the file
    locked: bool = Field(
        default=False, description="the API may neither change nor delete it (`…/lock`)"
    )


class DocumentList(BaseModel):
    """`GET /api/documents`: one page, sorted by source and path."""

    documents: list[DocumentInfo]
    total: int  # documents matching the filters, on every page
    next_cursor: str | None  # pass as `cursor` with the same filters; None: the last page


class AuditItem(BaseModel):
    """A request that changed something or was refused."""

    id: int
    at: str
    method: str
    path: str
    status: int
    client: str | None  # User-Agent
    remote: str | None  # client address
    operation_id: str | None
    detail: str | None


class AuditList(BaseModel):
    """`GET /api/audit`: entries oldest first."""

    entries: list[AuditItem]
    next_cursor: str | None = Field(
        description="pass as `cursor` for the entries after these, now or later (polling); "
        "None only when nothing was returned and no cursor was given"
    )
    more: bool  # entries after these exist already


class CallbackInfo(BaseModel):
    """Where the result of an operation is sent once it finishes, and how far that got."""

    url: str
    status: Literal["pending", "delivered", "failed"]
    attempts: int = Field(description="how many times sending was tried")
    next_attempt_at: str | None = Field(
        default=None, description="when the next try is due; None when not planned yet"
    )
    last_error: str | None = Field(default=None, description="why the last try failed")


class OperationInfo(BaseModel):
    """A change asked of the API and how far it has got (`rag watch` indexes what is written)."""

    operation_id: str
    kind: str  # write, retry, ...
    source: str | None
    path: str | None
    status: OperationStatus
    finished: bool = Field(description="the status will not change any more")
    content_hash: str | None = Field(description="sha256 of the bytes the operation wrote")
    created_at: str
    updated_at: str
    error: str | None  # why it failed or was cancelled; unfinished: why the last try failed
    waiting_for: str | None = Field(
        description="what an unfinished operation waits for, e.g. `rag watch` not running"
    )
    detail: dict[str, Any]
    callback: CallbackInfo | None = Field(
        default=None, description="the `callback_url` of the operation, if one was given"
    )


class OperationList(BaseModel):
    """`GET /api/operations`: operations oldest first."""

    operations: list[OperationInfo]
    next_cursor: str | None = Field(
        description="pass as `cursor` for the operations after these, now or later (polling); "
        "None only when nothing was returned and no cursor was given"
    )
    more: bool  # operations after these exist already


class ReplacedBy(BaseModel):
    """What took the place of an archived version."""

    path: str  # the document the operation wrote, relative to the source
    content_hash: str | None  # sha256 of the bytes it wrote


class VersionInfo(BaseModel):
    """A version of a document kept in the archive."""

    version: int = Field(description="pass it to `restore`")
    content_hash: str  # sha256 of the archived bytes
    size: int  # bytes
    modified_at: str | None  # mtime of the file when it was archived
    archived_at: str
    expires_at: str  # removed for good after this (api.archive_days)
    reason: str  # overwritten, replaced, ...
    operation_id: str | None  # the operation that archived it
    replaced_by: ReplacedBy | None = Field(
        description="what the operation wrote in its place; "
        "None when the operation is no longer known"
    )


class VersionList(BaseModel):
    """`GET /api/documents/{source}/{path}/history`: newest first."""

    source: str
    path: str
    versions: list[VersionInfo]


class RestoreRequest(BaseModel):
    """`POST /api/documents/{source}/{path}/restore`: which archived version to write back."""

    model_config = ConfigDict(extra="forbid")

    version: int = Field(ge=1, strict=True, description="`version` from the document's history")


class DeletionItem(BaseModel):
    """A document a deletion removes."""

    path: str
    content_hash: str  # sha256 of the file when the deletion was asked for
    size: int  # bytes


class ConfirmationInfo(BaseModel):
    """A deletion waiting for `POST /api/confirmations/{id}`, or what became of it."""

    confirmation_id: str
    operation_id: str
    status: OperationStatus  # awaiting_confirmation, then indexing / done, expired, cancelled
    source: str
    prefix: str | None = Field(description="the folder or file asked for; None: the whole source")
    total: int  # documents the deletion removes
    documents: list[DeletionItem] = Field(description="the first 1000 of them, by path")
    created_at: str
    expires_at: str  # not executed after this


class LockInfo(BaseModel):
    """Whether the API may change or delete a document."""

    source: str
    path: str
    locked: bool
    locked_at: str | None  # since when; None: not locked
