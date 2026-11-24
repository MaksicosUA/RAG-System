"""Search input and output: MCP tools, CLI and the result cache (TS§3.2)."""

from pydantic import BaseModel, Field, field_validator

from rag.core.types import Degraded, DocType, SearchMode


class SearchFilters(BaseModel):
    """Restrict a search; every set field must match (AND).

    An empty list means "not set", like None: clients often send `doc_type: []` for "any".
    (Qdrant would read an empty MatchAny as "match nothing", so it never reaches the store.)
    """

    doc_type: list[DocType] | None = None
    source_id: list[str] | None = None
    language: list[str] | None = None
    path_prefix: str | None = None  # "src/rag", without leading or trailing "/"

    @field_validator("doc_type", "source_id", "language", mode="after")
    @classmethod
    def _empty_is_unset(cls, value: list[str] | None) -> list[str] | None:
        return value or None

    @field_validator("path_prefix")
    @classmethod
    def _strip_slashes(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip("/")
        return value or None


class SearchRequest(BaseModel):
    """Arguments of the `search` tool."""

    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=8, ge=1, le=50)
    filters: SearchFilters = Field(default_factory=SearchFilters)
    mode: SearchMode = "hybrid"
    rerank: bool = True
    max_chars: int = Field(default=12000, ge=500, le=50000)


class SearchHit(BaseModel):
    """One ranked passage; several chunks when adjacent ones were merged."""

    rank: int  # from 1
    chunk_ids: list[str]
    doc_id: str
    source_id: str
    path: str
    doc_type: DocType
    language: str | None
    symbol: str | None
    breadcrumbs: list[str]
    start_line: int
    end_line: int
    page_start: int | None
    page_end: int | None
    score: float
    text: str


class SearchResponse(BaseModel):
    """Result of a search. `cache_hit` and `took_ms` are set per response, never cached."""

    query: str
    mode: SearchMode
    reranked: bool
    degraded: list[Degraded]
    index_version: int
    hits: list[SearchHit]
    truncated: bool  # max_chars was reached
    cache_hit: bool = False
    took_ms: float = 0.0
