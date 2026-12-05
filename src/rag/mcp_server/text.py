"""Text the tools return (TS§11.2): compact for an LLM; the same data is in `structuredContent`.

`rag search` prints exactly what the `search` tool returns.
"""

from collections.abc import Sequence

from rag.core.api import SearchFilters, SearchHit, SearchResponse
from rag.core.types import Degraded
from rag.retrieval.format import HIT_SEPARATOR, format_hit, reference

DEGRADED: dict[Degraded, str] = {
    "reranker_unavailable": "reranker unavailable — results not reranked",
    "embedder_unavailable": "embedder unavailable — BM25 only",
    "cache_unavailable": "cache unavailable",
}


def footer(response: SearchResponse) -> str:
    """`(mode=hybrid · reranked · index v17 · 212 ms)`, then a `⚠` note per degradation.

    Fields without a value are left out; `truncated` says that `max_chars` cut the hits.
    """
    fields = [
        f"mode={response.mode}",
        "reranked" if response.reranked else None,
        f"index v{response.index_version}",
        f"{round(response.took_ms)} ms",
        "truncated by max_chars" if response.truncated else None,
    ]
    line = "(" + " · ".join(f for f in fields if f) + ")"
    return line + "".join(f" ⚠ {DEGRADED[d]}" for d in response.degraded)


def active_filters(filters: SearchFilters) -> str:
    """`doc_type=code,pdf · path_prefix=src/rag`, or "" when nothing is set."""
    parts = [
        f"{name}={','.join(values)}"
        for name, values in (
            ("doc_type", filters.doc_type),
            ("source_id", filters.source_id),
            ("language", filters.language),
        )
        if values
    ]
    if filters.path_prefix:
        parts.append(f"path_prefix={filters.path_prefix}")
    return " · ".join(parts)


def format_response(response: SearchResponse, filters: SearchFilters) -> str:
    """The text of the `search` tool: hits separated by `---`, then the footer."""
    if response.hits:
        body = HIT_SEPARATOR.join(format_hit(hit) for hit in response.hits)
    else:
        active = active_filters(filters)
        body = "No results." + (f" Filters: {active}" if active else "")
    return body + "\n\n" + footer(response)


def format_chunks(hits: Sequence[SearchHit], requested: str) -> str:
    """The text of `get_chunk`: the chunk and its neighbours in document order, no scores."""
    blocks: list[str] = []
    for hit in hits:
        kind = f"{hit.doc_type}/{hit.language}" if hit.language else hit.doc_type
        mark = "requested" if requested in hit.chunk_ids else None
        fields = [f"[{hit.rank}] {reference(hit)}", kind, hit.symbol, mark]
        blocks.append(" · ".join(f for f in fields if f) + "\n" + hit.text)
    return HIT_SEPARATOR.join(blocks)
