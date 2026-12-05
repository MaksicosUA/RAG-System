"""The text the tools return (TS§11.2), as exact snapshots."""

from typing import Any

from rag.core.api import SearchFilters, SearchHit, SearchResponse
from rag.mcp_server.text import format_chunks, format_response
from rag.mcp_server.tools import (
    DocumentPage,
    JobInfo,
    ServiceInfo,
    SourceInfo,
    SourcesInfo,
    format_document,
    format_sources,
)


def _hit(rank: int, **fields: Any) -> SearchHit:
    base: dict[str, Any] = {
        "rank": rank, "chunk_ids": [f"c{rank}"], "doc_id": "d", "source_id": "s",
        "path": "src/rag/retrieval/hybrid.py", "doc_type": "code", "language": "python",
        "symbol": None, "breadcrumbs": [], "start_line": 40, "end_line": 88, "page_start": None,
        "page_end": None, "score": 0.91, "text": "def search(): ...",
    }  # fmt: skip
    return SearchHit(**{**base, **fields})


def _response(hits: list[SearchHit], **fields: Any) -> SearchResponse:
    base: dict[str, Any] = {
        "query": "q", "mode": "hybrid", "reranked": True, "degraded": [], "index_version": 17,
        "hits": hits, "truncated": False, "took_ms": 212.4,
    }  # fmt: skip
    return SearchResponse(**{**base, **fields})


def test_the_ts_11_2_example() -> None:
    hits = [
        _hit(1, symbol="HybridRetriever.search"),
        _hit(2, path="docs/ARCHITECTURE.md", doc_type="markdown", language=None,
             breadcrumbs=["Retrieval", "Fusion"], start_line=192, end_line=210, score=0.84,
             text="Hybrid search ..."),
        _hit(3, path="manuals/qdrant.pdf", doc_type="pdf", language=None, page_start=12,
             page_end=13, breadcrumbs=["Hybrid Queries"], score=0.77, text="RRF fuses ..."),
        _hit(4, path="site/page.html", doc_type="html", language=None, score=0.5, text="Home"),
    ]  # fmt: skip
    assert format_response(_response(hits), SearchFilters()) == (
        "[1] src/rag/retrieval/hybrid.py:L40-88 · code/python · HybridRetriever.search · 0.91\n"
        "def search(): ...\n"
        "---\n"
        "[2] docs/ARCHITECTURE.md:L192-210 § Retrieval > Fusion · markdown · 0.84\n"
        "Hybrid search ...\n"
        "---\n"
        "[3] manuals/qdrant.pdf p.12-13 § Hybrid Queries · pdf · 0.77\n"
        "RRF fuses ...\n"
        "---\n"
        "[4] site/page.html · html · 0.50\n"
        "Home\n"
        "\n"
        "(mode=hybrid · reranked · index v17 · 212 ms)"
    )


def test_a_degraded_and_truncated_response() -> None:
    response = _response(
        [_hit(1)],
        mode="hybrid",
        reranked=False,
        degraded=["embedder_unavailable", "reranker_unavailable"],
        truncated=True,
        took_ms=8.6,
    )
    assert format_response(response, SearchFilters()).splitlines()[-1] == (
        "(mode=hybrid · index v17 · 9 ms · truncated by max_chars)"
        " ⚠ embedder unavailable — BM25 only"
        " ⚠ reranker unavailable — results not reranked"
    )


def test_no_results_names_the_active_filters() -> None:
    response = _response([], mode="bm25", reranked=False, took_ms=3)
    filters = SearchFilters(doc_type=["code", "pdf"], language=["python"], path_prefix="/src/rag/")
    assert format_response(response, filters) == (
        "No results. Filters: doc_type=code,pdf · language=python · path_prefix=src/rag\n"
        "\n"
        "(mode=bm25 · index v17 · 3 ms)"
    )
    assert format_response(response, SearchFilters(doc_type=[])) == (
        "No results.\n\n(mode=bm25 · index v17 · 3 ms)"
    )


def test_chunks_have_no_scores_and_mark_the_requested_one() -> None:
    hits = [_hit(1, chunk_ids=["a"], text="one"), _hit(2, chunk_ids=["b"], text="two")]
    assert format_chunks(hits, "b") == (
        "[1] src/rag/retrieval/hybrid.py:L40-88 · code/python\none\n"
        "---\n"
        "[2] src/rag/retrieval/hybrid.py:L40-88 · code/python · requested\ntwo"
    )


def test_a_document_page_says_where_to_continue() -> None:
    page = DocumentPage(
        doc_id="d", source_id="repo", path="src/a.py", doc_type="code", start_line=1,
        end_line=2000, total_lines=4500, truncated=True, next_start_line=2001, text="x",
    )  # fmt: skip
    assert format_document(page) == (
        "repo/src/a.py:L1-2000 of 4500 lines\nx\n\n(more lines: continue with start_line=2001)"
    )
    last = page.model_copy(update={"start_line": 4001, "end_line": 4500, "truncated": False,
                                   "next_start_line": None})  # fmt: skip
    assert format_document(last) == "repo/src/a.py:L4001-4500 of 4500 lines\nx"


def test_the_sources_summary() -> None:
    info = SourcesInfo(
        sources=[
            SourceInfo(id="repo", kind="repo", configured=True, documents_ok=10,
                       documents_error=1, chunks=42, last_indexed_at="2026-12-05T10:00:00Z"),
            SourceInfo(id="old", kind=None, configured=False, documents_ok=2,
                       documents_error=0, chunks=3, last_indexed_at=None),
        ],
        index_version=4,
        collection="kb_v1",
        services=[ServiceInfo(name="qdrant", where="127.0.0.1:6333", state="ok"),
                  ServiceInfo(name="redis", where="127.0.0.1:6380", state="unavailable")],
        last_job=JobInfo(job_id="j1", status="partial", started_at="2026-12-05T10:00:00Z",
                         finished_at="2026-12-05T10:00:02Z", stats={"added": 1, "errors": 1,
                         "duration_s": 2.0, "unknown_key": 5}, error=None),
    )  # fmt: skip
    assert format_sources(info) == (
        "index v4 · collection kb_v1\n"
        "sources:\n"
        "  repo (repo): ok 10, error 1, chunks 42, last indexed 2026-12-05T10:00:00Z\n"
        "  old (not in sources.yaml): ok 2, error 0, chunks 3\n"
        "services: qdrant ok · redis unavailable\n"
        "last job: j1 partial, started 2026-12-05T10:00:00Z: added 1, updated 0, deleted 0, "
        "unchanged 0, skipped 0, errors 1, 2 s"
    )
