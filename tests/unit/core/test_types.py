import dataclasses
from typing import get_type_hints

import pytest

from rag.core.api import SearchFilters, SearchHit, SearchRequest, SearchResponse
from rag.core.ids import chunk_id, doc_id, sha256_hex
from rag.core.types import (
    Chunk,
    ChunkPayload,
    Document,
    SparseVector,
    StoreQuery,
    chunk_payload,
)

# A§4.4 payload fields plus path_prefixes (TS§8.2).
PAYLOAD_FIELDS = {
    "chunk_id", "doc_id", "source_id", "doc_type", "path", "path_prefixes", "language",
    "title", "breadcrumbs", "symbol", "start_line", "end_line", "page_start", "page_end",
    "chunk_index", "text", "content_hash", "token_count", "indexed_at", "index_version",
}  # fmt: skip


def _doc() -> Document:
    did = doc_id("rag-system", "src/rag/retrieval/hybrid.py")
    return Document(
        doc_id=did,
        source_id="rag-system",
        path="src/rag/retrieval/hybrid.py",
        doc_type="code",
        language="python",
        title="hybrid.py",
        text="line 1\nline 2\nline 3",
        content_hash=sha256_hex(b"raw"),
        mtime=1.0,
        size=3,
    )


def _chunk(doc: Document, index: int = 0) -> Chunk:
    text = "line 2\nline 3"
    embed_text = f"File: {doc.path}\nSymbol: HybridRetriever.search\n\n{text}"
    return Chunk(
        chunk_id=chunk_id(doc.doc_id, index),
        doc_id=doc.doc_id,
        chunk_index=index,
        text=text,
        embed_text=embed_text,
        token_count=6,
        content_hash=sha256_hex(embed_text),
        start_line=2,
        end_line=3,
        page_start=None,
        page_end=None,
        symbol="HybridRetriever.search",
        breadcrumbs=("Retrieval", "Fusion"),
    )


def test_payload_fields_are_exactly_the_contract() -> None:
    assert set(get_type_hints(ChunkPayload)) == PAYLOAD_FIELDS


def test_chunk_payload_fills_every_field_from_doc_and_chunk() -> None:
    doc = _doc()
    chunk = _chunk(doc, 5)
    payload = chunk_payload(doc, chunk, indexed_at="2026-11-24T00:00:00Z", index_version=17)
    assert set(payload) == PAYLOAD_FIELDS
    assert payload["path_prefixes"] == [
        "src", "src/rag", "src/rag/retrieval", "src/rag/retrieval/hybrid.py"
    ]  # fmt: skip
    assert payload["chunk_id"] == chunk.chunk_id
    assert payload["breadcrumbs"] == ["Retrieval", "Fusion"]
    assert payload["content_hash"] == chunk.content_hash
    assert (payload["start_line"], payload["end_line"], payload["chunk_index"]) == (2, 3, 5)
    assert (payload["indexed_at"], payload["index_version"]) == ("2026-11-24T00:00:00Z", 17)


def test_chunk_payload_rejects_a_chunk_of_another_document() -> None:
    other = dataclasses.replace(_doc(), doc_id="other")
    with pytest.raises(ValueError):
        chunk_payload(other, _chunk(_doc()), indexed_at="t", index_version=1)


def test_internal_structures_are_frozen() -> None:
    doc = _doc()
    with pytest.raises(dataclasses.FrozenInstanceError):
        doc.text = "changed"  # type: ignore[misc]


def test_sparse_vector_requires_ascending_unique_indices() -> None:
    SparseVector((1, 5, 9), (0.1, 0.2, 0.3))
    for indices, values in [((5, 1), (1.0, 1.0)), ((1, 1), (1.0, 1.0)), ((1, 2), (1.0,))]:
        with pytest.raises(ValueError):
            SparseVector(indices, values)


def test_sparse_vector_indices_are_u32() -> None:
    SparseVector((0, 2**32 - 1), (1.0, 1.0))
    for bad in [(-1,), (2**32,), (5, 2**32)]:
        with pytest.raises(ValueError, match="u32"):
            SparseVector(bad, tuple(1.0 for _ in bad))


def test_store_query_needs_at_least_one_vector() -> None:
    StoreQuery(dense=None, sparse=SparseVector((1,), (1.0,)), filters=SearchFilters(),
               prefetch_limit=50, limit=50)  # fmt: skip
    with pytest.raises(ValueError):
        StoreQuery(dense=None, sparse=None, filters=SearchFilters(), prefetch_limit=1, limit=1)


def test_search_request_defaults_and_bounds() -> None:
    req = SearchRequest(query="q")
    assert (req.top_k, req.mode, req.rerank, req.max_chars) == (8, "hybrid", True, 12000)
    assert req.filters == SearchFilters()
    for bad in [{"query": ""}, {"query": "q", "top_k": 0}, {"query": "q", "top_k": 51},
                {"query": "q", "max_chars": 499}, {"query": "q", "mode": "fuzzy"},
                {"query": "x" * 2001}]:  # fmt: skip
        with pytest.raises(ValueError):
            SearchRequest.model_validate(bad)


def test_empty_filter_lists_mean_not_set() -> None:
    f = SearchFilters(doc_type=[], source_id=[], language=[])
    assert (f.doc_type, f.source_id, f.language) == (None, None, None)
    assert f == SearchFilters()
    assert SearchFilters(source_id=["a"]).source_id == ["a"]


def test_path_prefix_filter_is_stripped_of_slashes() -> None:
    assert SearchFilters(path_prefix="/src/rag/").path_prefix == "src/rag"
    assert SearchFilters(path_prefix="/").path_prefix is None


def test_search_response_round_trips_through_json() -> None:
    hit = SearchHit(
        rank=1, chunk_ids=["c"], doc_id="d", source_id="s", path="a.py", doc_type="code",
        language="python", symbol=None, breadcrumbs=[], start_line=1, end_line=2,
        page_start=None, page_end=None, score=0.9, text="x",
    )  # fmt: skip
    resp = SearchResponse(query="q", mode="hybrid", reranked=True, degraded=[],
                          index_version=1, hits=[hit], truncated=False)  # fmt: skip
    assert SearchResponse.model_validate_json(resp.model_dump_json()) == resp
    assert (resp.cache_hit, resp.took_ms) == (False, 0.0)
