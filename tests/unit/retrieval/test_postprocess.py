"""Post-processing (TS§9.2) and the text form of a hit (TS§11.2)."""

from typing import Any

import pytest

from rag.core.api import SearchHit, SearchRequest
from rag.core.config import RetrievalConfig
from rag.core.ids import chunk_id, doc_id, path_prefixes
from rag.core.types import ChunkPayload, DocType
from rag.retrieval import (
    HIT_SEPARATOR,
    TITLE_MAX,
    Scored,
    format_hit,
    hit_title,
    postprocess,
    reference,
)


def payload(
    path: str = "a.py",
    index: int = 0,
    start: int = 1,
    end: int | None = None,
    text: str = "x",
    doc_type: DocType = "code",
    **fields: Any,
) -> ChunkPayload:
    did = doc_id("s", path)
    base = ChunkPayload(
        chunk_id=chunk_id(did, index), doc_id=did, source_id="s", doc_type=doc_type, path=path,
        path_prefixes=path_prefixes(path), language="python" if doc_type == "code" else None,
        title=None, breadcrumbs=[], symbol=None, start_line=start,
        end_line=end if end is not None else start + text.count("\n"), page_start=None,
        page_end=None, chunk_index=index, text=text, content_hash="h", token_count=10,
        indexed_at="t", index_version=1,
    )  # fmt: skip
    return ChunkPayload(**{**base, **fields})  # type: ignore[typeddict-item]


def run(
    candidates: list[Scored],
    *,
    reranked: bool = True,
    top_k: int = 8,
    max_chars: int = 50000,
    texts: dict[str, str] | None = None,
    **config: Any,
) -> tuple[list[SearchHit], bool]:
    """`texts`: the stored text of documents by path (`doc_text`); by default "x" rows."""
    request = SearchRequest(query="q", top_k=top_k, max_chars=max_chars)
    stored = {doc_id("s", path): text for path, text in (texts or {}).items()}

    def doc_text(did: str) -> str | None:
        return stored.get(did, "\n".join(["x"] * 100)) if texts is None else stored.get(did)

    return postprocess(candidates, request, reranked, RetrievalConfig(**config), doc_text)


def test_the_threshold_applies_only_to_rerank_scores() -> None:
    cands = [Scored(payload("a.py"), 0.9), Scored(payload("b.py"), 0.4)]
    hits, _ = run(cands, min_rerank_score=0.5)
    assert [h.path for h in hits] == ["a.py"]
    hits, _ = run(cands, min_rerank_score=0.5, reranked=False)  # RRF scores are no relevance
    assert [h.path for h in hits] == ["a.py", "b.py"]
    hits, _ = run(cands, min_rerank_score=0.0)
    assert len(hits) == 2
    hits, _ = run([Scored(payload("a.py"), 0.5)], min_rerank_score=0.5)
    assert len(hits) == 1  # the threshold itself passes


def test_neighbours_merge_into_one_hit_without_repeating_lines() -> None:
    c0 = payload(index=0, start=1, text="a\nb\nc", symbol="A", breadcrumbs=["x"])
    c1 = payload(index=1, start=3, text="c\nd\ne", symbol="B")  # line 3 is in both
    c2 = payload(index=2, start=7, text="g\nh")  # line 6, blank, was left out of both
    c4 = payload(index=4, start=12, text="z")
    other = payload("b.py", index=1, start=1, text="other")
    hits, truncated = run(
        [Scored(c1, 0.9), Scored(c4, 0.8), Scored(other, 0.7), Scored(c0, 0.5), Scored(c2, 0.3)],
        texts={"a.py": "a\nb\nc\nd\ne\n\ng\nh\ni\nj\nk\nz", "b.py": "other"},
    )
    assert not truncated
    assert [(h.path, h.chunk_ids, h.score) for h in hits] == [
        ("a.py", [c0["chunk_id"], c1["chunk_id"], c2["chunk_id"]], 0.9),
        ("a.py", [c4["chunk_id"]], 0.8),
        ("b.py", [other["chunk_id"]], 0.7),
    ]
    merged = hits[0]
    assert merged.text == "a\nb\nc\nd\ne\n\ng\nh"
    assert (merged.start_line, merged.end_line) == (1, 8)
    assert len(merged.text.split("\n")) == merged.end_line - merged.start_line + 1
    assert (merged.symbol, merged.breadcrumbs, merged.rank) == ("A", ["x"], 1)  # of the first
    assert [h.rank for h in hits] == [1, 2, 3]


def test_merged_hits_are_ranked_by_their_best_score() -> None:
    a0, a4, a5 = (payload(index=i, start=i * 10 + 1) for i in (0, 4, 5))
    b0 = payload("b.py")
    hits, _ = run([Scored(a0, 0.9), Scored(b0, 0.8), Scored(a5, 0.7), Scored(a4, 0.6)])
    assert [(h.path, len(h.chunk_ids), h.score) for h in hits] == [
        ("a.py", 1, 0.9), ("b.py", 1, 0.8), ("a.py", 2, 0.7),
    ]  # fmt: skip


def test_merging_can_be_switched_off() -> None:
    cands = [Scored(payload(index=0, text="a"), 0.9), Scored(payload(index=1, start=2), 0.8)]
    hits, _ = run(cands, merge_adjacent=False)
    assert [h.chunk_ids for h in hits] == [[c.payload["chunk_id"]] for c in cands]


@pytest.mark.parametrize("parts", [["aaaa", "bbbb"], ["a a", "a a", "a a"]])
def test_parts_of_one_long_row_come_back_as_the_whole_row(parts: list[str]) -> None:
    """Even identical parts (a row of one repeated word): the row is taken from `doc_text`."""
    row = " ".join(parts)
    cands = [Scored(payload(index=i, start=5, end=5, text=t), 0.9) for i, t in enumerate(parts)]
    hits, _ = run(cands, texts={"a.py": "1\n2\n3\n4\n" + row + "\n6"})
    assert (hits[0].text, hits[0].start_line, hits[0].end_line) == (row, 5, 5)
    assert len(hits[0].chunk_ids) == len(parts)


def test_without_stored_text_neighbours_are_not_merged() -> None:
    c0 = payload(index=0, start=1, text="a")
    c1 = payload(index=1, start=2, text="b")
    for texts in ({}, {"a.py": "a"}):  # no text, or a text without line 2
        hits, _ = run([Scored(c0, 0.9), Scored(c1, 0.8)], texts=texts)
        assert [(h.chunk_ids, h.text) for h in hits] == [
            ([c0["chunk_id"]], "a"), ([c1["chunk_id"]], "b"),
        ]  # fmt: skip


def test_a_cut_merged_hit_ends_at_the_last_whole_row_it_shows() -> None:
    row8, row9 = " ".join(["a"] * 225 + ["b"] * 225), "c " * 449 + "c"
    parts = [("a " * 224 + "a", 8), ("b " * 224 + "b", 8), (row9, 9)]
    cands = [
        Scored(payload(index=i, start=n, end=n, text=t), 0.9) for i, (t, n) in enumerate(parts)
    ]
    text = "\n".join(["r"] * 7 + [row8, row9])
    hits, truncated = run(cands, max_chars=1500, texts={"a.py": text})
    assert truncated
    assert (hits[0].start_line, hits[0].end_line, hits[0].text) == (8, 8, row8)
    assert len(format_hit(hits[0])) <= 1500


def test_a_merged_pdf_hit_spans_all_its_pages() -> None:
    p1 = payload("m.pdf", 0, 1, text="one", doc_type="pdf", page_start=1, page_end=1)
    p2 = payload("m.pdf", 1, 2, text="two", doc_type="pdf", page_start=2, page_end=3)
    hits, _ = run([Scored(p2, 0.9), Scored(p1, 0.8)], texts={"m.pdf": "one\ntwo"})
    assert (hits[0].page_start, hits[0].page_end, hits[0].text) == (1, 3, "one\ntwo")


def test_equal_scores_keep_the_ranking_order() -> None:
    cands = [Scored(payload(f"{n}.py"), 0.5) for n in "cab"]
    hits, _ = run(cands)
    assert [h.path for h in hits] == ["c.py", "a.py", "b.py"]
    # A merged hit ranks where its best chunk ranked, not where its first chunk did.
    a0, a1 = payload(index=0, start=1), payload(index=1, start=2)
    hits, _ = run([Scored(a1, 0.5), Scored(payload("b.py"), 0.5), Scored(a0, 0.4)])
    assert [(h.path, len(h.chunk_ids)) for h in hits] == [("a.py", 2), ("b.py", 1)]


def test_each_document_gives_at_most_max_chunks_per_doc_hits() -> None:
    a = [Scored(payload(index=i * 2, start=i * 10 + 1), 0.9 - i / 10) for i in range(4)]
    b = Scored(payload("b.py"), 0.1)
    hits, _ = run([*a, b], max_chunks_per_doc=3)
    assert [(h.path, h.score) for h in hits] == [
        ("a.py", 0.9), ("a.py", 0.8), ("a.py", 0.7), ("b.py", 0.1),
    ]  # fmt: skip


def test_top_k_and_ranks() -> None:
    cands = [Scored(payload(f"{n}.py"), 1 - n / 10) for n in range(5)]
    hits, truncated = run(cands, top_k=3)
    assert [(h.rank, h.path) for h in hits] == [(1, "0.py"), (2, "1.py"), (3, "2.py")]
    assert not truncated  # top_k is not max_chars


def _sizes(cands: list[Scored]) -> list[int]:
    hits, _ = run(cands)
    return [len(format_hit(h)) for h in hits]


def test_hits_are_added_while_their_text_fits_max_chars() -> None:
    cands = [Scored(payload(f"{n}.py", text="y" * 300), 0.9 - n / 10) for n in range(3)]
    first, second, _ = _sizes(cands)
    exact = first + len(HIT_SEPARATOR) + second
    hits, truncated = run(cands, max_chars=exact)
    assert ([h.path for h in hits], truncated) == (["0.py", "1.py"], True)
    hits, truncated = run(cands, max_chars=exact - 1)
    assert ([h.path for h in hits], truncated) == (["0.py"], True)
    hits, truncated = run(cands[:2], max_chars=exact)
    assert ([h.path for h in hits], truncated) == (["0.py", "1.py"], False)


def test_later_hits_are_not_skipped_to_fill_the_budget() -> None:
    big = Scored(payload("big.py", text="y" * 600), 0.9)
    small = Scored(payload("small.py", text="y"), 0.8)
    first = _sizes([big])[0]
    hits, truncated = run([Scored(payload("a.py"), 1.0), big, small], max_chars=first)
    assert ([h.path for h in hits], truncated) == (["a.py"], True)


def test_a_first_hit_over_max_chars_is_cut_at_a_line() -> None:
    text = "\n".join(f"line {i:03d} " + "z" * 90 for i in range(20))  # 100 chars a row
    cand = Scored(payload(start=10, text=text), 0.9)
    hits, truncated = run([cand, Scored(payload("b.py"), 0.5)], max_chars=550)
    assert truncated and len(hits) == 1
    hit = hits[0]
    assert len(format_hit(hit)) <= 550
    rows = hit.text.split("\n")
    assert rows == text.split("\n")[: len(rows)] and 1 <= len(rows) < 20  # whole lines only
    assert len(format_hit(hit)) + 101 > 550  # one more line would not fit
    assert (hit.start_line, hit.end_line) == (10, 10 + len(rows) - 1)


def test_a_single_row_over_max_chars_is_cut_by_characters() -> None:
    hits, truncated = run([Scored(payload(start=4, text="w" * 2000), 0.9)], max_chars=500)
    assert truncated
    assert len(format_hit(hits[0])) == 500
    assert set(hits[0].text) == {"w"} and (hits[0].start_line, hits[0].end_line) == (4, 4)


def _hit(**fields: Any) -> SearchHit:
    base: dict[str, Any] = {
        "rank": 1, "chunk_ids": ["c"], "doc_id": "d", "source_id": "s", "path": "src/a.py",
        "doc_type": "code", "language": "python", "symbol": None, "breadcrumbs": [],
        "start_line": 40, "end_line": 88, "page_start": None, "page_end": None, "score": 0.912,
        "text": "body",
    }  # fmt: skip
    return SearchHit(**{**base, **fields})


@pytest.mark.parametrize(
    ("fields", "title"),
    [
        ({"symbol": "HybridRetriever.search"},
         "[1] src/a.py:L40-88 · code/python · HybridRetriever.search · 0.91"),
        ({"path": "docs/A.md", "doc_type": "markdown", "language": None,
          "breadcrumbs": ["Retrieval", "Fusion"], "rank": 2, "score": 0.84},
         "[2] docs/A.md:L40-88 § Retrieval > Fusion · markdown · 0.84"),
        ({"path": "m/q.pdf", "doc_type": "pdf", "language": None, "page_start": 12,
          "page_end": 13, "breadcrumbs": ["Hybrid Queries"], "rank": 3, "score": 0.77},
         "[3] m/q.pdf p.12-13 § Hybrid Queries · pdf · 0.77"),
        ({"path": "p.html", "doc_type": "html", "language": None}, "[1] p.html · html · 0.91"),
        ({"path": "r.docx", "doc_type": "docx", "language": None, "breadcrumbs": ["Intro"]},
         "[1] r.docx § Intro · docx · 0.91"),
        ({"path": "n.md", "doc_type": "memory", "language": None, "start_line": 3,
          "end_line": 3}, "[1] n.md:L3-3 · memory · 0.91"),
        ({"score": 0.016}, "[1] src/a.py:L40-88 · code/python · 0.02"),
    ],
)  # fmt: skip
def test_the_text_form_of_a_hit(fields: dict[str, Any], title: str) -> None:
    assert HIT_SEPARATOR == "\n---\n"
    hit = _hit(**fields)
    assert format_hit(hit) == title + "\nbody"
    assert reference(hit) == title.split(" · ")[0].split("] ", 1)[1]


def test_a_long_title_is_shortened_and_the_hit_still_fits() -> None:
    path = "part/" * 100 + "a.py"
    crumbs = ["Heading " + "x" * 80, "Sub " + "y" * 80]
    hit = _hit(path=path, symbol="S" * 100, breadcrumbs=crumbs, start_line=1, end_line=2)
    title = hit_title(hit)
    assert len(title) == TITLE_MAX
    assert title.startswith("[1] …") and "/part/a.py:L1-2 · code/python · " in title
    assert "S" * 59 + "…" in title and "Heading" not in title
    assert reference(hit) == f"{path}:L1-2 § " + " > ".join(crumbs)  # the hit keeps them
    short = _hit(path="a.py", breadcrumbs=["H"])
    assert hit_title(short) == "[1] a.py:L40-88 § H · code/python · 0.91"
    cand = Scored(payload(path, text="body " * 200), 0.9)
    hits, truncated = run([cand], max_chars=500)
    assert truncated and len(format_hit(hits[0])) <= 500 and hits[0].text.startswith("body")
