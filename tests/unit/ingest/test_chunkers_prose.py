"""Prose and memory chunking (TS§5.3). Fixtures `make_doc`, `check_chunks`: conftest.py."""

import itertools
from collections.abc import Callable
from pathlib import Path

import pytest

from rag.core.config import ChunkingConfig, SourceConfig
from rag.core.fakes import WhitespaceTokenCounter
from rag.core.protocols import TokenCounter
from rag.core.types import Chunk, Document, PageSpan
from rag.ingest.chunkers import Chunker
from rag.ingest.chunkers.base import SENTENCE_END
from rag.ingest.loaders import load_file

MakeDoc = Callable[..., Document]
CheckChunks = Callable[..., None]
CORPUS = Path(__file__).parents[2] / "fixtures" / "corpus"
TOKENS = WhitespaceTokenCounter()


def _chunks(doc: Document, **config: int | float) -> list[Chunk]:
    return Chunker(ChunkingConfig.model_validate(config), TOKENS).chunk(doc)


def _words(n: int, tag: str) -> str:
    return " ".join(f"{tag}{i}" for i in range(n))


# --- sections, breadcrumbs, merging -------------------------------------------------------

NESTED = """# Guide

Intro text.

## Install

Run it.

```bash
# not a heading: inside a code block
uv sync
```

### Linux

No sudo.

## Search ##

Hybrid search.
"""


def test_sections_and_breadcrumbs(make_doc: MakeDoc, check_chunks: CheckChunks) -> None:
    doc = make_doc(NESTED)
    chunks = _chunks(doc, prose_target_tokens=1)  # nothing merges
    check_chunks(doc, chunks, ChunkingConfig().prose_max_tokens, once=True)
    assert [(c.start_line, c.breadcrumbs) for c in chunks] == [
        (1, ("Guide",)),
        (5, ("Guide", "Install")),  # the `#` inside the fence does not start a section
        (14, ("Guide", "Install", "Linux")),
        (18, ("Guide", "Search")),  # closing hashes are not part of the title
    ]
    assert chunks[1].text.endswith("```")
    assert chunks[1].embed_text.startswith("File: doc.md\nSection: Guide > Install\n\n## Install")


def test_small_sections_merge_with_shared_breadcrumbs(make_doc: MakeDoc) -> None:
    # Everything fits the target: one chunk, named by what all sections share.
    assert [(c.start_line, c.end_line, c.breadcrumbs) for c in _chunks(make_doc(NESTED))] == [
        (1, 20, ("Guide",))
    ]
    # Siblings under one parent merge; the parent's own short section joins them.
    text = "## A\n\na a a\n\n### A1\n\nb b b\n\n## B\n\nc c c\n\n# C\n\nd d d\n"
    chunks = _chunks(make_doc(text), prose_target_tokens=24)
    assert [(c.start_line, c.end_line, c.breadcrumbs) for c in chunks] == [
        (1, 11, ()),  # ## A, ### A1, ## B: they share no heading
        (13, 15, ("C",)),  # a higher heading (# C) is never merged into ## sections
    ]
    # All four would fit the target (4 x 5 words + "File: doc.md"): only the level stops # C.
    assert TOKENS.count("File: doc.md\n\n" + text) == 22


def test_merging_stops_at_the_target(make_doc: MakeDoc, check_chunks: CheckChunks) -> None:
    text = "".join(f"## S{i}\n\n{_words(8, f's{i}w')}\n\n" for i in range(6))
    doc = make_doc(text)
    chunks = _chunks(doc, prose_target_tokens=22, prose_max_tokens=60)
    check_chunks(doc, chunks, 60, once=True)
    # The target counts the whole chunk: a section is 10 words (heading + 8) and the header
    # "File: doc.md" 2, so two sections are 22 and fit, three (32) do not.
    assert [c.breadcrumbs for c in chunks] == [()] * 3
    assert [c.token_count for c in chunks] == [22, 22, 22]


def test_sections_merge_by_the_exact_count_not_the_row_estimate(
    make_doc: MakeDoc, check_chunks: CheckChunks, newline_runs: TokenCounter
) -> None:
    # Review of T-102: "## Setup" + "### Linux" fit the target together, but the row estimate
    # counts each blank row apart from the "\n\n" around it (here 108 vs exactly 91).
    def section(heading: str, word: str) -> str:
        return heading + "\n\n" + "\n\n".join(f"{word} {word} {word}." for _ in range(10))

    doc = make_doc(section("## Setup", "red") + "\n\n" + section("### Linux", "blue") + "\n")
    config = ChunkingConfig(prose_target_tokens=95)
    lines = len(doc.text.split("\n"))
    assert sum(newline_runs.count(row + "\n") for row in doc.text.split("\n")) == 108
    (chunk,) = Chunker(config, newline_runs).chunk(doc)
    check_chunks(doc, [chunk], config.prose_max_tokens, newline_runs, once=True)
    assert (chunk.start_line, chunk.end_line, chunk.token_count) == (1, lines - 1, 91)
    assert chunk.breadcrumbs == ("Setup",)
    tight = Chunker(ChunkingConfig(prose_target_tokens=90), newline_runs).chunk(doc)
    assert [c.breadcrumbs for c in tight] == [("Setup",), ("Setup", "Linux")]


# --- big sections: paragraphs, sentences, rows, code blocks, overlap -----------------------


def _section(paragraphs: int, words: int) -> str:
    body = "\n\n".join(_words(words, f"p{i}w") + "." for i in range(paragraphs))
    return f"# Big\n\n{body}\n"


def _shared(a: Chunk, b: Chunk) -> range:
    return range(max(a.start_line, b.start_line), min(a.end_line, b.end_line) + 1)


def test_a_big_section_is_cut_at_paragraphs(make_doc: MakeDoc, check_chunks: CheckChunks) -> None:
    doc = make_doc(_section(paragraphs=12, words=10))
    rows = doc.text.split("\n")
    chunks = _chunks(doc, prose_target_tokens=40, prose_max_tokens=80, prose_overlap_ratio=0)
    check_chunks(doc, chunks, 80, once=True)
    assert len(chunks) > 3
    for chunk in chunks:
        assert TOKENS.count(chunk.text) <= 40 + 2  # target, plus the heading in the first
        assert chunk.start_line == 1 or not rows[chunk.start_line - 2].strip()  # a new paragraph
        assert chunk.breadcrumbs == ("Big",)


@pytest.mark.parametrize("ratio", [0.15, 0.1, 0.2])
def test_overlap_is_whole_paragraphs_within_5_to_25_percent(
    make_doc: MakeDoc, check_chunks: CheckChunks, ratio: float
) -> None:
    doc = make_doc(_section(paragraphs=80, words=4))
    rows = doc.text.split("\n")
    chunks = _chunks(doc, prose_target_tokens=50, prose_max_tokens=100, prose_overlap_ratio=ratio)
    check_chunks(doc, chunks, 100)
    overlapped = 0
    for prev, nxt in itertools.pairwise(chunks):
        shared = _shared(prev, nxt)
        assert shared, (prev.start_line, prev.end_line, nxt.start_line)
        overlapped += 1
        assert not rows[shared.start - 2].strip()  # starts at a paragraph
        share = TOKENS.count("\n".join(rows[shared.start - 1 : shared.stop - 1]))
        assert 0.05 <= share / TOKENS.count(prev.text) <= 0.25
    assert overlapped >= 6


def test_overlap_falls_back_to_whole_sentences(
    make_doc: MakeDoc, check_chunks: CheckChunks
) -> None:
    # One long paragraph, one sentence per row: no paragraph start to overlap with.
    body = "\n".join(f"{_words(5, f'r{i}w')}." for i in range(60))
    doc = make_doc(f"# Long\n\n{body}\n")
    rows = doc.text.split("\n")
    chunks = _chunks(doc, prose_target_tokens=50, prose_max_tokens=100)
    check_chunks(doc, chunks, 100)
    for prev, nxt in itertools.pairwise(chunks):
        shared = _shared(prev, nxt)
        assert shared
        assert SENTENCE_END.search(rows[shared.start - 2])  # the row before ends a sentence
        share = TOKENS.count("\n".join(rows[shared.start - 1 : shared.stop - 1]))
        assert 0.05 <= share / TOKENS.count(prev.text) <= 0.25


def test_no_overlap_when_the_ratio_is_zero(make_doc: MakeDoc, check_chunks: CheckChunks) -> None:
    doc = make_doc(_section(paragraphs=30, words=4))
    chunks = _chunks(doc, prose_target_tokens=50, prose_max_tokens=100, prose_overlap_ratio=0)
    check_chunks(doc, chunks, 100, once=True)


def test_a_paragraph_over_the_limit_is_cut_after_sentence_ends(
    make_doc: MakeDoc, check_chunks: CheckChunks
) -> None:
    # Rows wrap in the middle of sentences.
    rows = []
    for i in range(45):  # a sentence ends every fourth row, the target falls between
        rows.append(_words(6, f"r{i}w") + ("." if i % 4 == 3 else ""))
    doc = make_doc("\n".join(rows) + "\n")
    chunks = _chunks(doc, prose_target_tokens=40, prose_max_tokens=60, prose_overlap_ratio=0)
    check_chunks(doc, chunks, 60, once=True)
    assert len(chunks) > 2
    assert all(c.text.endswith(".") for c in chunks[:-1])  # the last row ends no sentence


def test_a_row_over_the_limit_is_cut_into_sentences(
    make_doc: MakeDoc, check_chunks: CheckChunks
) -> None:
    # A PDF paragraph on one (indented) row.
    row = "    " + " ".join(f"{_words(9, f's{i}w')}." for i in range(30))
    doc = make_doc(f"# One row\n\n{row}\n")
    chunks = _chunks(doc, prose_target_tokens=50, prose_max_tokens=100)
    check_chunks(doc, chunks, 100)
    parts = [c for c in chunks if c.start_line == c.end_line == 3]
    assert len(parts) > 2
    assert all(p.text.endswith(".") for p in parts)  # cut between sentences


def test_a_code_block_within_the_limit_is_not_cut(
    make_doc: MakeDoc, check_chunks: CheckChunks
) -> None:
    fence = "```python\n" + "\n\n".join(f"x{i} = {i}" for i in range(20)) + "\n```"
    text = f"# Code\n\n{_words(30, 'a')}\n\n{fence}\n\n{_words(30, 'b')}\n"
    doc = make_doc(text)
    chunks = _chunks(doc, prose_target_tokens=30, prose_max_tokens=70, prose_overlap_ratio=0)
    check_chunks(doc, chunks, 70, once=True)
    holding = [c for c in chunks if "x0 = 0" in c.text]
    assert len(holding) == 1 and "x19 = 19\n```" in holding[0].text
    assert holding[0].text.count("```") == 2


# CommonMark: a closing fence is indented up to 3 spaces (a tab is 4), uses the opening
# character, is at least as long and has nothing after it but spaces.
@pytest.mark.parametrize(
    ("closing", "closes"),
    [
        ("```", True),
        ("   ```", True),
        ("```  ", True),
        ("````", True),
        ("    ```", False),
        ("\t```", False),
        ("``", False),
        ("~~~", False),
        ("``` x", False),
    ],
)
def test_what_closes_a_code_block(
    make_doc: MakeDoc, check_chunks: CheckChunks, closing: str, closes: bool
) -> None:
    # If row 5 closes the block, "# inside" is a heading and row 8 opens a block to the end.
    doc = make_doc(f"# A\n\n```\nvalue\n{closing}\n# inside\nmore\n```\n\n# B\n\ntext\n")
    chunks = _chunks(doc, prose_target_tokens=1)  # nothing merges
    check_chunks(doc, chunks, ChunkingConfig().prose_max_tokens, once=True)
    expected = [("A",), ("inside",)] if closes else [("A",), ("B",)]
    assert [c.breadcrumbs for c in chunks] == expected


@pytest.mark.parametrize("marker", ["- ", "1. "])
def test_a_code_block_in_a_list_item_is_whole(
    make_doc: MakeDoc, check_chunks: CheckChunks, marker: str
) -> None:
    # Review of T-102: the block after a list marker was cut and "# literal" became a section.
    pad = " " * len(marker)
    doc = make_doc(
        f"## Example\n\n{marker}```text\n{pad}# literal\n{pad}value\n{pad}```\n\n# Next\ntext\n"
    )
    chunks = _chunks(doc)
    check_chunks(doc, chunks, ChunkingConfig().prose_max_tokens, once=True)
    assert [(c.start_line, c.end_line, c.breadcrumbs) for c in chunks] == [
        (1, 6, ("Example",)),
        (8, 9, ("Next",)),
    ]


# Block structure is CommonMark's: list items and quotes hold code blocks and headings,
# HTML blocks and indented code hold neither, only ATX headings start sections.
@pytest.mark.parametrize(
    ("text", "sections"),
    [
        ("- ```\n  code\n# real\ntext\n", [(), ("real",)]),  # the item ends the block
        ("- item\n  ```\n## H2\n", [(), ("H2",)]),  # a block opened inside the item
        ("> ```\n> # q\n> ```\n> # Quoted\n", [(), ("Quoted",)]),  # a heading in a quote
        ("<div>\n# x\n</div>\n\n# y\n", [(), ("y",)]),  # an HTML block
        ("# A\n\n    # not a heading\n    ```\n\ntext\n", [("A",)]),  # indented code
        ("Title\n=====\n\n# B\n", [(), ("B",)]),  # a setext heading is not a section
        ("# A\n\n#\n\ntext\n", [("A",)]),  # an empty heading is not a section
        ("# A\n\ntext\n2. ```\n   # x\n   ```\n", [("A",), ("x",)]),  # "2." cannot interrupt
        ("# A\n\ntext\n1. ```\n   # x\n   ```\n", [("A",)]),  # "1." can
    ],
)
def test_block_structure_follows_commonmark(
    make_doc: MakeDoc, check_chunks: CheckChunks, text: str, sections: list[tuple[str, ...]]
) -> None:
    doc = make_doc(text)
    chunks = _chunks(doc, prose_target_tokens=1)  # nothing merges: one chunk per section
    check_chunks(doc, chunks, ChunkingConfig().prose_max_tokens, once=True)
    assert [c.breadcrumbs for c in chunks] == sections


def test_an_indented_code_block_is_not_cut(make_doc: MakeDoc, check_chunks: CheckChunks) -> None:
    code = "\n\n".join(f"    x{i} = {i}" for i in range(20))
    doc = make_doc(f"# Code\n\n{_words(30, 'a')}\n\n{code}\n\n{_words(30, 'b')}\n")
    chunks = _chunks(doc, prose_target_tokens=30, prose_max_tokens=70, prose_overlap_ratio=0)
    check_chunks(doc, chunks, 70, once=True)
    assert [c for c in chunks if "x0 = 0" in c.text] == [c for c in chunks if "x19 = 19" in c.text]


def test_a_shorter_fence_does_not_close_a_longer_one(make_doc: MakeDoc) -> None:
    doc = make_doc("# A\n\n````md\n```\n# inside\n```\n````\n\n# B\n\ntext\n")
    chunks = _chunks(doc, prose_target_tokens=1)
    assert [(c.start_line, c.end_line, c.breadcrumbs) for c in chunks] == [
        (1, 7, ("A",)),
        (9, 11, ("B",)),
    ]


@pytest.mark.parametrize(("opening", "opens"), [("```py`x", False), ("~~~py`x", True)])
def test_a_backtick_in_the_info_string_is_not_a_fence(
    make_doc: MakeDoc, opening: str, opens: bool
) -> None:
    doc = make_doc(f"# A\n\n{opening}\n# B\n\ntext\n")
    chunks = _chunks(doc, prose_target_tokens=1)
    assert [c.breadcrumbs for c in chunks] == ([("A",)] if opens else [("A",), ("B",)])


def test_an_indented_fence_inside_a_code_block_is_code(
    make_doc: MakeDoc, check_chunks: CheckChunks
) -> None:
    # Review of T-102: "    ```" closed the block, so "# literal" became a section.
    text = "## Example\n\n```text\nvalue\n    ```\n# literal\nmore\n```\n\n# Next\ntext\n"
    doc = make_doc(text)
    chunks = _chunks(doc)
    check_chunks(doc, chunks, ChunkingConfig().prose_max_tokens, once=True)
    assert [(c.start_line, c.end_line, c.breadcrumbs) for c in chunks] == [
        (1, 8, ("Example",)),
        (10, 11, ("Next",)),
    ]


@pytest.mark.parametrize("ratio", [0, 0.15])
def test_a_heading_goes_alone_when_only_its_code_block_fits(
    make_doc: MakeDoc, check_chunks: CheckChunks, ratio: float
) -> None:
    # Review of T-102: the block with the header is exactly the limit (94 + 2 fence rows +
    # 4 header words = 100); with "# A" it is 102, so the heading is a chunk of its own.
    fence = "```\n" + _words(94, "x") + "\n```"
    doc = make_doc(f"# A\n\n{fence}\n")
    chunks = _chunks(doc, prose_target_tokens=50, prose_max_tokens=100, prose_overlap_ratio=ratio)
    check_chunks(doc, chunks, 100, once=True)
    assert [(c.start_line, c.end_line, c.text) for c in chunks] == [(1, 1, "# A"), (3, 5, fence)]
    assert chunks[1].token_count == 100


def test_a_heading_stays_with_its_code_block_when_both_fit(
    make_doc: MakeDoc, check_chunks: CheckChunks
) -> None:
    # The section is over the limit (the paragraph below), the heading and the block are not.
    fence = "```\n" + _words(90, "x") + "\n```"
    doc = make_doc(f"# A\n\n{fence}\n\n{_words(60, 'p')}\n")
    chunks = _chunks(doc, prose_target_tokens=50, prose_max_tokens=100, prose_overlap_ratio=0)
    check_chunks(doc, chunks, 100, once=True)
    assert [(c.start_line, c.end_line) for c in chunks] == [(1, 5), (7, 7)]


# --- pdf pages --------------------------------------------------------------------------


def test_pdf_chunks_carry_their_pages(make_doc: MakeDoc, check_chunks: CheckChunks) -> None:
    pages = [_section(3, 10).replace("Big", f"Page {n}") for n in (1, 2, 3)]
    text = "\n\n".join(p.rstrip("\n") for p in pages)
    spans, row = [], 1
    for n, page in enumerate(pages, start=1):
        size = len(page.rstrip("\n").split("\n"))
        spans.append(PageSpan(n, row, row + size - 1))
        row += size + 1  # pages are joined with a blank row
    doc = make_doc(text, "pdf", path="m.pdf", pages=spans)
    chunks = _chunks(doc, prose_target_tokens=40, prose_max_tokens=80)
    check_chunks(doc, chunks, 80)
    for chunk in chunks:
        covering = [
            s.page
            for s in spans
            if s.start_line <= chunk.end_line and s.end_line >= chunk.start_line
        ]
        assert (chunk.page_start, chunk.page_end) == (min(covering), max(covering))
        assert f"\nPage: {chunk.page_start}-{chunk.page_end}\n\n" in chunk.embed_text
    merged = _chunks(doc)  # default target: all three pages in one chunk
    assert [(c.page_start, c.page_end) for c in merged] == [(1, 3)]


def test_the_pdf_fixture(check_chunks: CheckChunks) -> None:
    source = SourceConfig.model_validate({"id": "d", "kind": "files", "path": CORPUS / "docs"})
    doc = load_file(CORPUS / "docs" / "manual.pdf", source)
    chunks = _chunks(doc, prose_target_tokens=5, prose_max_tokens=100)
    check_chunks(doc, chunks, 100, once=True)
    assert [(c.page_start, c.page_end, c.breadcrumbs) for c in chunks] == [
        (1, 1, ("Qdrant Manual",)),
        (2, 2, ("Hybrid Queries",)),
    ]


# --- memory -----------------------------------------------------------------------------


def test_memory_one_section_per_chunk(check_chunks: CheckChunks) -> None:
    source = SourceConfig.model_validate({"id": "m", "kind": "memory", "path": CORPUS / "memory"})
    doc = load_file(CORPUS / "memory" / "2026-11-24-note.md", source)
    chunks = _chunks(doc)
    check_chunks(doc, chunks, ChunkingConfig().memory_max_tokens, once=True)
    # Frontmatter rows are blank; the title-only part joins the first `##` section.
    assert [(c.start_line, c.end_line, c.breadcrumbs) for c in chunks] == [
        (6, 10, ("Session note", "Done")),
        (12, 14, ("Session note", "Next")),
    ]


def test_memory_sections_do_not_merge_and_deeper_headings_do_not_split(
    make_doc: MakeDoc,
) -> None:
    text = "intro line\n\n## A\n\na\n\n### A1\n\nb\n\n## B\n\nc\n"
    chunks = _chunks(make_doc(text, "memory", path="m.md"))
    assert [(c.start_line, c.end_line, c.breadcrumbs) for c in chunks] == [
        (1, 1, ()),  # the part before the first `##` has text: a chunk of its own
        (3, 9, ("A",)),
        (11, 13, ("B",)),
    ]


def test_memory_without_sections_is_one_chunk(make_doc: MakeDoc) -> None:
    text = "# Title\n\nfirst\n\n# Other\n\nsecond\n"
    chunks = _chunks(make_doc(text, "memory", path="m.md"))
    assert [(c.start_line, c.end_line) for c in chunks] == [(1, 7)]


def test_a_memory_section_over_its_limit_follows_the_prose_rules(
    make_doc: MakeDoc, check_chunks: CheckChunks
) -> None:
    body = "\n\n".join(_words(10, f"p{i}w") + "." for i in range(20))
    doc = make_doc(f"## Log\n\n{body}\n\n## Small\n\nok\n", "memory", path="m.md")
    chunks = _chunks(doc, memory_max_tokens=60, prose_target_tokens=500)
    check_chunks(doc, chunks, 60)
    log = [c for c in chunks if c.breadcrumbs == ("Log",)]
    assert len(log) > 3  # cut at paragraphs to min(prose target, memory limit)
    assert chunks[-1].breadcrumbs == ("Small",)


# --- header -----------------------------------------------------------------------------


def test_embed_header_snapshot(make_doc: MakeDoc) -> None:
    doc = make_doc("# A\n\n## B\n\ntext\n", "pdf", path="docs/m.pdf", pages=[PageSpan(4, 1, 5)])
    (chunk,) = _chunks(doc)
    assert chunk.embed_text == ("File: docs/m.pdf\nSection: A\nPage: 4-4\n\n# A\n\n## B\n\ntext")
    plain = _chunks(make_doc("just text\n", path="notes.txt"))[0]
    assert plain.embed_text == "File: notes.txt\n\njust text"


def test_an_overlap_over_25_percent_is_left_out(
    make_doc: MakeDoc, check_chunks: CheckChunks
) -> None:
    # Two 20-word paragraphs per chunk: a whole paragraph would be 50%, and a paragraph on
    # one row has no sentence start inside it, so there is no overlap.
    doc = make_doc(_section(paragraphs=12, words=20))
    chunks = _chunks(doc, prose_target_tokens=40, prose_max_tokens=100)
    check_chunks(doc, chunks, 100, once=True)
    assert len(chunks) > 3


def test_overlap_prefers_whole_paragraphs_to_sentences(
    make_doc: MakeDoc, check_chunks: CheckChunks
) -> None:
    # Paragraphs of three one-sentence rows: sentence starts exist inside every paragraph.
    paragraphs = ["\n".join(f"{_words(3, f'p{i}r{j}w')}." for j in range(3)) for i in range(40)]
    doc = make_doc("# Big\n\n" + "\n\n".join(paragraphs) + "\n")
    rows = doc.text.split("\n")
    chunks = _chunks(doc, prose_target_tokens=70, prose_max_tokens=100)
    check_chunks(doc, chunks, 100)
    pairs = list(itertools.pairwise(chunks))
    assert len(pairs) > 3
    for prev, nxt in pairs:
        shared = _shared(prev, nxt)
        assert shared and not rows[shared.start - 2].strip()  # a paragraph start
