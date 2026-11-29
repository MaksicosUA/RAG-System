"""Property tests: the invariants of TS§3.1 and TS§5.3 on every fixture and on random documents.

The line invariant holds for every doc type; the only exception is a part of a single row that
is over the limit (`check` in conftest.py verifies both). Seeded, so failures reproduce.
"""

import itertools
import random
from collections.abc import Callable
from pathlib import Path

import pytest
from markdown_it import MarkdownIt

from rag.core.config import ChunkingConfig, SourceConfig
from rag.core.fakes import WhitespaceTokenCounter
from rag.core.types import Chunk, DocType, Document, PageSpan
from rag.ingest.chunkers import TREE_SITTER_LANGUAGES, Chunker, Grammars
from rag.ingest.loaders import load_source

MakeDoc = Callable[..., Document]
CheckChunks = Callable[..., None]
FIXTURES = Path(__file__).parents[2] / "fixtures"
TOKENS = WhitespaceTokenCounter()


def _limit(config: ChunkingConfig, doc: Document) -> int:
    if doc.doc_type == "code":
        return config.code_max_tokens
    return config.memory_max_tokens if doc.doc_type == "memory" else config.prose_max_tokens


def _fixture_documents() -> list[Document]:
    docs: list[Document] = []
    for name, kind in (("repo", "repo"), ("docs", "files"), ("memory", "memory")):
        path = FIXTURES / "corpus" / name
        docs += load_source(
            SourceConfig.model_validate({"id": name, "kind": kind, "path": path})
        ).documents
    code = SourceConfig.model_validate({"id": "code", "kind": "repo", "path": FIXTURES / "code"})
    docs += load_source(code).documents
    return docs


DOCUMENTS = _fixture_documents()
CONFIGS = [
    ChunkingConfig(),
    ChunkingConfig(
        code_target_tokens=10, code_max_tokens=30, code_window_lines=5, code_window_overlap=2,
        prose_target_tokens=8, prose_max_tokens=30, memory_max_tokens=30,
    ),
    ChunkingConfig(
        code_target_tokens=1, code_max_tokens=14, code_window_lines=3, code_window_overlap=1,
        prose_target_tokens=1, prose_max_tokens=14, memory_max_tokens=14,
        prose_overlap_ratio=0.25,
    ),
]  # fmt: skip


def test_the_fixtures_cover_every_doc_type() -> None:
    assert {d.doc_type for d in DOCUMENTS} == {"code", "markdown", "html", "pdf", "docx", "memory"}
    assert any(d.pages for d in DOCUMENTS)


@pytest.mark.parametrize("config", CONFIGS, ids=["default", "small", "tiny"])
@pytest.mark.parametrize("doc", DOCUMENTS, ids=lambda d: f"{d.source_id}/{d.path}")
def test_invariants_on_every_fixture(
    grammars: Grammars, check_chunks: CheckChunks, doc: Document, config: ChunkingConfig
) -> None:
    chunks = Chunker(config, TOKENS, grammars).chunk(doc)
    once = doc.doc_type == "code" and doc.language in TREE_SITTER_LANGUAGES
    check_chunks(doc, chunks, _limit(config, doc), once=once)
    assert chunks == Chunker(config, TOKENS, grammars).chunk(doc)


# --- random documents ------------------------------------------------------------------


def _row(rng: random.Random, words: int) -> str:
    text = " ".join(
        rng.choice(["alpha", "beta", "x=1", "getUser", "дані", "{", "}"]) for _ in range(words)
    )
    return text + rng.choice(["", "", ".", "!", "?"])


def _random_text(rng: random.Random) -> str:
    rows: list[str] = []
    for _ in range(rng.randint(0, 40)):
        kind = rng.random()
        if kind < 0.15:
            rows.append("#" * rng.randint(1, 3) + " " + rng.choice(["Intro", "Usage", "API"]))
        elif kind < 0.25:
            rows += [
                "```",
                *(_row(rng, rng.randint(0, 6)) for _ in range(rng.randint(0, 5))),
                "```",
            ]
        elif kind < 0.3:
            rows.append(_row(rng, rng.randint(40, 120)))  # one long row
        elif kind < 0.45:
            rows.append("")
        elif kind < 0.5:
            rows.append(rng.choice(["def f(x):", "class A:", "    return x", "}", "  ", "\t"]))
        else:
            rows += [_row(rng, rng.randint(1, 12)) for _ in range(rng.randint(1, 5))]
            rows.append("")
    return "\n".join(rows) + rng.choice(["", "\n"])


CASES = list(range(200))


@pytest.mark.parametrize("seed", CASES)
def test_invariants_on_random_documents(
    make_doc: MakeDoc, grammars: Grammars, check_chunks: CheckChunks, seed: int
) -> None:
    rng = random.Random(seed)
    text = _random_text(rng)
    doc_type: DocType = rng.choice(["code", "markdown", "html", "pdf", "docx", "memory"])
    language = rng.choice([*TREE_SITTER_LANGUAGES, "yaml", None]) if doc_type == "code" else None
    rows = len(text.split("\n"))
    pages: list[PageSpan] = []
    if doc_type == "pdf":
        cut = rng.randint(1, rows)
        pages = [PageSpan(1, 1, cut), *([PageSpan(2, cut + 1, rows)] if cut < rows else [])]
    target = rng.randint(1, 40)
    limit = rng.randint(max(target, 25), 90)
    config = ChunkingConfig(
        code_target_tokens=target,
        code_max_tokens=limit,
        code_window_lines=rng.randint(2, 20),
        code_window_overlap=1,
        prose_target_tokens=target,
        prose_max_tokens=limit,
        memory_max_tokens=limit,
        prose_overlap_ratio=rng.choice([0.0, 0.15, 0.3, 0.6, 0.9]),
    )
    doc = make_doc(text, doc_type, language=language, path="r.md", pages=pages)
    chunks = Chunker(config, TOKENS, grammars).chunk(doc)
    once = (doc_type == "code" and language in TREE_SITTER_LANGUAGES) or (
        doc_type != "code" and config.prose_overlap_ratio == 0
    )
    check_chunks(doc, chunks, _limit(config, doc), once=once)
    assert chunks == Chunker(config, TOKENS, grammars).chunk(doc)
    if any(row.strip() for row in text.split("\n")):
        assert chunks
    if doc_type != "code":
        _check_code_blocks(text, chunks, _limit(config, doc))


# The longest header of a random document: File: r.md / Section: a > b > c / Page: 1-2.
_MAX_HEADER = 10


def _check_code_blocks(text: str, chunks: list[Chunk], limit: int) -> None:
    """A fenced block that fits the limit with any header is whole in some chunk (TS§5.3 п.5)."""
    rows = text.split("\n")
    opens = [i for i, row in enumerate(rows) if row == "```"][::2]
    for start in opens:
        end = rows.index("```", start + 1)
        if TOKENS.count("\n".join(rows[start : end + 1])) + _MAX_HEADER > limit:
            continue
        whole = [c for c in chunks if c.text == "\n".join(rows[c.start_line - 1 : c.end_line])]
        assert any(c.start_line <= start + 1 and end + 1 <= c.end_line for c in whole), (
            start + 1,
            end + 1,
        )


# --- Markdown block structure against CommonMark (markdown-it-py) ----------------------

_MD = MarkdownIt("commonmark")
_MD_ROWS = [
    "# H", "## H2", "  # H3", "   ### H4", "```", "  ```", "   ```", "    ```", "~~~", "````",
    "```py", "- ```", "* ```text", "1. ```", "2. ```", "10. ```", "> ```", "> # q", "- item",
    "  - ```", "    - ```", "text", "more text.", "", "", "    code", "  code", "   code",
    "  # literal", "    # deep", "> text", ">", "- # h", "1) ```", "-  ```", "  ~~~", "\t```",
    "<div>", "</div>", "Title", "=====",
]  # fmt: skip


def _commonmark(text: str) -> tuple[set[int], list[tuple[int, int]]]:
    """Rows (0-based) of titled ATX headings and the row spans of code blocks."""
    headings: set[int] = set()
    code: list[tuple[int, int]] = []
    tokens = _MD.parse(text)
    for token, inline in itertools.pairwise([*tokens, None]):
        if token is None or token.map is None:
            continue
        if token.type in ("fence", "code_block"):
            code.append((token.map[0], token.map[1] - 1))
        elif (
            token.type == "heading_open"
            and token.markup.startswith("#")
            and inline is not None
            and inline.content.strip()
        ):
            headings.add(token.map[0])
    return headings, code


@pytest.mark.parametrize("seed", range(300))
def test_markdown_sections_and_code_blocks_match_commonmark(
    make_doc: MakeDoc, check_chunks: CheckChunks, seed: int
) -> None:
    rng = random.Random(seed)
    text = "\n".join(rng.choice(_MD_ROWS) for _ in range(rng.randint(1, 16))) + "\n"
    rows = text.split("\n")
    headings, code = _commonmark(text)
    doc = make_doc(text)
    # One chunk per section: every section starts at a CommonMark heading, and only there.
    config = ChunkingConfig(prose_target_tokens=1)
    chunks = Chunker(config, TOKENS).chunk(doc)
    check_chunks(doc, chunks, config.prose_max_tokens, once=True)
    assert {c.start_line - 1 for c in chunks if c.breadcrumbs} == headings
    # Small chunks: a code block that fits with any header is whole in one chunk.
    small = ChunkingConfig(prose_target_tokens=4, prose_max_tokens=24)
    chunks = Chunker(small, TOKENS).chunk(doc)
    check_chunks(doc, chunks, small.prose_max_tokens)
    for first, last in code:
        filled = [r for r in range(first, last + 1) if rows[r].strip()]
        if not filled or TOKENS.count("\n".join(rows[first : last + 1])) + _MAX_HEADER > 24:
            continue
        whole = [c for c in chunks if c.text == "\n".join(rows[c.start_line - 1 : c.end_line])]
        assert any(c.start_line - 1 <= filled[0] and filled[-1] <= c.end_line - 1 for c in whole)
