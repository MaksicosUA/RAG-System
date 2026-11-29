"""Shared fixtures of the chunker tests: grammars from the local cache, documents, invariants."""

import re
from collections.abc import Callable, Sequence

import pytest

from rag.core.config import project_root
from rag.core.fakes import WhitespaceTokenCounter
from rag.core.ids import chunk_id, doc_id, sha256_hex
from rag.core.protocols import TokenCounter
from rag.core.types import Chunk, DocType, Document, PageSpan
from rag.ingest.chunkers import TREE_SITTER_LANGUAGES, Grammars, grammar_dir, render_header
from rag.ingest.chunkers.base import SHORT_PATH

GRAMMAR_DIR = grammar_dir(project_root() / "data")


@pytest.fixture(scope="session")
def grammars() -> Grammars:
    """The real grammars; unit tests never download, so they must be fetched beforehand."""
    found = Grammars(GRAMMAR_DIR)
    missing = [lang for lang in TREE_SITTER_LANGUAGES if found.parser(lang) is None]
    if missing:
        pytest.fail(f"tree-sitter grammars {missing} are not in {GRAMMAR_DIR}; run `make tools`")
    return found


@pytest.fixture
def make_doc() -> Callable[..., Document]:
    def make(
        text: str,
        doc_type: DocType = "markdown",
        *,
        language: str | None = None,
        path: str = "doc.md",
        pages: Sequence[PageSpan] = (),
    ) -> Document:
        return Document(
            doc_id=doc_id("s", path),
            source_id="s",
            path=path,
            doc_type=doc_type,
            language=language,
            title=None,
            text=text,
            content_hash=sha256_hex(text),
            mtime=0.0,
            size=len(text.encode()),
            pages=tuple(pages),
        )

    return make


@pytest.fixture
def check_chunks() -> Callable[..., None]:
    return check


class _NewlineRuns:
    """Words and runs of newlines are one token each, like the real tokenizer's "\\n\\n".

    So the planning cost of rows (each tokenized with its own "\\n") is above the exact count
    by one per blank row, which the real tokenizer does as well.
    """

    _TOKEN = re.compile(r"\S+|\n+")

    def count(self, text: str) -> int:
        return len(self._TOKEN.findall(text))

    def truncate(self, text: str, max_tokens: int) -> str:
        matches = list(self._TOKEN.finditer(text))
        if len(matches) <= max_tokens:
            return text
        return text[: matches[max_tokens - 1].end()].rstrip() if max_tokens > 0 else ""


@pytest.fixture
def newline_runs() -> TokenCounter:
    return _NewlineRuns()


def check(
    doc: Document,
    chunks: Sequence[Chunk],
    limit: int,
    tokens: TokenCounter | None = None,
    *,
    once: bool = False,
) -> None:
    """Every invariant of TS§3.1 and TS§5.3 that holds for any document.

    `once`: each non-blank row is in exactly one chunk (tree-sitter path); otherwise in at
    least one (windows and prose overlap).
    """
    tokens = tokens or WhitespaceTokenCounter()
    rows = doc.text.split("\n")
    parts: dict[int, list[Chunk]] = {}
    seen = [0] * len(rows)
    for i, chunk in enumerate(chunks):
        assert chunk.chunk_index == i
        assert chunk.chunk_id == chunk_id(doc.doc_id, i)
        assert chunk.doc_id == doc.doc_id
        full = render_header(
            doc.path, chunk.symbol, chunk.breadcrumbs, chunk.page_start, chunk.page_end
        )
        assert chunk.embed_text.endswith("\n\n" + chunk.text)
        header = chunk.embed_text[: -len(chunk.text) - 2]
        if tokens.count(full + "\n\n") <= limit // 2:
            assert header == full
        else:  # a long header is shortened to half of the limit (base.py)
            assert tokens.count(header + "\n\n") <= limit // 2
            _check_shortened(header, full, doc.path)
        assert chunk.content_hash == sha256_hex(chunk.embed_text)
        assert chunk.token_count == tokens.count(chunk.embed_text) <= limit
        assert 1 <= chunk.start_line <= chunk.end_line <= len(rows)
        full = "\n".join(rows[chunk.start_line - 1 : chunk.end_line])
        if chunk.text == full:
            assert rows[chunk.start_line - 1].strip() and rows[chunk.end_line - 1].strip()
            for row in range(chunk.start_line - 1, chunk.end_line):
                seen[row] += 1
        else:  # the one exception: a part of a single row that is over the limit alone
            assert chunk.start_line == chunk.end_line
            row = rows[chunk.start_line - 1]
            assert chunk.text.strip() == chunk.text and chunk.text in row
            assert tokens.count(header + "\n\n" + row) > limit
            parts.setdefault(chunk.start_line - 1, []).append(chunk)
    for row, pieces in parts.items():
        indexes = [c.chunk_index for c in pieces]
        assert indexes == list(range(indexes[0], indexes[0] + len(indexes)))  # in a row
        assert "".join("".join(c.text.split()) for c in pieces) == "".join(rows[row].split())
        seen[row] += 1
    for older, newer in zip(chunks, chunks[2:], strict=False):
        assert newer.start_line > older.end_line or newer.start_line == newer.end_line, (
            "a chunk repeats rows of the chunk two before it"
        )
    for row, count in enumerate(seen):
        if rows[row].strip():
            assert count == 1 if once else count >= 1, (row + 1, count)


def _check_shortened(header: str, full: str, path: str) -> None:
    """The `File` line keeps the end of the path (or is cut); the other lines are full's."""
    first, *rest = header.split("\n")
    parts = path.split("/")
    paths = [path, *("/".join([SHORT_PATH, *parts[-keep:]]) for keep in range(1, len(parts)))]
    if rest:
        assert first in {f"File: {p}" for p in paths}
        others = full.split("\n")[1:]
        assert [line for line in others if line in rest] == rest
    else:
        assert any(f"File: {p}".startswith(first) for p in paths), header
