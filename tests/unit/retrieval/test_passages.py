"""The rerank passage (TS§9.1): `embed_text` rebuilt from the payload, cut to a token budget."""

import pytest

from rag.core.config import ChunkingConfig, project_root
from rag.core.fakes import WhitespaceTokenCounter
from rag.core.ids import doc_id, sha256_hex
from rag.core.types import DocType, Document, PageSpan, chunk_payload
from rag.ingest.chunkers import Chunker, Grammars, grammar_dir, render_header
from rag.retrieval import embed_text, rerank_passage

TOKENS = WhitespaceTokenCounter()
GRAMMARS = Grammars(grammar_dir(project_root() / "data"))


def _doc(path: str, text: str, doc_type: DocType, language: str | None = None,
         pages: tuple[PageSpan, ...] = ()) -> Document:  # fmt: skip
    return Document(doc_id("s", path), "s", path, doc_type, language, "Title", text,
                    sha256_hex(text), 0.0, len(text), pages)  # fmt: skip


DOCS = [
    _doc(
        "my project/very/long/directory/app.py",  # spaces: more header tokens
        "class UserStore:\n    def get(self, key):\n        return self.items[key]\n\n\n"
        "def helper():\n    return 2\n",
        "code",
        "python",
    ),
    _doc(
        "docs/guide.md",
        "# Top level title\n\n## Section one with several words\n\nText of section one.\n\n"
        "### Deeper part\n\nMore text here.\n",
        "markdown",
    ),
    _doc(
        "manuals/m.pdf",
        "page one text\n\npage two text\n",
        "pdf",
        pages=(PageSpan(1, 1, 1), PageSpan(2, 3, 3)),
    ),
    _doc("notes with spaces/2026 notes.md", "## A\n\nmemory a\n\n## B\n\nmemory b\n", "memory"),
]
SMALL = ChunkingConfig(  # small and different per doc type: each limit shapes its headers
    code_max_tokens=8, code_target_tokens=8, prose_max_tokens=14, prose_target_tokens=14,
    memory_max_tokens=10,
)  # fmt: skip


@pytest.mark.parametrize("config", [ChunkingConfig(), SMALL], ids=["default", "tiny limits"])
def test_embed_text_is_rebuilt_exactly_as_ingest_built_it(config: ChunkingConfig) -> None:
    chunker = Chunker(config, TOKENS, GRAMMARS)
    shortened = 0
    for doc in DOCS:
        for chunk in chunker.chunk(doc):
            payload = chunk_payload(doc, chunk, indexed_at="2026-12-04T10:00:00Z", index_version=1)
            assert embed_text(payload, TOKENS, config) == chunk.embed_text
            full = render_header(
                doc.path, chunk.symbol, chunk.breadcrumbs, chunk.page_start, chunk.page_end
            )
            shortened += not chunk.embed_text.startswith(full + "\n\n")
    if config is SMALL:
        assert shortened > 0  # the shortening rules of ADR-004 were exercised


class CountingTokens(WhitespaceTokenCounter):
    def __init__(self) -> None:
        self.truncated = 0

    def truncate(self, text: str, max_tokens: int) -> str:
        self.truncated += 1
        return super().truncate(text, max_tokens)


def test_a_passage_is_cut_only_when_the_chunk_is_over_the_budget() -> None:
    doc = DOCS[1]
    chunk = Chunker(ChunkingConfig(), TOKENS).chunk(doc)[0]
    payload = chunk_payload(doc, chunk, indexed_at="x", index_version=1)
    tokens = CountingTokens()
    full = embed_text(payload, TOKENS, ChunkingConfig())
    assert rerank_passage(payload, tokens, ChunkingConfig(), chunk.token_count) == full
    assert tokens.truncated == 0  # it fits: not tokenized again
    cut = rerank_passage(payload, tokens, ChunkingConfig(), 5)
    assert cut == TOKENS.truncate(full, 5) != full
    assert len(cut.split()) == 5
    assert tokens.truncated == 1


def test_a_passage_stays_within_the_budget_after_the_chunk_limits_changed() -> None:
    """Indexed with a tiny code limit (short header); searched with the default one."""
    doc = _doc("alpha beta gamma delta/a.py", "value = 1", "code", "python")  # 4 path tokens
    small = ChunkingConfig(code_max_tokens=8, code_target_tokens=8)
    (chunk,) = Chunker(small, TOKENS).chunk(doc)
    payload = chunk_payload(doc, chunk, indexed_at="x", index_version=1)
    assert embed_text(payload, TOKENS, ChunkingConfig()) != chunk.embed_text
    assert chunk.embed_text == "File: .../a.py\n\nvalue = 1"  # shortened at index time
    passage = rerank_passage(payload, TOKENS, ChunkingConfig(), chunk.token_count)
    assert TOKENS.count(passage) <= chunk.token_count == 5
