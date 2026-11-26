"""Document → chunks (TS§5.3): tree-sitter for code, headings and paragraphs for prose.

Every chunk is a contiguous range of rows of `Document.text` (TS§3.1), except a part of a
single row that alone is over the token limit; `token_count <= max` for its doc type.
"""

from rag.core.config import ChunkingConfig
from rag.core.protocols import TokenCounter
from rag.core.types import Chunk, Document
from rag.ingest.chunkers.base import ChunkBuilder, Lines, render_header
from rag.ingest.chunkers.code import CodeChunker
from rag.ingest.chunkers.grammars import TREE_SITTER_LANGUAGES, Grammars, grammar_dir
from rag.ingest.chunkers.prose import ProseChunker

__all__ = [
    "TREE_SITTER_LANGUAGES",
    "Chunker",
    "Grammars",
    "grammar_dir",
    "render_header",
]


class Chunker:
    """Splits documents into chunks. Code without a grammar (or `grammars=None`) is windowed."""

    def __init__(
        self, config: ChunkingConfig, tokens: TokenCounter, grammars: Grammars | None = None
    ) -> None:
        self._config = config
        self._tokens = tokens
        self._grammars = grammars

    def chunk(self, doc: Document) -> list[Chunk]:
        config, lines = self._config, Lines(doc.text, self._tokens)
        if doc.doc_type == "code":
            builder = ChunkBuilder(
                doc, lines, self._tokens, config.code_max_tokens, sentences=False
            )
            parser = self._grammars.parser(doc.language) if self._grammars else None
            pieces = CodeChunker(config, lines, builder).pieces(parser, doc.text)
        elif doc.doc_type == "memory":
            builder = ChunkBuilder(
                doc, lines, self._tokens, config.memory_max_tokens, sentences=True
            )
            pieces = ProseChunker(config, lines, builder).memory()
        else:
            builder = ChunkBuilder(
                doc, lines, self._tokens, config.prose_max_tokens, sentences=True
            )
            pieces = ProseChunker(config, lines, builder).prose()
        return builder.build(pieces)
