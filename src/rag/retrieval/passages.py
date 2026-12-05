"""The passage the reranker scores (TS§9.1): a chunk's `embed_text`, cut to a token budget.

The payload keeps `text`, not `embed_text`, so the header is built again exactly as ingest built
it (`ChunkBuilder.header`: same fields, same limit of the doc type, same shortening rules).
"""

from rag.core.config import ChunkingConfig
from rag.core.ids import sha256_hex
from rag.core.protocols import TokenCounter
from rag.core.types import ChunkPayload, Document
from rag.ingest.chunkers.base import ChunkBuilder, Lines


def chunk_limit(doc_type: str, chunking: ChunkingConfig) -> int:
    """The chunk size limit of a doc type, as the chunker applies it (TS§5.3)."""
    if doc_type == "code":
        return chunking.code_max_tokens
    if doc_type == "memory":
        return chunking.memory_max_tokens
    return chunking.prose_max_tokens


def embed_text(payload: ChunkPayload, tokens: TokenCounter, chunking: ChunkingConfig) -> str:
    """The `embed_text` ingest built for this chunk: header, blank line, text."""
    doc = Document(
        doc_id=payload["doc_id"],
        source_id=payload["source_id"],
        path=payload["path"],
        doc_type=payload["doc_type"],
        language=payload["language"],
        title=payload["title"],
        text="",
        content_hash="",
        mtime=0.0,
        size=0,
    )
    limit = chunk_limit(payload["doc_type"], chunking)
    builder = ChunkBuilder(doc, Lines("", tokens), tokens, limit, sentences=False)
    header = builder.header(
        payload["symbol"], payload["breadcrumbs"], payload["page_start"], payload["page_end"]
    )
    return header + "\n\n" + payload["text"]


def rerank_passage(
    payload: ChunkPayload, tokens: TokenCounter, chunking: ChunkingConfig, max_tokens: int
) -> str:
    """`embed_text` cut by `TokenCounter.truncate` to `max_tokens` (`rerank_passage_tokens`).

    `token_count` is the size of the indexed `embed_text`. When the rebuilt text is that same
    text (its sha256 is `content_hash`), a chunk that fits is not tokenized again. If it is not
    (the chunking limits changed since ingest, so the header came out differently), the
    passage is always cut, so it never goes over the budget.
    """
    text = embed_text(payload, tokens, chunking)
    if payload["token_count"] <= max_tokens and sha256_hex(text) == payload["content_hash"]:
        return text
    return tokens.truncate(text, max_tokens)
