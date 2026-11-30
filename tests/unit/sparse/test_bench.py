"""Throughput of the BM25 encoder: 10 000 chunks of about 400 tokens (`-m slow`, not in check)."""

import random
import time

import pytest

from rag.core.types import DocType
from rag.sparse import Bm25Encoder

CODE_WORDS = ["def", "getUserById", "user_id", "return", "self", "HTTPServerError", "x1", "("]
PROSE_WORDS = ["the", "search", "results", "are", "ranked", "by", "Qdrant", "hybrid", "дані"]


@pytest.mark.slow
def test_encoding_ten_thousand_chunks() -> None:
    rng = random.Random(0)
    doc_types: list[DocType] = [rng.choice(["code", "markdown"]) for _ in range(10_000)]
    texts = [
        " ".join(rng.choices(CODE_WORDS if t == "code" else PROSE_WORDS, k=400)) for t in doc_types
    ]
    encoder = Bm25Encoder(avgdl=400, k1=1.2, b=0.75)
    start = time.perf_counter()
    total = sum(encoder.count_terms(text, t) for text, t in zip(texts, doc_types, strict=True))
    counted = time.perf_counter() - start
    vectors = encoder.encode_documents(texts, doc_types)
    encoded = time.perf_counter() - start - counted
    print(f"\n10 000 chunks, {total} terms: count_terms {counted:.2f} s, encode {encoded:.2f} s")
    assert len(vectors) == 10_000
    assert encoded < 60
