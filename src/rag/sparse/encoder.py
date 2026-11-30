"""BM25 sparse vectors (TS§6.2): TF weights for documents, 1.0 per query term.

Qdrant applies IDF (`modifier: idf`), so a document weight is only the TF part of BM25:
`tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avgdl))`, where `dl` is the number of terms of
the text. A term's index is `mmh3.hash(term, 0, signed=False)`; terms that collide count as one.

Within `k1 <= 1e100`, `avgdl >= 1e-100` and `dl <= 1e15` no step of the formula can overflow,
so it runs in floats. Outside, the weight is computed exactly (fractions) and rounded once, so
any accepted parameters give the correctly rounded value instead of inf or NaN.
"""

import math
from collections import Counter
from collections.abc import Sequence
from fractions import Fraction

import mmh3

from rag.core.types import DocType, SparseVector
from rag.sparse.tokenizer import Context, terms

_FLOAT_K1 = 1e100  # bounds of the float path (see the module docstring)
_FLOAT_AVGDL = 1e-100
_FLOAT_DL = 1e15


def term_index(term: str) -> int:
    """The u32 index of a term (TS§6.1, step 7)."""
    return mmh3.hash(term, 0, signed=False)


class Bm25Encoder:
    """`SparseEncoder` with explicit `avgdl`, `k1` and `b` (from the manifest and the config)."""

    def __init__(self, *, avgdl: float, k1: float, b: float) -> None:
        # NaN fails every comparison; infinity would make weights NaN (k1) or drop dl (avgdl).
        if not (math.isfinite(avgdl) and avgdl > 0):
            raise ValueError(f"avgdl must be a positive finite number, got {avgdl}")
        if not (math.isfinite(k1) and k1 >= 0):
            raise ValueError(f"k1 must be a finite number of at least 0, got {k1}")
        if not 0 <= b <= 1:
            raise ValueError(f"b must be within 0..1, got {b}")
        self._avgdl = avgdl
        self._k1 = k1
        self._b = b
        self._floats = k1 <= _FLOAT_K1 and avgdl >= _FLOAT_AVGDL

    def count_terms(self, text: str, doc_type: DocType) -> int:
        """Number of terms (with repeats) of `text`: `dl` of TS§6.2; ingest sums it for avgdl."""
        return len(terms(text, _context(doc_type)))

    def encode_documents(
        self, texts: Sequence[str], doc_types: Sequence[DocType]
    ) -> list[SparseVector]:
        """BM25 TF weights per text; `doc_types[i]` (code or prose) belongs to `texts[i]`."""
        if len(texts) != len(doc_types):
            raise ValueError(f"{len(texts)} texts but {len(doc_types)} doc types")
        return [
            self._document(terms(text, _context(doc_type)))
            for text, doc_type in zip(texts, doc_types, strict=True)
        ]

    def encode_query(self, text: str) -> SparseVector:
        """Weight 1.0 per unique query term."""
        indices = sorted({term_index(term) for term in terms(text, "query")})
        return SparseVector(tuple(indices), (1.0,) * len(indices))

    def _document(self, found: Sequence[str]) -> SparseVector:
        counts = Counter(term_index(term) for term in found)
        indices = sorted(counts)
        dl = len(found)
        if self._floats and dl <= _FLOAT_DL:
            k1 = self._k1
            norm = k1 * (1 - self._b + self._b * dl / self._avgdl)
            values = tuple(counts[i] * (k1 + 1) / (counts[i] + norm) for i in indices)
        else:
            k1, b = Fraction(self._k1), Fraction(self._b)
            norm = k1 * (1 - b + b * dl / Fraction(self._avgdl))
            values = tuple(float(counts[i] * (k1 + 1) / (counts[i] + norm)) for i in indices)
        return SparseVector(tuple(indices), values)


def _context(doc_type: DocType) -> Context:
    return "code" if doc_type == "code" else "prose"
