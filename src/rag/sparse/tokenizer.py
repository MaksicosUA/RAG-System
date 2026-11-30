"""BM25 terms that understand identifiers (TS§6.1); the term index is in `encoder.py`.

1. Raw tokens are `\\w+` (Unicode).
2. The parts of a token: it is split at "_", then each ASCII piece at camelCase boundaries
   (`[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\\d+`); a piece with other characters stays whole.
3. More than one part: the lowercased token as it is (the compound term, not stemmed), then
   the stem of each lowercased part that has 2+ characters or is digits.
4. One part: the stem of the lowercased token, if it has 2+ characters or is a number.
5. Stop words go only as whole words (step 4, never parts of an identifier), and only in prose
   and queries. A query of nothing but stop words keeps them.
6. The stemmer is Snowball English (`py-rust-stemmers`).
"""

import re
from functools import lru_cache
from typing import Literal

# A compiled module without type stubs: pyright cannot see the name behind its `import *`.
from py_rust_stemmers import SnowballStemmer  # pyright: ignore[reportAttributeAccessIssue]

from rag.sparse.stopwords import STOP_WORDS

Context = Literal["code", "prose", "query"]

_TOKEN = re.compile(r"\w+")
_CAMEL = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")
_STEMMER = SnowballStemmer("english")


def terms(text: str, context: Context) -> list[str]:
    """The BM25 terms of `text` in order, repeats included (their count is `dl`, TS§6.2)."""
    tokens = _TOKEN.findall(text)
    found = [term for token in tokens for term in _token_terms(token, context != "code")]
    if not found and context == "query":  # only stop words: keep them
        found = [term for token in tokens for term in _token_terms(token, False)]
    return found


@lru_cache(maxsize=1 << 16)
def _token_terms(token: str, drop_stop_words: bool) -> tuple[str, ...]:
    parts = _parts(token)
    lower = token.lower()
    if len(parts) > 1:
        kept = (_stem(part.lower()) for part in parts if len(part) >= 2 or part.isdigit())
        return (lower, *kept)
    if len(parts) == 1 and (len(token) >= 2 or token.isdigit()):
        if drop_stop_words and lower in STOP_WORDS:
            return ()
        return (_stem(lower),)
    return ()


def _parts(token: str) -> list[str]:
    parts: list[str] = []
    for piece in token.split("_"):
        if piece.isascii():
            parts.extend(_CAMEL.findall(piece))
        elif piece:
            parts.append(piece)
    return parts


def _stem(word: str) -> str:
    return _STEMMER.stem_word(word)
