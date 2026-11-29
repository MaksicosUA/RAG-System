"""BM25 sparse vectors (TS§6.2)."""

import math
import random
from fractions import Fraction

import pytest

import rag.sparse.encoder as encoder_module
from rag.core.protocols import SparseEncoder
from rag.core.types import DocType, SparseVector
from rag.sparse import Bm25Encoder, term_index, terms

DOC_TYPES: list[DocType] = ["code", "markdown", "html", "pdf", "docx", "memory"]


def _weights(vector: SparseVector) -> dict[int, float]:
    return dict(zip(vector.indices, vector.values, strict=True))


def test_the_encoder_is_a_sparse_encoder() -> None:
    _: SparseEncoder = Bm25Encoder(avgdl=10, k1=1.2, b=0.75)


def test_document_weights_follow_the_bm25_formula() -> None:
    # Computed by hand: tf 3, 2, 1; dl = 6, avgdl = 4, k1 = 1.2, b = 0.75
    # norm = 1.2 * (1 - 0.75 + 0.75 * 6 / 4) = 1.65; weight = tf * 2.2 / (tf + 1.65)
    encoder = Bm25Encoder(avgdl=4, k1=1.2, b=0.75)
    (vector,) = encoder.encode_documents(["alpha alpha alpha beta beta gamma"], ["code"])
    assert _weights(vector) == {
        term_index("alpha"): pytest.approx(6.6 / 4.65),
        term_index("beta"): pytest.approx(4.4 / 3.65),
        term_index("gamma"): pytest.approx(2.2 / 2.65),
    }


def test_the_constructor_values_are_the_ones_used() -> None:
    text = ["alpha alpha beta"]
    a = Bm25Encoder(avgdl=3, k1=1.2, b=0.75).encode_documents(text, ["code"])[0]
    longer = Bm25Encoder(avgdl=30, k1=1.2, b=0.75).encode_documents(text, ["code"])[0]
    no_length = Bm25Encoder(avgdl=3, k1=1.2, b=0).encode_documents(text, ["code"])[0]
    linear = Bm25Encoder(avgdl=3, k1=0, b=0.75).encode_documents(text, ["code"])[0]
    half = Bm25Encoder(avgdl=6, k1=1.2, b=0.5).encode_documents(text, ["code"])[0]
    alpha = term_index("alpha")
    # dl = avgdl: norm = k1; a shorter-than-average chunk (avgdl 30) weighs more
    assert _weights(a)[alpha] == pytest.approx(2 * 2.2 / (2 + 1.2))
    assert _weights(longer)[alpha] > _weights(a)[alpha]
    assert _weights(no_length)[alpha] == pytest.approx(2 * 2.2 / (2 + 1.2))
    assert set(_weights(linear).values()) == {1.0}  # k1 = 0: every present term weighs 1
    # dl 3, avgdl 6, b 0.5: norm = 1.2 * (1 - 0.5 + 0.5 * 3 / 6) = 0.9
    assert _weights(half)[alpha] == pytest.approx(2 * 2.2 / (2 + 0.9))


def test_dl_is_the_number_of_terms_of_the_text() -> None:
    encoder = Bm25Encoder(avgdl=5, k1=1.2, b=0.75)
    assert encoder.count_terms("getUserById the", "code") == 6
    assert encoder.count_terms("getUserById the", "markdown") == 5  # "the" goes in prose
    assert encoder.count_terms("", "code") == 0


def test_the_doc_type_decides_on_stop_words() -> None:
    encoder = Bm25Encoder(avgdl=5, k1=1.2, b=0.75)
    code, prose = encoder.encode_documents(["the user", "the user"], ["code", "markdown"])
    assert set(code.indices) == {term_index("the"), term_index("user")}
    assert set(prose.indices) == {term_index("user")}


def test_documents_and_doc_types_must_pair_up() -> None:
    encoder = Bm25Encoder(avgdl=5, k1=1.2, b=0.75)
    with pytest.raises(ValueError, match="2 texts but 1 doc types"):
        encoder.encode_documents(["a", "b"], ["code"])
    assert encoder.encode_documents([], []) == []


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"avgdl": 0, "k1": 1.2, "b": 0.75}, "avgdl"),
        ({"avgdl": -1, "k1": 1.2, "b": 0.75}, "avgdl"),
        ({"avgdl": float("nan"), "k1": 1.2, "b": 0.75}, "avgdl"),
        ({"avgdl": float("inf"), "k1": 1.2, "b": 0.75}, "avgdl"),  # tester, d82a0f9
        ({"avgdl": 5, "k1": -0.1, "b": 0.75}, "k1"),
        ({"avgdl": 5, "k1": float("nan"), "b": 0.75}, "k1"),
        ({"avgdl": 5, "k1": float("inf"), "b": 0.75}, "k1"),  # tester: weights became NaN
        ({"avgdl": 5, "k1": 1.2, "b": 1.5}, "b must"),
        ({"avgdl": 5, "k1": 1.2, "b": -0.1}, "b must"),
        ({"avgdl": 5, "k1": 1.2, "b": float("nan")}, "b must"),
    ],
)
def test_bad_parameters_are_rejected(kwargs: dict[str, float], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        Bm25Encoder(**kwargs)


def test_a_query_weighs_one_per_unique_term() -> None:
    vector = Bm25Encoder(avgdl=5, k1=1.2, b=0.75).encode_query("user user getUserById the")
    expected = {term_index(t) for t in ["user", "getuserbyid", "get", "by", "id"]}
    assert _weights(vector) == dict.fromkeys(expected, 1.0)
    assert Bm25Encoder(avgdl=5, k1=1.2, b=0.75).encode_query("the").indices == (term_index("the"),)


def test_colliding_terms_count_as_one(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(encoder_module, "term_index", lambda term: 7)
    encoder = Bm25Encoder(avgdl=3, k1=1.2, b=0.75)
    (vector,) = encoder.encode_documents(["alpha beta gamma"], ["code"])
    assert _weights(vector) == {7: pytest.approx(3 * 2.2 / (3 + 1.2))}  # tf 3, dl = avgdl
    assert encoder.encode_query("alpha beta").indices == (7,)


def test_the_term_index_is_unsigned_murmur3() -> None:
    assert term_index("user") == 2509520141
    assert all(0 <= term_index(t) <= 2**32 - 1 for t in ["", "a", "дані", "getuserbyid"])


_WORDS = ["getUserById", "user_id", "the", "HTTPServer", "дані", "x1", "Running", "a", "7", "__"]


@pytest.mark.parametrize("seed", range(100))
def test_vectors_are_sorted_unique_and_paired(seed: int) -> None:
    rng = random.Random(seed)
    text = " ".join(rng.choices(_WORDS, k=rng.randint(0, 40)))
    doc_type = rng.choice(DOC_TYPES)
    k1, b = rng.uniform(0, 3), rng.uniform(0, 1)
    encoder = Bm25Encoder(avgdl=rng.uniform(0.5, 50), k1=k1, b=b)
    (document,) = encoder.encode_documents([text], [doc_type])
    query = encoder.encode_query(text)
    for vector in (document, query):
        assert list(vector.indices) == sorted(set(vector.indices))
        assert len(vector.values) == len(vector.indices)
    context = "code" if doc_type == "code" else "prose"
    assert set(document.indices) == {term_index(t) for t in terms(text, context)}
    assert all(0 < v <= k1 + 1 for v in document.values)
    assert set(query.values) <= {1.0}


# --- extreme but accepted parameters (review of 9dfa4ed) --------------------------------


@pytest.mark.parametrize(
    ("k1", "avgdl", "b", "weight"),
    [
        (1e308, 2, 0.75, 2.0),  # tf * (k1 + 1) overflowed: inf
        (0, 1e-308, 1, 1.0),  # 0 * (dl / avgdl = inf): NaN; k1 = 0 weighs every term 1
    ],
)
def test_extreme_parameters_give_the_rounded_exact_weight(
    k1: float, avgdl: float, b: float, weight: float
) -> None:
    (vector,) = Bm25Encoder(avgdl=avgdl, k1=k1, b=b).encode_documents(["alpha alpha"], ["code"])
    assert vector.values == (weight,)


def _exact_weights(text: str, avgdl: float, k1: float, b: float) -> dict[int, float]:
    """The TS§6.2 formula in exact fractions, rounded once."""
    found = terms(text, "code")
    counts: dict[int, int] = {}
    for term in found:
        counts[term_index(term)] = counts.get(term_index(term), 0) + 1
    k, bb = Fraction(k1), Fraction(b)
    norm = k * (1 - bb + bb * len(found) / Fraction(avgdl))
    return {i: float(tf * (k + 1) / (tf + norm)) for i, tf in counts.items()}


def _anywhere(rng: random.Random, low: float, high: float) -> float:
    return 10 ** rng.uniform(low, high)


@pytest.mark.parametrize("seed", range(200))
def test_weights_are_finite_and_match_the_exact_formula(seed: int) -> None:
    rng = random.Random(seed)
    k1 = rng.choice([0.0, _anywhere(rng, -308, 308), _anywhere(rng, -3, 3)])
    avgdl = rng.choice([_anywhere(rng, -307, 308), _anywhere(rng, -2, 4)])
    b = rng.choice([0.0, 1.0, rng.uniform(0, 1)])
    text = " ".join(rng.choices(["alpha", "beta", "gamma", "delta"], k=rng.randint(1, 30)))
    (vector,) = Bm25Encoder(avgdl=avgdl, k1=k1, b=b).encode_documents([text], ["code"])
    exact = _exact_weights(text, avgdl, k1, b)
    assert all(math.isfinite(v) and v >= 0 for v in vector.values)
    assert _weights(vector) == pytest.approx(exact, rel=1e-12, abs=0)
