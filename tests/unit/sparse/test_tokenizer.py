"""Code-aware BM25 terms (TS§6.1)."""

import pytest

from rag.sparse import Context, terms
from rag.sparse.stopwords import STOP_WORDS

# TS§6.3: these must pass exactly (order does not matter, repeats do).
TS_VECTORS: list[tuple[str, Context, list[str]]] = [
    ("getUserById", "code", ["getuserbyid", "get", "user", "by", "id"]),
    ("HTTPServerError", "code", ["httpservererror", "http", "server", "error"]),
    ("user_id", "code", ["user_id", "user", "id"]),
    ("Running the tests", "prose", ["run", "test"]),
    ("the", "query", ["the"]),  # only stop words: they come back
]


@pytest.mark.parametrize(("text", "context", "expected"), TS_VECTORS)
def test_the_ts_vectors(text: str, context: Context, expected: list[str]) -> None:
    assert sorted(terms(text, context)) == sorted(expected)


@pytest.mark.parametrize(
    ("token", "expected"),
    [
        # the compound term first, as written (lowercased, not stemmed), then stemmed parts
        ("parse_HTTPResponse", ["parse_httpresponse", "pars", "http", "respons"]),
        ("HTTP2Server", ["http2server", "http", "2", "server"]),
        ("x1", ["x1", "1"]),  # a 1-letter part is dropped, digits are kept
        ("getX", ["getx", "get"]),
        ("XMLHttpRequest", ["xmlhttprequest", "xml", "http", "request"]),
        # one part: the stem of the whole token, underscores included
        ("Users", ["user"]),
        ("__init__", ["__init__"]),
        ("2024", ["2024"]),
        ("7", ["7"]),  # a number of one digit stays
        ("a", []),  # a word of one letter does not
        ("_", []),
        ("__", []),  # no parts at all
        # camelCase is split only in ASCII; other scripts stay whole
        ("дані", ["дані"]),
        ("userДані", ["userдані"]),  # noqa: RUF001 (mixed scripts on purpose)
        ("user_дані", ["user_дані", "user", "дані"]),
    ],
)
def test_identifiers_are_split_into_parts(token: str, expected: list[str]) -> None:
    assert terms(token, "code") == expected


def test_raw_tokens_are_unicode_words_and_repeats_stay() -> None:
    assert terms("user.id(user) -> дані!", "code") == ["user", "id", "user", "дані"]


def test_stop_words_go_only_in_prose_and_queries() -> None:
    assert terms("the user", "code") == ["the", "user"]
    assert terms("the user", "prose") == ["user"]
    assert terms("the user", "query") == ["user"]


def test_stop_words_go_only_as_whole_words() -> None:
    # "the" and "by" are parts of identifiers here, so they stay even in prose
    assert terms("theUser", "prose") == ["theuser", "the", "user"]
    assert terms("getUserById", "prose") == ["getuserbyid", "get", "user", "by", "id"]
    assert terms("The", "prose") == []  # a stop word is matched lowercased


def test_only_a_query_keeps_its_stop_words_when_nothing_else_is_left() -> None:
    assert terms("what is it", "query") == ["what", "is", "it"]
    assert terms("what is it", "prose") == []
    assert terms("", "query") == []
    assert terms("a", "query") == []  # too short either way


def test_the_stop_word_list() -> None:
    # The NLTK english list without its 26 apostrophe entries (a \w+ token has none).
    assert len(STOP_WORDS) == 153
    assert {"the", "doing", "wouldn", "ourselves"} <= STOP_WORDS
    assert all(w == w.lower() and w.isalpha() for w in STOP_WORDS)
