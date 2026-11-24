import hashlib
import uuid

import pytest

from rag.core.ids import (
    NAMESPACE_RAG,
    canonical_json,
    chunk_id,
    doc_id,
    normalize_path,
    path_prefixes,
    sha256_hex,
)


def test_doc_id_is_sha1_of_source_and_path() -> None:
    expected = hashlib.sha1(b"rag-system:src/rag/core/ids.py").hexdigest()
    assert doc_id("rag-system", "src/rag/core/ids.py") == expected


@pytest.mark.parametrize("variant", ["./src/a.py", "src//a.py", "src/./a.py", "src/a.py/"])
def test_doc_id_normalizes_paths(variant: str) -> None:
    assert doc_id("s", variant) == doc_id("s", "src/a.py")


def test_backslash_is_a_filename_character_not_a_separator() -> None:
    # On Linux `a\b.md` is one file in the root, `a/b.md` is b.md in directory a.
    assert doc_id("s", "a\\b.md") != doc_id("s", "a/b.md")
    assert chunk_id(doc_id("s", "a\\b.md"), 0) != chunk_id(doc_id("s", "a/b.md"), 0)
    assert normalize_path("a\\b.md") == "a\\b.md"
    assert path_prefixes("a\\b.md") == ["a\\b.md"]


def test_doc_id_normalizes_unicode_to_nfc() -> None:
    decomposed = "cafe" + chr(0x301)  # e + combining acute accent
    precomposed = "caf" + chr(0xE9)  # é as one code point
    assert doc_id("s", f"{decomposed}.md") == doc_id("s", f"{precomposed}.md")
    # The canonical form is NFC specifically (TS§4), not just "some normal form".
    assert normalize_path(f"{decomposed}.md") == f"{precomposed}.md"
    assert (
        doc_id("s", f"{decomposed}.md") == hashlib.sha1(f"s:{precomposed}.md".encode()).hexdigest()
    )


@pytest.mark.parametrize("bad", ["/abs/a.py", "../a.py", "src/../../a.py", "", "."])
def test_paths_outside_a_source_are_rejected(bad: str) -> None:
    with pytest.raises(ValueError):
        normalize_path(bad)


def test_doc_id_depends_on_source() -> None:
    assert doc_id("a", "x.md") != doc_id("b", "x.md")


def test_chunk_id_is_a_deterministic_uuid5() -> None:
    d = doc_id("s", "a.py")
    cid = chunk_id(d, 3)
    parsed = uuid.UUID(cid)
    assert parsed.version == 5
    assert cid == str(uuid.uuid5(NAMESPACE_RAG, f"{d}:3"))
    assert chunk_id(d, 3) == cid
    assert len({chunk_id(d, i) for i in range(100)}) == 100


def test_chunk_id_rejects_negative_index() -> None:
    with pytest.raises(ValueError):
        chunk_id("d", -1)


def test_namespace_is_fixed() -> None:
    # Changing it would silently re-key every point in every index.
    assert uuid.uuid5(uuid.NAMESPACE_URL, "rag-system") == NAMESPACE_RAG


def test_path_prefixes_match_ts_8_2() -> None:
    assert path_prefixes("src/rag/retrieval/hybrid.py") == [
        "src",
        "src/rag",
        "src/rag/retrieval",
        "src/rag/retrieval/hybrid.py",
    ]
    assert path_prefixes("README.md") == ["README.md"]


def test_canonical_json_ignores_key_order() -> None:
    a = {"b": 1, "a": {"y": [1, 2], "x": None}}
    b = {"a": {"x": None, "y": [1, 2]}, "b": 1}
    assert canonical_json(a) == canonical_json(b)
    assert canonical_json(a) == b'{"a":{"x":null,"y":[1,2]},"b":1}'


def test_canonical_json_keeps_list_order() -> None:
    assert canonical_json([1, 2]) != canonical_json([2, 1])


def test_sha256_hex_accepts_str_and_bytes() -> None:
    assert sha256_hex("é") == sha256_hex("é".encode()) == hashlib.sha256("é".encode()).hexdigest()
