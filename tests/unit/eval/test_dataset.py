"""The dataset format, its errors, and when a hit answers a `relevant` item."""

import json
from pathlib import Path
from typing import Any

import pytest

from rag.core.api import SearchHit
from rag.eval.dataset import (
    DatasetError,
    EvalQuery,
    Relevant,
    fit_to_index,
    load_dataset,
    section_lines,
)


def _hit(**fields: Any) -> SearchHit:
    base: dict[str, Any] = {
        "rank": 1, "chunk_ids": ["c"], "doc_id": "d", "source_id": "repo",
        "path": "docs/TECH_SPEC.md", "doc_type": "markdown", "language": None, "symbol": None,
        "breadcrumbs": ["RAG-System — spec", "4. Components", "4.3 BM25"], "start_line": 10,
        "end_line": 20, "page_start": None, "page_end": None, "score": 0.5, "text": "t",
    }  # fmt: skip
    return SearchHit(**{**base, **fields})


@pytest.mark.parametrize(
    ("item", "hit", "expected"),
    [
        ({"path": "docs/TECH_SPEC.md"}, {}, True),
        ({"path": "docs/OTHER.md"}, {}, False),
        ({"path": "docs/TECH_SPEC.md", "source_id": "repo"}, {}, True),
        ({"path": "docs/TECH_SPEC.md", "source_id": "memory"}, {}, False),
        ({"path": "docs/TECH_SPEC.md", "lines": [20, 30]}, {}, True),  # touches the last line
        ({"path": "docs/TECH_SPEC.md", "lines": [1, 10]}, {}, True),  # touches the first line
        ({"path": "docs/TECH_SPEC.md", "lines": [12, 14]}, {}, True),  # inside
        ({"path": "docs/TECH_SPEC.md", "lines": [1, 30]}, {}, True),  # around
        ({"path": "docs/TECH_SPEC.md", "lines": [21, 30]}, {}, False),
        ({"path": "docs/TECH_SPEC.md", "lines": [1, 9]}, {}, False),
        ({"path": "m.pdf", "page": 5}, {"path": "m.pdf", "page_start": 3, "page_end": 5}, True),
        ({"path": "m.pdf", "page": 3}, {"path": "m.pdf", "page_start": 3, "page_end": 5}, True),
        ({"path": "m.pdf", "page": 6}, {"path": "m.pdf", "page_start": 3, "page_end": 5}, False),
        ({"path": "m.pdf", "page": 2}, {"path": "m.pdf", "page_start": 3, "page_end": 5}, False),
        ({"path": "m.pdf", "page": 3}, {"path": "m.pdf", "page_start": 3, "page_end": None}, True),
        ({"path": "m.pdf", "page": 1}, {"path": "m.pdf"}, False),  # a hit without pages
        (
            {"path": "m.pdf", "lines": [1, 10], "page": 4},
            {"path": "m.pdf", "page_start": 3, "page_end": 3},
            False,  # every condition must hold
        ),
    ],
)
def test_when_a_hit_answers_an_item(
    item: dict[str, Any], hit: dict[str, Any], expected: bool
) -> None:
    assert Relevant.model_validate(item).matches(_hit(**hit)) is expected


def _write(tmp_path: Path, *lines: str) -> Path:
    path = tmp_path / "set.jsonl"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


GOOD = {
    "id": "q1",
    "query": "how are identifiers split",
    "relevant": [{"path": "src/a.py"}, {"path": "docs/b.md", "section": "BM25"}],
    "filters": {"doc_type": ["code"]},
    "tags": ["code", "exact-identifier"],
}


def test_a_dataset_loads(tmp_path: Path) -> None:
    second = {"id": "q2", "query": "pages", "relevant": [{"path": "m.pdf", "page": 2}]}
    queries = load_dataset(_write(tmp_path, json.dumps(GOOD), "", json.dumps(second)))
    assert [q.id for q in queries] == ["q1", "q2"]
    assert queries[0].filters.doc_type == ["code"]
    assert queries[0].relevant[1] == Relevant(path="docs/b.md", section="BM25")
    assert (queries[1].tags, queries[1].filters.doc_type) == ([], None)


@pytest.mark.parametrize(
    ("line", "message"),
    [
        ("{not json", r"set\.jsonl:2: not JSON"),
        (json.dumps({**GOOD, "id": "q2", "relevant": []}), r":2: relevant: List should have"),
        (json.dumps({**GOOD, "id": "q2", "extra": 1}), r":2: extra: Extra inputs"),
        (json.dumps({**GOOD, "id": "q2", "query": ""}), r":2: query: String should have"),
        (
            json.dumps({**GOOD, "id": "q2", "relevant": [{"path": "a", "lines": [9, 3]}]}),
            r":2: relevant\.0: Value error, lines \[9, 3\]: the start is after the end",
        ),
        (
            json.dumps({**GOOD, "id": "q2", "relevant": [{"path": "a", "page": 0}]}),
            r":2: relevant\.0\.page: Input should be greater than or equal to 1",
        ),
        (
            json.dumps({**GOOD, "id": "q2", "filters": {"doc_type": ["video"]}}),
            r":2: filters\.doc_type\.0",
        ),
        (json.dumps(GOOD), r":2: id 'q1' is used twice"),
        ("[1, 2]", r":2: line: Input should be a valid dictionary"),
    ],
)
def test_dataset_errors_name_the_line(tmp_path: Path, line: str, message: str) -> None:
    with pytest.raises(DatasetError, match=message):
        load_dataset(_write(tmp_path, json.dumps(GOOD), line))


def test_an_empty_or_missing_dataset(tmp_path: Path) -> None:
    with pytest.raises(DatasetError, match="no queries"):
        load_dataset(_write(tmp_path, "", "  "))
    with pytest.raises(DatasetError, match="No such file"):
        load_dataset(tmp_path / "absent.jsonl")


def test_lines_and_section_do_not_go_together(tmp_path: Path) -> None:
    item = {"path": "a.md", "lines": [1, 2], "section": "A"}
    with pytest.raises(DatasetError, match=r"relevant\.0: Value error, give lines or section"):
        load_dataset(_write(tmp_path, json.dumps({**GOOD, "relevant": [item]})))


def test_an_unresolved_section_cannot_be_matched() -> None:
    with pytest.raises(ValueError, match="run fit_to_index first"):
        Relevant(path="docs/TECH_SPEC.md", section="4.3 BM25").matches(_hit())


SPEC = """# Spec

Intro.

## 4. Components

### 4.3 BM25

Terms.

```
# not a heading
```

### 4.4 Index

Points.

## 5. Infra

Processes.

Setext
------

Under it.
"""


@pytest.mark.parametrize(
    ("section", "spans"),
    [
        ("4.3 BM25", [(7, 14)]),  # up to the next heading of its level; the fence is no heading
        ("4. Components > 4.3 BM25", [(7, 14)]),
        ("Spec > 4. Components > 4.4 Index", [(15, 18)]),
        ("4. Components", [(5, 18)]),  # with its subsections
        ("5. Infra", [(19, 22)]),  # a setext heading is level 2 too
        ("Setext", [(23, 26)]),  # to the end
        ("Spec", [(1, 26)]),
        ("4.3 BM25 > 4. Components", []),
        ("4.3", []),  # whole headings only
        ("not a heading", []),
    ],
)
def test_section_lines(section: str, spans: list[tuple[int, int]]) -> None:
    assert section_lines(SPEC, section) == spans


def test_a_repeated_heading_gives_several_spans() -> None:
    text = "# A\n\n## Notes\n\nx\n\n# B\n\n## Notes\n\ny\n"
    assert section_lines(text, "Notes") == [(3, 6), (9, 11)]
    assert section_lines(text, "B > Notes") == [(9, 11)]


def _query(*relevant: dict[str, Any]) -> EvalQuery:
    return EvalQuery.model_validate({"id": "q1", "query": "q", "relevant": list(relevant)})


INDEX = [("repo", "docs/spec.md"), ("repo", "src/a.py"), ("memory", "notes.md"),
         ("repo", "notes.md")]  # fmt: skip


def _text(source_id: str, path: str) -> str | None:
    return SPEC if (source_id, path) == ("repo", "docs/spec.md") else "# Notes\n\nx\n"


def test_fit_to_index_turns_sections_into_lines() -> None:
    (query,) = fit_to_index(
        [_query({"path": "docs/spec.md", "section": "4.4 Index"}, {"path": "src/a.py"},
                {"path": "notes.md", "source_id": "memory", "section": "Notes"})],
        INDEX,
        _text,
    )  # fmt: skip
    assert query.relevant == [
        Relevant(path="docs/spec.md", lines=(15, 18)),
        Relevant(path="src/a.py"),
        Relevant(path="notes.md", source_id="memory", lines=(1, 3)),
    ]
    assert query.relevant[0].matches(_hit(path="docs/spec.md", start_line=10, end_line=15))
    assert not query.relevant[0].matches(_hit(path="docs/spec.md", start_line=19, end_line=26))


def test_fit_to_index_lists_every_problem() -> None:
    queries = [
        _query({"path": "src/gone.py"}, {"path": "notes.md", "source_id": "other"}),
        EvalQuery.model_validate({"id": "q2", "query": "q", "relevant": [
            {"path": "notes.md", "section": "Notes"},
            {"path": "docs/spec.md", "section": "9. Gone"},
            {"path": "notes.md", "source_id": "repo"},
        ]}),
    ]  # fmt: skip
    with pytest.raises(DatasetError) as error:
        fit_to_index(queries, INDEX, _text)
    assert str(error.value) == (
        "the dataset does not fit the index (4): q1: src/gone.py is not in the index; "
        "q1: other/notes.md is not in the index; "
        "q2: notes.md is in several sources (memory, repo); give source_id; "
        "q2: docs/spec.md has no sections '9. Gone'"
    )


def test_fit_to_index_refuses_an_ambiguous_section() -> None:
    def text(source_id: str, path: str) -> str:
        return "# A\n\n## Notes\n\n# B\n\n## Notes\n"

    with pytest.raises(DatasetError, match=r"q1: src/a\.py has 2 sections 'Notes'"):
        fit_to_index([_query({"path": "src/a.py", "section": "Notes"})], INDEX, text)


def test_fit_to_index_names_more_than_ten_problems_briefly() -> None:
    query = _query(*({"path": f"gone{i}.py"} for i in range(12)))
    with pytest.raises(
        DatasetError, match=r"\(12\): q1: gone0\.py .*gone9\.py is not in the index; …$"
    ):
        fit_to_index([query], INDEX, _text)
