"""The golden dataset (`eval/datasets/*.jsonl`): a query per line, with what answers it.

```json
{"id": "q001", "query": "how are identifiers split for BM25",
 "relevant": [{"path": "src/rag/sparse/tokenizer.py"},
              {"path": "docs/TECH_SPEC.md", "section": "6.1 Токенізація"}],
 "filters": {}, "tags": ["code", "exact-identifier"]}
```

A hit answers a `relevant` item when the paths are equal (and the source, if the item names one)
and every condition the item sets holds:
- `lines` [start, end]: the hit's lines overlap them;
- `page`: the page is within the hit's pages;
- `section`: a heading path, `A > B` (its last headings are enough), turned into the lines the
  section spans in the indexed text before the run (`fit_to_index`), then matched as `lines`.
  Breadcrumbs would not do: a chunk that merges small sections (ADR-003) names only their
  parent, and the lines follow the document when it changes.
"""

import json
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Annotated

from markdown_it import MarkdownIt
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from rag.core.api import SearchFilters, SearchHit

SECTION_SEPARATOR = " > "
_MARKDOWN = MarkdownIt("commonmark")


class DatasetError(ValueError):
    """The dataset file cannot be read, or it does not fit the index it is run against."""


class Relevant(BaseModel):
    """What answers a query: a document, maybe narrowed to lines, a page or a section."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    path: Annotated[str, Field(min_length=1)]
    source_id: str | None = None
    lines: tuple[Annotated[int, Field(ge=1)], Annotated[int, Field(ge=1)]] | None = None
    page: Annotated[int, Field(ge=1)] | None = None
    section: Annotated[str, Field(min_length=1)] | None = None

    @model_validator(mode="after")
    def _check(self) -> "Relevant":
        if self.lines is not None and self.lines[0] > self.lines[1]:
            raise ValueError(f"lines {list(self.lines)}: the start is after the end")
        if self.lines is not None and self.section is not None:
            raise ValueError("give lines or section, not both")
        return self

    def matches(self, hit: SearchHit) -> bool:
        """Whether `hit` shows this passage (see the module docstring)."""
        if self.section is not None:
            raise ValueError(f"section {self.section!r} of {self.path}: run fit_to_index first")
        if hit.path != self.path or (self.source_id and hit.source_id != self.source_id):
            return False
        if self.lines is not None and not (
            hit.start_line <= self.lines[1] and self.lines[0] <= hit.end_line
        ):
            return False
        if self.page is not None:
            if hit.page_start is None:
                return False
            if not hit.page_start <= self.page <= (hit.page_end or hit.page_start):
                return False
        return True


class EvalQuery(BaseModel):
    """One line of the dataset."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: Annotated[str, Field(min_length=1)]
    query: Annotated[str, Field(min_length=1, max_length=2000)]
    relevant: Annotated[list[Relevant], Field(min_length=1)]
    filters: SearchFilters = SearchFilters()
    tags: list[str] = []


def load_dataset(path: Path) -> list[EvalQuery]:
    """Read and validate a `.jsonl` dataset; errors name the line. Blank lines are skipped."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise DatasetError(f"{path}: {exc.strerror or exc}") from None
    queries: list[EvalQuery] = []
    seen: set[str] = set()
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            query = EvalQuery.model_validate(json.loads(line))
        except json.JSONDecodeError as exc:
            raise DatasetError(f"{path}:{number}: not JSON: {exc.msg}") from None
        except ValidationError as exc:
            problems = "; ".join(
                f"{'.'.join(map(str, e['loc'])) or 'line'}: {e['msg']}" for e in exc.errors()
            )
            raise DatasetError(f"{path}:{number}: {problems}") from None
        if query.id in seen:
            raise DatasetError(f"{path}:{number}: id {query.id!r} is used twice")
        seen.add(query.id)
        queries.append(query)
    if not queries:
        raise DatasetError(f"{path}: no queries")
    return queries


def section_lines(text: str, section: str) -> list[tuple[int, int]]:
    """Lines (1-based, inclusive) of every section whose heading path ends with `section`.

    A section runs from its heading to the line before the next heading of the same or a
    higher level. Headings are found by CommonMark, so `#` lines in code blocks do not count.
    """
    parts = [p.strip() for p in section.split(SECTION_SEPARATOR)]
    total = len(text.splitlines())
    headings: list[tuple[int, str, int]] = []  # level, title, first line
    tokens = _MARKDOWN.parse(text)
    for i, token in enumerate(tokens):
        if token.type == "heading_open" and token.map is not None:
            headings.append((int(token.tag[1]), tokens[i + 1].content.strip(), token.map[0] + 1))
    found: list[tuple[int, int]] = []
    path: list[tuple[int, str]] = []
    for i, (level, title, start) in enumerate(headings):
        while path and path[-1][0] >= level:
            path.pop()
        path.append((level, title))
        if [t for _, t in path[-len(parts) :]] == parts:
            later = (s for lv, _, s in headings[i + 1 :] if lv <= level)
            found.append((start, next(later, total + 1) - 1))
    return found


def fit_to_index(
    queries: Sequence[EvalQuery],
    documents: Iterable[tuple[str, str]],
    text: Callable[[str, str], str | None],
) -> list[EvalQuery]:
    """Check the dataset against an index; return it with sections turned into lines.

    `documents` are the indexed (source id, path) pairs; `text(source_id, path)` is a
    document's stored text. Every problem is listed in one `DatasetError`: a relevant document
    that is not indexed could never be found, and a section that is gone could never match.
    """
    indexed = set(documents)
    problems: list[str] = []
    fitted: list[EvalQuery] = []
    for query in queries:
        items: list[Relevant] = []
        for item in query.relevant:
            where = f"{item.source_id}/{item.path}" if item.source_id else item.path
            sources = sorted(s for s, p in indexed if p == item.path)
            if item.source_id:
                sources = [s for s in sources if s == item.source_id]
            if not sources:
                problems.append(f"{query.id}: {where} is not in the index")
            elif item.section is not None:
                if len(sources) > 1:
                    problems.append(
                        f"{query.id}: {where} is in several sources ({', '.join(sources)}); "
                        "give source_id"
                    )
                    continue
                spans = section_lines(text(sources[0], item.path) or "", item.section)
                if len(spans) != 1:
                    problems.append(
                        f"{query.id}: {where} has {len(spans) or 'no'} sections {item.section!r}"
                    )
                    continue
                items.append(item.model_copy(update={"section": None, "lines": spans[0]}))
                continue
            items.append(item)
        fitted.append(query.model_copy(update={"relevant": items}))
    if problems:
        shown = "; ".join(problems[:10]) + ("; …" if len(problems) > 10 else "")
        raise DatasetError(f"the dataset does not fit the index ({len(problems)}): {shown}")
    return fitted
