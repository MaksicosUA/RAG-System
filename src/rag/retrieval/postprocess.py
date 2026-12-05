"""Post-processing of ranked candidates (TS§9.2): threshold, merging neighbours, a limit per
document, `top_k` and the `max_chars` budget."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from rag.core.api import SearchHit, SearchRequest
from rag.core.config import RetrievalConfig
from rag.core.types import ChunkPayload
from rag.retrieval.format import HIT_SEPARATOR, format_hit, hit_title

# doc_id -> the normalized text of the document (`doc_text`), or None if it is not stored
DocText = Callable[[str], str | None]


@dataclass(frozen=True, slots=True)
class Scored:
    """A candidate with the score it is ranked by: after rerank the fused score (ADR-011),
    else the store's. `rerank` is the reranker's own score, for `min_rerank_score`."""

    payload: ChunkPayload
    score: float
    rerank: float | None = None


@dataclass(slots=True)
class _Group:
    """Neighbouring chunks of one document that become one hit, in `chunk_index` order."""

    members: list[tuple[int, Scored]] = field(default_factory=list[tuple[int, Scored]])
    text: str | None = None  # the rows of a merged group, from `doc_text`

    @property
    def chunks(self) -> list[ChunkPayload]:
        return [s.payload for _, s in self.members]

    @property
    def score(self) -> float:
        return max(s.score for _, s in self.members)

    @property
    def first(self) -> int:
        """Ranking position of the best member: ties between groups keep the ranking order."""
        return min(i for i, s in self.members if s.score == self.score)


def postprocess(
    candidates: Sequence[Scored],
    request: SearchRequest,
    reranked: bool,
    config: RetrievalConfig,
    doc_text: DocText,
) -> tuple[list[SearchHit], bool]:
    """Hits in rank order and whether `max_chars` cut the list. `candidates` are best first.

    Merged neighbours show the rows `start..end` of the stored document text (TS§17 п. 2), so
    overlapping rows appear once and the parts of a long row come back whole. A document
    without stored text is not merged.
    """
    if reranked and config.min_rerank_score > 0:
        candidates = [
            c
            for c in candidates
            if (c.score if c.rerank is None else c.rerank) >= config.min_rerank_score
        ]
    singles = [_Group([(i, c)]) for i, c in enumerate(candidates)]
    groups = _merge(candidates, doc_text) if config.merge_adjacent else singles
    per_doc: dict[str, int] = {}
    kept: list[_Group] = []
    for group in groups:
        doc = group.chunks[0]["doc_id"]
        if per_doc.get(doc, 0) < config.max_chunks_per_doc:
            per_doc[doc] = per_doc.get(doc, 0) + 1
            kept.append(group)
    hits = [_hit(group, rank) for rank, group in enumerate(kept[: request.top_k], start=1)]
    return _budget(hits, request.max_chars)


def _merge(candidates: Sequence[Scored], doc_text: DocText) -> list[_Group]:
    """Runs of consecutive `chunk_index` of one document become one group (score = max)."""
    by_doc: dict[str, list[tuple[int, Scored]]] = {}
    for i, c in enumerate(candidates):
        by_doc.setdefault(c.payload["doc_id"], []).append((i, c))
    groups: list[_Group] = []
    texts: dict[str, list[str] | None] = {}
    for doc, members in by_doc.items():
        members.sort(key=lambda m: m[1].payload["chunk_index"])
        runs: list[_Group] = []
        for member in members:
            index = member[1].payload["chunk_index"]
            if not runs or index != runs[-1].chunks[-1]["chunk_index"] + 1:
                runs.append(_Group())
            runs[-1].members.append(member)
        for run in runs:
            if len(run.members) == 1:
                groups.append(run)
                continue
            if doc not in texts:
                text = doc_text(doc)
                texts[doc] = None if text is None else text.split("\n")
            rows = texts[doc]
            start = run.chunks[0]["start_line"]
            end = max(c["end_line"] for c in run.chunks)
            if rows is None or end > len(rows):  # no stored text to show: do not merge
                groups.extend(_Group([m]) for m in run.members)
                continue
            run.text = "\n".join(rows[start - 1 : end])
            groups.append(run)
    groups.sort(key=lambda g: (-g.score, g.first))
    return groups


def _hit(group: _Group, rank: int) -> SearchHit:
    chunks = group.chunks
    first, last = chunks[0], chunks[-1]
    return SearchHit(
        rank=rank,
        chunk_ids=[c["chunk_id"] for c in chunks],
        doc_id=first["doc_id"],
        source_id=first["source_id"],
        path=first["path"],
        doc_type=first["doc_type"],
        language=first["language"],
        symbol=first["symbol"],
        breadcrumbs=list(first["breadcrumbs"]),
        start_line=first["start_line"],
        end_line=max(c["end_line"] for c in chunks),
        page_start=first["page_start"],  # chunks are in document order
        page_end=last["page_end"],
        score=group.score,
        text=group.text if group.text is not None else first["text"],
    )


def _budget(hits: list[SearchHit], max_chars: int) -> tuple[list[SearchHit], bool]:
    """Hits while their text form (TS§11.2) fits `max_chars`; the first is cut if it alone does
    not fit. Returns the hits and whether anything was left out."""
    kept: list[SearchHit] = []
    used = 0
    for hit in hits:
        size = len(format_hit(hit)) + (len(HIT_SEPARATOR) if kept else 0)
        if used + size <= max_chars:
            kept.append(hit)
            used += size
            continue
        if not kept:
            kept.append(_cut(hit, max_chars))
        return kept, True
    return kept, False


def _cut(hit: SearchHit, max_chars: int) -> SearchHit:
    """The hit with as many whole lines as fit; if not even the first line fits, that line is
    cut by characters, so the hit still shows something. The title is at most `TITLE_MAX`
    characters and `max_chars` at least 500, so there is always room."""
    room = max_chars - len(hit_title(hit)) - 1  # the title and its newline
    rows = hit.text.split("\n")
    kept: list[str] = []
    for row in rows:
        if len("\n".join([*kept, row])) > room:
            break
        kept.append(row)
    if not kept:
        return hit.model_copy(update={"text": rows[0][: max(room, 0)], "end_line": hit.start_line})
    return hit.model_copy(
        update={"text": "\n".join(kept), "end_line": hit.start_line + len(kept) - 1}
    )
