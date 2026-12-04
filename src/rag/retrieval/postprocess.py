"""Post-processing of ranked candidates (TS§9.2): threshold, merging neighbours, a limit per
document, `top_k` and the `max_chars` budget."""

from collections.abc import Sequence
from dataclasses import dataclass, field

from rag.core.api import SearchHit, SearchRequest
from rag.core.config import RetrievalConfig
from rag.core.types import ChunkPayload
from rag.retrieval.format import HIT_SEPARATOR, format_hit, hit_title


@dataclass(frozen=True, slots=True)
class Scored:
    """A candidate with the score it is ranked by (rerank score, else the store's)."""

    payload: ChunkPayload
    score: float


@dataclass(slots=True)
class _Group:
    """Neighbouring chunks of one document that become one hit."""

    chunks: list[ChunkPayload] = field(default_factory=list[ChunkPayload])
    score: float = 0.0
    first: int = 0  # position of the best member in the ranking, keeps ties stable


def postprocess(
    candidates: Sequence[Scored],
    request: SearchRequest,
    reranked: bool,
    config: RetrievalConfig,
) -> tuple[list[SearchHit], bool]:
    """Hits in rank order and whether `max_chars` cut the list. `candidates` are best first."""
    if reranked and config.min_rerank_score > 0:
        candidates = [c for c in candidates if c.score >= config.min_rerank_score]
    groups = _merge(candidates) if config.merge_adjacent else _single(candidates)
    per_doc: dict[str, int] = {}
    kept: list[_Group] = []
    for group in groups:
        doc = group.chunks[0]["doc_id"]
        if per_doc.get(doc, 0) < config.max_chunks_per_doc:
            per_doc[doc] = per_doc.get(doc, 0) + 1
            kept.append(group)
    hits = [_hit(group, rank) for rank, group in enumerate(kept[: request.top_k], start=1)]
    return _budget(hits, request.max_chars)


def _single(candidates: Sequence[Scored]) -> list[_Group]:
    return [_Group([c.payload], c.score, i) for i, c in enumerate(candidates)]


def _merge(candidates: Sequence[Scored]) -> list[_Group]:
    """Runs of consecutive `chunk_index` of one document become one group (score = max)."""
    by_doc: dict[str, list[tuple[int, Scored]]] = {}
    for i, c in enumerate(candidates):
        by_doc.setdefault(c.payload["doc_id"], []).append((i, c))
    groups: list[_Group] = []
    for members in by_doc.values():
        members.sort(key=lambda m: m[1].payload["chunk_index"])
        group: _Group | None = None
        for i, c in members:
            index = c.payload["chunk_index"]
            if group is None or index != group.chunks[-1]["chunk_index"] + 1:
                group = _Group(first=i, score=c.score)
                groups.append(group)
            group.chunks.append(c.payload)
            if c.score > group.score or (c.score == group.score and i < group.first):
                group.score, group.first = c.score, i
    groups.sort(key=lambda g: (-g.score, g.first))
    return groups


def _hit(group: _Group, rank: int) -> SearchHit:
    first = group.chunks[0]
    text, end = first["text"], first["end_line"]
    for nxt in group.chunks[1:]:
        text, end = _join(text, end, nxt)
    return SearchHit(
        rank=rank,
        chunk_ids=[c["chunk_id"] for c in group.chunks],
        doc_id=first["doc_id"],
        source_id=first["source_id"],
        path=first["path"],
        doc_type=first["doc_type"],
        language=first["language"],
        symbol=first["symbol"],
        breadcrumbs=list(first["breadcrumbs"]),
        start_line=first["start_line"],
        end_line=end,
        page_start=first["page_start"],  # chunks are in document order
        page_end=group.chunks[-1]["page_end"],
        score=group.score,
        text=text,
    )


def _join(text: str, end: int, nxt: ChunkPayload) -> tuple[str, int]:
    """Append the lines of `nxt` after line `end`: rows both chunks hold are taken once, rows
    between them (blank rows a chunker left out) come back as empty lines."""
    rows = nxt["text"].split("\n")
    overlap = end - nxt["start_line"] + 1
    if overlap > 0:
        # Equal rows are the overlap; parts of one long row differ and are all kept.
        if overlap <= len(rows) and text.split("\n")[-overlap:] == rows[:overlap]:
            rows = rows[overlap:]
    else:
        rows = [""] * -overlap + rows
    if not rows:
        return text, max(end, nxt["end_line"])
    return text + "\n" + "\n".join(rows), max(end, nxt["end_line"])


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
    cut by characters, so the hit still shows something."""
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
