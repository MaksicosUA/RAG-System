"""Prose (markdown, html, pdf, docx) and memory chunking (TS§5.3).

Prose:
1. The text is cut into sections at ATX headings; `breadcrumbs` is the heading path. Block
   structure is CommonMark's (markdown-it-py): a heading may be in a list item or a quote,
   never in a code or HTML block.
2. A section within `prose_max_tokens` is one chunk. Small neighbouring sections merge while
   the merged chunk stays within `prose_target_tokens` and under the first section's parent
   heading (siblings and their subsections, ADR-003); it gets the breadcrumbs they share.
3. A bigger section is cut at paragraphs: a piece takes paragraphs while it stays within
   `prose_target_tokens`; headings lead into the paragraph under them (up to the limit); a
   paragraph over the limit is cut at rows that end a sentence, then at any row; a row over
   the limit into parts.
4. Each next piece of a cut section starts with whole paragraphs, else whole sentences (rows),
   from the end of the previous one: about `prose_overlap_ratio` of its tokens (1/3 to 5/3
   of that, i.e. 5-25% for 0.15).
5. Code blocks (fenced or indented) are one paragraph, so they are not cut while within the
   limit: a heading above one goes into a piece of its own when both together are over it.

Sizes are exact token counts of the chunk (header included); row costs only rank candidates.

Memory: one `##` section is one chunk (a title-only part before the first `##` joins it);
a file without `##` is one chunk. Over `memory_max_tokens` the prose rules apply.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from typing import Literal

from markdown_it import MarkdownIt

from rag.core.config import ChunkingConfig
from rag.ingest.chunkers.base import SENTENCE_END, ChunkBuilder, Lines, Piece

# Block structure as CommonMark defines it: list items, block quotes, lazy lines, fence rules.
_COMMONMARK = MarkdownIt("commonmark")
_CODE = frozenset({"fence", "code_block"})


@dataclass(frozen=True, slots=True)
class _Block:
    start: int
    end: int
    kind: Literal["text", "fence", "heading"]
    level: int = 0
    title: str = ""


@dataclass(slots=True)
class _Section:
    start: int
    end: int
    level: int  # 0 before the first heading
    breadcrumbs: tuple[str, ...]
    blocks: list[_Block] = field(default_factory=list[_Block])


class ProseChunker:
    """Plans the pieces of one prose or memory document (see the module docstring)."""

    def __init__(self, config: ChunkingConfig, lines: Lines, builder: ChunkBuilder) -> None:
        self._config = config
        self._lines = lines
        self._builder = builder
        self._blocks = _blocks(lines.rows)

    def prose(self) -> list[Piece]:
        target = self._config.prose_target_tokens
        sections = _sections(self._blocks, len(self._lines), split_max=6)
        pieces: list[Piece] = []
        group: list[_Section] = []
        for section in sections:
            if self._group_tokens([section]) > self._limit():
                pieces.extend(self._merged(group))
                group = []
                pieces.extend(self._split(section, target))
                continue
            if group and (
                section.level < group[0].level or self._group_tokens([*group, section]) > target
            ):
                pieces.extend(self._merged(group))
                group = []
            group.append(section)
        pieces.extend(self._merged(group))
        return pieces

    def memory(self) -> list[Piece]:
        target = min(self._config.prose_target_tokens, self._config.memory_max_tokens)
        sections = _sections(self._blocks, len(self._lines), split_min=2, split_max=2)
        preamble = sections[0] if sections and sections[0].level == 0 else None
        if preamble and len(sections) > 1 and all(b.kind == "heading" for b in preamble.blocks):
            first, second = sections[0], sections[1]
            second.start, second.blocks = first.start, first.blocks + second.blocks
            sections = sections[1:]
        pieces: list[Piece] = []
        for section in sections:
            if self._group_tokens([section]) > self._limit():
                pieces.extend(self._split(section, target))
            else:
                pieces.extend(self._merged([section]))
        return pieces

    def _limit(self) -> int:
        return self._builder.max_tokens

    def _group_piece(self, group: Sequence[_Section]) -> Piece | None:
        span = self._lines.trim(group[0].start, group[-1].end) if group else None
        if span is None:
            return None
        return Piece(*span, breadcrumbs=_common_prefix([s.breadcrumbs for s in group]))

    def _group_tokens(self, group: Sequence[_Section]) -> int:
        piece = self._group_piece(group)
        return self._builder.count(piece) if piece is not None else 0

    def _merged(self, group: Sequence[_Section]) -> list[Piece]:
        piece = self._group_piece(group)
        return [piece] if piece is not None else []

    def _tokens(self, start: int, end: int, crumbs: tuple[str, ...]) -> int:
        """The exact token count of rows `start..end` as one chunk of a section."""
        span = self._lines.trim(start, end)
        return self._builder.count(Piece(*span, breadcrumbs=crumbs)) if span is not None else 0

    def _split(self, section: _Section, target: int) -> list[Piece]:
        crumbs, limit = section.breadcrumbs, self._limit()
        ranges: list[tuple[int, int]] = []
        start: int | None = None  # the piece being filled: rows start..end
        end = 0
        headings_only = True
        for block in section.blocks:
            alone = self._tokens(block.start, block.end, crumbs)
            if start is not None:
                joined = self._tokens(start, block.end, crumbs)
                if joined <= target or (headings_only and joined <= limit):
                    end, headings_only = block.end, headings_only and block.kind == "heading"
                    continue
                if not (headings_only and alone > limit):
                    ranges.append((start, end))  # headings alone too: the block stays whole
                    start = None
            if alone > limit:
                rows = self._split_block(block, target)
                if start is not None and self._tokens(start, rows[0][1], crumbs) <= limit:
                    rows[0] = (start, rows[0][1])  # a heading goes with the text under it
                elif start is not None:
                    ranges.append((start, end))
                start = None
                ranges.extend(rows)
                continue
            start, end, headings_only = block.start, block.end, block.kind == "heading"
        if start is not None:
            ranges.append((start, end))
        return self._overlapped(ranges, section)

    def _split_block(self, block: _Block, target: int) -> list[tuple[int, int]]:
        """Rows of a block over the limit, cut after sentence ends where possible."""
        lines = self._lines
        sentences = block.kind == "text"
        ranges: list[tuple[int, int]] = []
        first = block.start
        for row in range(block.start, block.end + 1):
            while row > first and lines.cost(first, row) > target:
                cut = row - 1
                if sentences:
                    ends = [r for r in range(first, row) if SENTENCE_END.search(lines.rows[r])]
                    cut = ends[-1] if ends else cut
                ranges.append((first, cut))
                first = cut + 1
        ranges.append((first, block.end))
        return ranges

    def _overlapped(self, ranges: Sequence[tuple[int, int]], section: _Section) -> list[Piece]:
        lines = self._lines
        ratio = self._config.prose_overlap_ratio
        crumbs = section.breadcrumbs
        paragraph = {b.start for b in section.blocks}
        text_rows = {r for b in section.blocks if b.kind == "text" for r in range(b.start, b.end)}
        pieces: list[Piece] = []
        for i, (start, end) in enumerate(ranges):
            if i > 0 and ratio > 0 and pieces:
                start = self._overlap_start(
                    pieces[-1], ranges[i - 1][0], start, end, paragraph, text_rows, crumbs
                )
            span = lines.trim(start, end)
            if span is not None:
                pieces.append(Piece(*span, breadcrumbs=crumbs))
        return pieces

    def _overlap_start(
        self,
        prev: Piece,
        prev_own: int,
        start: int,
        end: int,
        paragraph: set[int],
        text_rows: set[int],
        crumbs: tuple[str, ...],
    ) -> int:
        """Where the next piece starts with its overlap; `start` if nothing fits.

        Candidates are rows of the previous piece after its own first row (`prev_own`, so a
        piece never repeats the piece two back): paragraph starts first, then sentence starts.
        The closest to the goal whose piece fits the limit wins.
        """
        lines = self._lines
        goal = self._config.prose_overlap_ratio * lines.cost(prev.start, prev.end)
        low, high = goal / 3, goal * 5 / 3
        rows = range(prev_own + 1, prev.end + 1)
        paragraphs = [r for r in rows if r in paragraph]
        sentences = [
            r for r in rows if r - 1 in text_rows and SENTENCE_END.search(lines.rows[r - 1])
        ]
        for candidates in (paragraphs, sentences):
            banded = [r for r in candidates if low <= lines.cost(r, prev.end) <= high]
            banded.sort(key=lambda r: (abs(lines.cost(r, prev.end) - goal), r))
            for row in banded:
                if self._tokens(row, end, crumbs) <= self._limit():
                    return row
        return start


def _blocks(rows: Sequence[str]) -> list[_Block]:
    """Headings, code blocks and paragraphs of the text, as CommonMark parses it.

    An ATX heading with a title is a heading wherever it is (also in a list item or a quote);
    a fenced or indented code block is one block; the other non-blank rows form paragraphs,
    cut at blank rows, headings and code blocks.
    """
    headings: dict[int, _Block] = {}
    code: dict[int, int] = {}  # first row -> last row
    tokens = _COMMONMARK.parse("\n".join(rows))
    for token, inline in pairwise([*tokens, None]):
        if token is None or token.map is None:
            continue
        first, stop = token.map
        if token.type in _CODE:
            code[first] = stop - 1  # blank rows at the end are trimmed with the chunk
        elif (
            token.type == "heading_open"
            and token.markup.startswith("#")  # ATX, not setext
            and inline is not None
            and (title := inline.content.strip())
        ):
            headings[first] = _Block(first, first, "heading", len(token.markup), title)
    starts = code.keys() | headings.keys()
    blocks: list[_Block] = []
    count, row = len(rows), 0
    while row < count:
        if row in code:
            blocks.append(_Block(row, code[row], "fence"))
            row = code[row] + 1
        elif row in headings:
            blocks.append(headings[row])
            row += 1
        elif not rows[row].strip():
            row += 1
        else:
            end = row
            while end + 1 < count and rows[end + 1].strip() and end + 1 not in starts:
                end += 1
            blocks.append(_Block(row, end, "text"))
            row = end + 1
    return blocks


def _sections(
    blocks: Sequence[_Block], rows: int, *, split_max: int, split_min: int = 1
) -> list[_Section]:
    """Sections that start at headings of level `split_min..split_max`.

    Headings up to `split_max` build the breadcrumbs; deeper ones are text of their section.
    """
    sections: list[_Section] = []
    stack: list[tuple[int, str]] = []
    current = _Section(0, rows - 1, 0, ())
    for block in blocks:
        if block.kind == "heading" and block.level <= split_max:
            stack = [(level, title) for level, title in stack if level < block.level]
            stack.append((block.level, block.title))
            if block.level >= split_min:
                current.end = block.start - 1
                sections.append(current)
                current = _Section(block.start, rows - 1, block.level, tuple(t for _, t in stack))
        current.blocks.append(block)
    sections.append(current)
    return [s for s in sections if s.blocks]


def _common_prefix(paths: Sequence[tuple[str, ...]]) -> tuple[str, ...]:
    prefix = paths[0]
    for path in paths[1:]:
        size = 0
        while size < min(len(prefix), len(path)) and prefix[size] == path[size]:
            size += 1
        prefix = prefix[:size]
    return prefix
