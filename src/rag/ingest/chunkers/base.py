"""What every chunker shares: rows with token costs, the embed header, pieces → chunks.

A chunker plans `Piece`s (row ranges of `Document.text`); `ChunkBuilder` turns them into
`Chunk`s with exact token counts and splits any piece that is still over the limit. So every
chunk is a contiguous range of rows (TS§3.1), except a part of one row that alone is over the
limit.

Row costs are an estimate (rows are tokenized one by one); a chunker uses them to plan, and
checks every size decision (fits the limit, merges up to the target) with `ChunkBuilder.count`.

The header takes at most half of the limit, so the text always has room. A longer one is
shortened: leading directories of the path become "...", then the `Page`, `Section` and
`Symbol` lines are left out, and as a last resort the header is cut by tokens.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from itertools import accumulate, pairwise

from rag.core.errors import ConfigError
from rag.core.ids import chunk_id, sha256_hex
from rag.core.protocols import TokenCounter
from rag.core.types import Chunk, Document

SHORT_PATH = "..."  # stands for the leading directories left out of a long header
# A sentence ends at . ! ? or an ellipsis, maybe followed by closing quotes or brackets
# (right double and single quotes and the guillemet are written as escapes).
_CLOSERS = r"[\"'\u201d\u2019\u00bb)\]]*"
SENTENCE_END = re.compile(r"[.!?\u2026]" + _CLOSERS + "$")
_SENTENCE_BREAK = re.compile(r"(?<=[.!?\u2026])" + _CLOSERS + r"\s+")


@dataclass(frozen=True, slots=True)
class Piece:
    """A planned chunk: rows `start..end` of the text (0-based, inclusive).

    `part` is a character range inside row `start` when that row alone is over the token
    limit (the one exception to the line invariant, TS§3.1); then `start == end`.
    """

    start: int
    end: int
    symbol: str | None = None
    breadcrumbs: tuple[str, ...] = ()
    part: tuple[int, int] | None = None


def render_header(
    path: str,
    symbol: str | None = None,
    breadcrumbs: Sequence[str] = (),
    page_start: int | None = None,
    page_end: int | None = None,
) -> str:
    """The embed header of TS§5.3; lines without a value are left out."""
    lines = [f"File: {path}"]
    if symbol:
        lines.append(f"Symbol: {symbol}")
    if breadcrumbs:
        lines.append("Section: " + " > ".join(breadcrumbs))
    if page_start is not None:
        lines.append(f"Page: {page_start}-{page_end}")
    return "\n".join(lines)


class Lines:
    """`Document.text` split at "\\n", with a planning token cost per row.

    The cost of a range is the sum of `count(row + "\\n")`. It is close to, not equal to, the
    count of the joined text, so plans use it and `ChunkBuilder` checks the exact count.
    """

    def __init__(self, text: str, tokens: TokenCounter) -> None:
        self.rows = text.split("\n")
        self._prefix = list(accumulate((tokens.count(row + "\n") for row in self.rows), initial=0))

    def __len__(self) -> int:
        return len(self.rows)

    def blank(self, row: int) -> bool:
        return not self.rows[row].strip()

    def cost(self, start: int, end: int) -> int:
        return self._prefix[end + 1] - self._prefix[start] if start <= end else 0

    def text(self, start: int, end: int) -> str:
        return "\n".join(self.rows[start : end + 1])

    def trim(self, start: int, end: int) -> tuple[int, int] | None:
        """The range without blank rows at its ends, or None if it is all blank."""
        while start <= end and self.blank(start):
            start += 1
        while end >= start and self.blank(end):
            end -= 1
        return (start, end) if start <= end else None


def split_rows(lines: Lines, start: int, end: int, budget: int) -> list[tuple[int, int]]:
    """Rows `start..end` cut greedily into ranges whose planning cost fits `budget`.

    A row over the budget gets a range of its own; the ranges cover every row exactly once.
    """
    ranges: list[tuple[int, int]] = []
    first, total = start, 0
    for row in range(start, end + 1):
        cost = lines.cost(row, row)
        if row > first and total + cost > budget:
            ranges.append((first, row - 1))
            first, total = row, 0
        total += cost
    ranges.append((first, end))
    return ranges


class ChunkBuilder:
    """Turns pieces into chunks: exact token counts, and any piece over the limit is split.

    Rows are split greedily (no overlap); a single row over the limit is cut into parts, at
    sentence ends first when `sentences` is set (prose), then by tokens.
    """

    def __init__(
        self,
        doc: Document,
        lines: Lines,
        tokens: TokenCounter,
        max_tokens: int,
        *,
        sentences: bool,
    ) -> None:
        self._doc = doc
        self._lines = lines
        self._tokens = tokens
        self._max = max_tokens
        self._sentences = sentences
        self._headers: dict[tuple[str | None, tuple[str, ...], int | None, int | None], str] = {}

    @property
    def max_tokens(self) -> int:
        return self._max

    def header(
        self,
        symbol: str | None = None,
        breadcrumbs: Sequence[str] = (),
        page_start: int | None = None,
        page_end: int | None = None,
    ) -> str:
        """The embed header, shortened when it would take more than half of the limit."""
        key = (symbol, tuple(breadcrumbs), page_start, page_end)
        header = self._headers.get(key)
        if header is None:
            header = self._headers[key] = self._fit_header(*key)
        return header

    def header_cost(self, symbol: str | None = None, breadcrumbs: Sequence[str] = ()) -> int:
        """Tokens of the header and the blank line after it, for planning."""
        return self._tokens.count(self.header(symbol, breadcrumbs) + "\n\n")

    def count(self, piece: Piece) -> int:
        """The exact `token_count` of the chunk `piece` would become."""
        return self._tokens.count(self._embed_text(piece))

    def fits(self, piece: Piece) -> bool:
        return self.count(piece) <= self._max

    def _fit_header(
        self,
        symbol: str | None,
        breadcrumbs: tuple[str, ...],
        page_start: int | None,
        page_end: int | None,
    ) -> str:
        room = self._max // 2
        path = self._doc.path
        full = render_header(path, symbol, breadcrumbs, page_start, page_end)
        if self._header_tokens(full) <= room:
            return full
        parts = path.split("/")
        paths = ["/".join([SHORT_PATH, *parts[-keep:]]) for keep in range(len(parts) - 1, 0, -1)]
        short = paths[-1] if paths else path
        candidates = [
            *(render_header(p, symbol, breadcrumbs, page_start, page_end) for p in paths),
            render_header(short, symbol, breadcrumbs),
            render_header(short, symbol),
            render_header(short),
        ]
        for header in candidates:
            if self._header_tokens(header) <= room:
                return header
        last = render_header(short)
        for keep in range(room, -1, -1):
            header = self._tokens.truncate(last, keep)
            if self._header_tokens(header) <= room:
                return header
        return ""

    def _header_tokens(self, header: str) -> int:
        return self._tokens.count(header + "\n\n")

    def build(self, pieces: Sequence[Piece]) -> list[Chunk]:
        chunks: list[Chunk] = []
        for planned in pieces:
            for piece in self._fit(planned):
                text = self._text(piece)
                page_start, page_end = self._pages(piece)
                embed_text = self._header(piece) + "\n\n" + text
                index = len(chunks)
                chunks.append(
                    Chunk(
                        chunk_id=chunk_id(self._doc.doc_id, index),
                        doc_id=self._doc.doc_id,
                        chunk_index=index,
                        text=text,
                        embed_text=embed_text,
                        token_count=self._tokens.count(embed_text),
                        content_hash=sha256_hex(embed_text),
                        start_line=piece.start + 1,
                        end_line=piece.end + 1,
                        page_start=page_start,
                        page_end=page_end,
                        symbol=piece.symbol,
                        breadcrumbs=piece.breadcrumbs,
                    )
                )
        return chunks

    def _pages(self, piece: Piece) -> tuple[int | None, int | None]:
        first, last = piece.start + 1, piece.end + 1
        pages = [p.page for p in self._doc.pages if p.start_line <= last and p.end_line >= first]
        return (min(pages), max(pages)) if pages else (None, None)

    def _header(self, piece: Piece) -> str:
        return self.header(piece.symbol, piece.breadcrumbs, *self._pages(piece))

    def _text(self, piece: Piece) -> str:
        if piece.part is not None:
            begin, stop = piece.part
            return self._lines.rows[piece.start][begin:stop]
        return self._lines.text(piece.start, piece.end)

    def _embed_text(self, piece: Piece) -> str:
        return self._header(piece) + "\n\n" + self._text(piece)

    def _fit(self, piece: Piece) -> list[Piece]:
        if self.fits(piece):
            return [piece]
        if piece.part is not None or piece.start == piece.end:
            return self._split_row(piece)
        budget = max(1, self._max - self._header_tokens(self._header(piece)))
        ranges = split_rows(self._lines, piece.start, piece.end, budget)
        if len(ranges) == 1:  # the plan fits but the exact count does not: halve
            middle = (piece.start + piece.end) // 2
            ranges = [(piece.start, middle), (middle + 1, piece.end)]
        fitted: list[Piece] = []
        for start, end in ranges:
            span = self._lines.trim(start, end)
            if span is not None:
                fitted.extend(self._fit(replace(piece, start=span[0], end=span[1])))
        return fitted

    def _split_row(self, piece: Piece, budget: int | None = None) -> list[Piece]:
        row = self._lines.rows[piece.start]
        begin, stop = piece.part or (0, len(row))
        if budget is None:
            budget = max(1, self._max - self._header_tokens(self._header(piece)))
        parts: list[Piece] = []
        for part in self._cut(row, begin, stop, budget):
            candidate = replace(piece, part=part)
            excess = self.count(candidate) - self._max
            if excess <= 0:
                parts.append(candidate)
            elif budget == 1:  # a part of one character with the shortest header: no way to fit
                raise ConfigError(
                    f"a limit of {self._max} tokens cannot hold one character of "
                    f"{self._doc.path} line {piece.start + 1} with its header; raise the limit"
                )
            else:
                parts.extend(self._split_row(candidate, max(1, budget - excess)))
        return parts

    def _cut(self, row: str, begin: int, stop: int, budget: int) -> list[tuple[int, int]]:
        """Character ranges of `row[begin:stop]`, each within `budget` tokens, no edge spaces."""
        if self._sentences:
            breaks = [m.end() for m in _SENTENCE_BREAK.finditer(row, begin, stop)]
            spans = [(a, b) for a, b in pairwise([begin, *breaks, stop]) if a < b]
        else:
            spans = [(begin, stop)]
        ranges: list[tuple[int, int]] = []
        current: tuple[int, int] | None = None
        for a, b in spans:
            if current is not None and self._tokens.count(row[current[0] : b]) <= budget:
                current = (current[0], b)
                continue
            if current is not None:
                ranges.append(current)
                current = None
            if self._tokens.count(row[a:b]) <= budget:
                current = (a, b)
            else:
                ranges.extend(self._by_tokens(row, a, b, budget))
        if current is not None:
            ranges.append(current)
        return [r for r in (_strip(row, a, b) for a, b in ranges) if r is not None]

    def _by_tokens(self, row: str, begin: int, stop: int, budget: int) -> list[tuple[int, int]]:
        ranges: list[tuple[int, int]] = []
        pos = begin
        while pos < stop:
            while pos < stop and row[pos].isspace():
                pos += 1
            if pos >= stop:
                break
            # Look at a window, not the whole rest: a megabyte-long row would make every
            # call tokenize the rest again. Widen it while the cut lands at its very end.
            width = budget * 16
            while True:
                window = row[pos : min(stop, pos + width)]
                kept = self._tokens.truncate(window, budget)
                if pos + width >= stop or len(kept) < len(window.rstrip()):
                    break
                width *= 2
            size = max(1, len(kept))
            ranges.append((pos, pos + size))
            pos += size
        return ranges


def _strip(row: str, begin: int, stop: int) -> tuple[int, int] | None:
    while begin < stop and row[begin].isspace():
        begin += 1
    while stop > begin and row[stop - 1].isspace():
        stop -= 1
    return (begin, stop) if begin < stop else None
