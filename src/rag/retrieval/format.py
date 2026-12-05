"""The text form of a hit (TS§11.2); retrieval measures `max_chars` with it, MCP prints it."""

from rag.core.api import SearchHit

HIT_SEPARATOR = "\n---\n"
# A title is at most this long, so with `max_chars >= 500` a hit always has room for text.
TITLE_MAX = 200
_SYMBOL_MAX = 60
_LINES = frozenset({"code", "markdown", "memory"})


def _location(hit: SearchHit) -> str:
    if hit.doc_type in _LINES:
        return f"{hit.path}:L{hit.start_line}-{hit.end_line}"
    if hit.doc_type == "pdf" and hit.page_start is not None:
        return f"{hit.path} p.{hit.page_start}-{hit.page_end}"
    return hit.path


def reference(hit: SearchHit) -> str:
    """Where the hit is: `path:L{start}-{end}` (code, markdown, memory), `path p.{a}-{b}` (pdf)
    or `path` (html, docx), then ` § breadcrumbs` if there are any."""
    crumbs = " § " + " > ".join(hit.breadcrumbs) if hit.breadcrumbs else ""
    return _location(hit) + crumbs


def _title(hit: SearchHit, ref: str, symbol: str | None) -> str:
    kind = f"{hit.doc_type}/{hit.language}" if hit.language else hit.doc_type
    fields = [f"[{hit.rank}] {ref}", kind, symbol, f"{hit.score:.2f}"]
    return " · ".join(f for f in fields if f)


def hit_title(hit: SearchHit) -> str:
    """`[rank] reference · doc_type/language · symbol · score`, fields without a value left out.

    Over `TITLE_MAX` characters (very deep paths, long headings or symbols) the breadcrumbs are
    left out, a long symbol is cut, and then the path loses its start: the end names the file.
    """
    title = _title(hit, reference(hit), hit.symbol)
    if len(title) <= TITLE_MAX:
        return title
    symbol = hit.symbol
    if symbol and len(symbol) > _SYMBOL_MAX:
        symbol = symbol[: _SYMBOL_MAX - 1] + "…"
    location = _location(hit)
    excess = len(_title(hit, location, symbol)) - TITLE_MAX
    if excess > 0:
        location = "…" + location[excess + 1 :]
    return _title(hit, location, symbol)


def format_hit(hit: SearchHit) -> str:
    """The title line and the text of one hit."""
    return hit_title(hit) + "\n" + hit.text
