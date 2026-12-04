"""The text form of a hit (TS§11.2); retrieval measures `max_chars` with it, MCP prints it."""

from rag.core.api import SearchHit

HIT_SEPARATOR = "\n---\n"
_LINES = frozenset({"code", "markdown", "memory"})


def reference(hit: SearchHit) -> str:
    """Where the hit is: `path:L{start}-{end}` (code, markdown, memory), `path p.{a}-{b}` (pdf)
    or `path` (html, docx), then ` § breadcrumbs` if there are any."""
    if hit.doc_type in _LINES:
        ref = f"{hit.path}:L{hit.start_line}-{hit.end_line}"
    elif hit.doc_type == "pdf" and hit.page_start is not None:
        ref = f"{hit.path} p.{hit.page_start}-{hit.page_end}"
    else:
        ref = hit.path
    if hit.breadcrumbs:
        ref += " § " + " > ".join(hit.breadcrumbs)
    return ref


def hit_title(hit: SearchHit) -> str:
    """`[rank] reference · doc_type/language · symbol · score`, fields without a value left out."""
    kind = f"{hit.doc_type}/{hit.language}" if hit.language else hit.doc_type
    fields = [f"[{hit.rank}] {reference(hit)}", kind, hit.symbol, f"{hit.score:.2f}"]
    return " · ".join(f for f in fields if f)


def format_hit(hit: SearchHit) -> str:
    """The title line and the text of one hit."""
    return hit_title(hit) + "\n" + hit.text
