"""HTML → Markdown without boilerplate (navigation, footers) (TS§5.2)."""

import html as html_lib
import re
import warnings
from pathlib import Path

from rag.core.config import SourceConfig
from rag.core.errors import LoaderError
from rag.core.types import Document
from rag.ingest.loaders.base import (
    decode,
    first_heading,
    make_document,
    normalize_newlines,
    read_bytes,
)

SUFFIXES = frozenset({".html", ".htm"})
_TITLE = re.compile(r"<title[^>]*>(.*?)</title>", re.IGNORECASE | re.DOTALL)


def html_to_markdown(markup: str) -> str:
    """Main content via trafilatura; markdownify of the whole page if it finds none."""
    with warnings.catch_warnings():
        # urllib3 (pulled in by trafilatura) warns about SOCKS support when a proxy is set.
        warnings.filterwarnings("ignore", message="SOCKS support in urllib3")
        import trafilatura  # heavy: loaded only when an HTML file is met
    from markdownify import markdownify  # pyright: ignore[reportMissingTypeStubs]

    extracted = trafilatura.extract(
        markup, output_format="markdown", include_tables=True, include_comments=False
    )
    if extracted and extracted.strip():
        return extracted
    return str(markdownify(markup, heading_style="ATX"))


class HtmlLoader:
    """`doc_type = html`; `text` is the Markdown of the main content."""

    def supports(self, path: Path) -> bool:
        """True for .html and .htm."""
        return path.suffix.lower() in SUFFIXES

    def load(self, path: Path, source: SourceConfig) -> Document:
        """Extract the main content; the `<title>` (or first heading) becomes the title."""
        raw = read_bytes(path)
        markup, warning = decode(raw)
        try:
            text = normalize_newlines(html_to_markdown(markup)).strip("\n") + "\n"
        except Exception as exc:  # parser libraries raise anything on broken input
            raise LoaderError(path, f"cannot parse HTML: {exc}") from None
        match = _TITLE.search(markup)
        title = html_lib.unescape(match.group(1)).strip() if match else None
        return make_document(
            path,
            source,
            raw=raw,
            doc_type="html",
            text=text,
            title=title or first_heading(text),
            warning=warning,
        )
