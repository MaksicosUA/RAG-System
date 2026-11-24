"""PDF → Markdown per page, with page line ranges (TS§5.2). No OCR (phase 3)."""

import contextlib
import io
from pathlib import Path
from typing import Any, cast

from rag.core.config import SourceConfig
from rag.core.errors import LoaderError
from rag.core.types import Document, PageSpan
from rag.ingest.loaders.base import first_heading, make_document, normalize_newlines, read_bytes

PAGE_SEPARATOR = "\n\n"


def _to_page_markdown(path: Path) -> tuple[list[str], str | None]:
    """Markdown of every page and the PDF title. pymupdf4llm prints notices to stdout even on
    import, so both run with stdout/stderr captured."""
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        import pymupdf4llm  # heavy: loaded only when a PDF is met

        chunks = cast(
            list[dict[str, Any]],
            pymupdf4llm.to_markdown(str(path), page_chunks=True, use_ocr=False),
        )
    # Chunks come in page order; their own page metadata is not always filled in.
    pages = [normalize_newlines(str(c.get("text") or "")).strip("\n") for c in chunks]
    meta = cast(dict[str, Any], chunks[0].get("metadata") or {}) if chunks else {}
    title = str(meta.get("title") or "").strip() or None
    return pages, title


def join_pages(pages: list[str]) -> tuple[str, tuple[PageSpan, ...]]:
    """One text and its page spans. The blank separator lines belong to the page before them,
    so the spans cover every line with no gaps."""
    spans: list[PageSpan] = []
    line = 1
    for number, page in enumerate(pages, start=1):
        count = page.count("\n") + 1
        last = number == len(pages)
        # "\n\n" between pages ends the page's last line and adds one blank line after it.
        end = line + count - 1 + (0 if last else PAGE_SEPARATOR.count("\n") - 1)
        spans.append(PageSpan(page=number, start_line=line, end_line=end))
        line = end + 1
    return PAGE_SEPARATOR.join(pages), tuple(spans)


class PdfLoader:
    """`doc_type = pdf`; `pages` maps line ranges of `text` to page numbers."""

    def supports(self, path: Path) -> bool:
        """True for .pdf."""
        return path.suffix.lower() == ".pdf"

    def load(self, path: Path, source: SourceConfig) -> Document:
        """Extract text per page; a broken or encrypted PDF is a `LoaderError`."""
        raw = read_bytes(path)
        try:
            pages, pdf_title = _to_page_markdown(path)
        except Exception as exc:  # pymupdf raises its own types on broken files
            raise LoaderError(path, f"cannot parse PDF: {exc}") from None
        if not pages:
            raise LoaderError(path, "PDF has no pages")
        text, spans = join_pages(pages)
        return make_document(
            path,
            source,
            raw=raw,
            doc_type="pdf",
            text=text,
            title=pdf_title or first_heading(text),
            pages=spans,
        )
