"""DOCX → HTML (mammoth) → Markdown with ATX headings (TS§5.2)."""

from pathlib import Path

from rag.core.config import SourceConfig
from rag.core.errors import LoaderError
from rag.core.types import Document
from rag.ingest.loaders.base import first_heading, make_document, normalize_newlines, read_bytes


def docx_to_markdown(path: Path) -> str:
    """Word headings become `#` headings; images are dropped."""
    import mammoth  # pyright: ignore[reportMissingTypeStubs]
    from markdownify import markdownify  # pyright: ignore[reportMissingTypeStubs]

    with path.open("rb") as f:
        result = mammoth.convert_to_html(f, convert_image=lambda _image: {})  # pyright: ignore[reportUnknownMemberType]
    return str(markdownify(str(result.value), heading_style="ATX"))  # pyright: ignore[reportUnknownMemberType]


class DocxLoader:
    """`doc_type = docx`; `text` is Markdown."""

    def supports(self, path: Path) -> bool:
        """True for .docx."""
        return path.suffix.lower() == ".docx"

    def load(self, path: Path, source: SourceConfig) -> Document:
        """Convert the document; a broken file is a `LoaderError`."""
        raw = read_bytes(path)
        try:
            markdown = docx_to_markdown(path)
        except Exception as exc:  # zipfile / XML errors of a broken .docx
            raise LoaderError(path, f"cannot parse DOCX: {exc}") from None
        text = normalize_newlines(markdown).strip("\n") + "\n"
        return make_document(
            path, source, raw=raw, doc_type="docx", text=text, title=first_heading(text)
        )
