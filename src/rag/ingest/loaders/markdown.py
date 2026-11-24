"""Markdown and plain text; in a `memory` source `.md` files become agent memory (TS§5.2)."""

from pathlib import Path

import yaml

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

SUFFIXES = frozenset({".md", ".markdown", ".rst", ".txt"})
MEMORY_SUFFIXES = frozenset({".md", ".markdown"})


def split_frontmatter(text: str) -> tuple[str, dict[str, str]]:
    """Blank the YAML frontmatter lines (line numbers stay those of the file) and parse them.

    Frontmatter is the block between a first line `---` and the next line `---`. Without it the
    text is returned unchanged with empty meta.
    """
    lines = text.split("\n")
    if not lines or lines[0].strip() != "---":
        return text, {}
    try:
        end = next(i for i in range(1, len(lines)) if lines[i].strip() == "---")
    except StopIteration:
        return text, {}
    try:
        data: object = yaml.safe_load("\n".join(lines[1:end])) or {}
    except Exception as exc:  # any PyYAML failure is a broken file, not a crash
        raise ValueError(f"invalid frontmatter: {exc}") from None
    if not isinstance(data, dict):
        raise ValueError("frontmatter must be a mapping")
    meta = {str(k): str(v) for k, v in data.items() if v is not None}  # pyright: ignore[reportUnknownVariableType]
    blanked = [""] * (end + 1) + lines[end + 1 :]
    return "\n".join(blanked), meta


class MarkdownLoader:
    """`doc_type = markdown`, or `memory` for .md in a memory source; text as is."""

    def supports(self, path: Path) -> bool:
        """True for .md, .markdown, .rst, .txt."""
        return path.suffix.lower() in SUFFIXES

    def load(self, path: Path, source: SourceConfig) -> Document:
        """Read the file; memory files get their frontmatter moved to `meta`."""
        raw = read_bytes(path)
        text, warning = decode(raw)
        text = normalize_newlines(text)
        is_memory = source.kind == "memory" and path.suffix.lower() in MEMORY_SUFFIXES
        meta: dict[str, str] = {}
        if is_memory:
            try:
                text, meta = split_frontmatter(text)
            except ValueError as exc:
                raise LoaderError(path, str(exc)) from None
        return make_document(
            path,
            source,
            raw=raw,
            doc_type="memory" if is_memory else "markdown",
            text=text,
            title=first_heading(text),
            meta=meta,
            warning=warning,
        )
