"""Source code and config files: the text as is, language from the extension or file name."""

from pathlib import Path

from rag.core.config import SourceConfig
from rag.core.types import Document
from rag.ingest.loaders.base import decode, make_document, normalize_newlines, read_bytes

LANGUAGE_BY_SUFFIX = {
    ".py": "python", ".js": "javascript", ".mjs": "javascript", ".cjs": "javascript",
    ".jsx": "javascript", ".ts": "typescript", ".tsx": "tsx", ".go": "go", ".rs": "rust",
    ".java": "java", ".kt": "kotlin", ".c": "c", ".h": "c", ".cpp": "cpp", ".cc": "cpp",
    ".hpp": "cpp", ".cs": "csharp", ".rb": "ruby", ".php": "php", ".sh": "bash", ".bash": "bash",
    ".sql": "sql", ".toml": "toml", ".yaml": "yaml", ".yml": "yaml", ".json": "json",
    ".ini": "ini",
}  # fmt: skip
LANGUAGE_BY_NAME = {"Makefile": "make", "Dockerfile": "dockerfile"}


def language_of(path: Path) -> str | None:
    """The language of a code file, or None if it is not code."""
    return LANGUAGE_BY_NAME.get(path.name) or LANGUAGE_BY_SUFFIX.get(path.suffix.lower())


class CodeLoader:
    """`doc_type = code`; line i of `text` is line i of the file."""

    def supports(self, path: Path) -> bool:
        """True for the extensions and names of TS§5.2."""
        return language_of(path) is not None

    def load(self, path: Path, source: SourceConfig) -> Document:
        """Read the file; only newlines are normalized."""
        raw = read_bytes(path)
        text, warning = decode(raw)
        return make_document(
            path,
            source,
            raw=raw,
            doc_type="code",
            text=normalize_newlines(text),
            language=language_of(path),
            warning=warning,
        )
