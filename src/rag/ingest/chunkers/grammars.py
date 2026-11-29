"""Tree-sitter grammars of TS§5.3, read from the local cache; `make tools` downloads them.

`tree-sitter-language-pack` downloads parsers on demand. Ingest and tests must not touch the
network, so `Grammars` only uses what is already in the cache and falls back to the line
window (with a warning) for a missing grammar.
"""

import logging
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tree_sitter import Parser

log = logging.getLogger(__name__)

TREE_SITTER_LANGUAGES = (
    "python", "javascript", "typescript", "tsx", "go", "rust", "java", "c", "cpp", "bash",
)  # fmt: skip


def grammar_dir(data_dir: Path) -> Path:
    """Where the grammars live: `data/cache/tree-sitter/`."""
    return data_dir / "cache" / "tree-sitter"


def fetch_grammars(cache_dir: Path) -> list[str]:
    """Download the grammars of TREE_SITTER_LANGUAGES into `cache_dir`; returns those present."""
    import tree_sitter_language_pack as pack

    cache_dir.mkdir(parents=True, exist_ok=True)
    pack.configure(pack.PackConfig(cache_dir=str(cache_dir)))
    pack.download(list(TREE_SITTER_LANGUAGES))
    return sorted(set(TREE_SITTER_LANGUAGES) & set(pack.downloaded_languages()))


class Grammars:
    """Parsers for TREE_SITTER_LANGUAGES from `cache_dir` only; nothing is downloaded.

    The pack keeps its cache directory in process-wide state, so one process uses one
    `cache_dir`. A parser is not thread-safe: use one `Grammars` per thread.
    """

    def __init__(self, cache_dir: Path) -> None:
        self._cache_dir = cache_dir
        self._available: frozenset[str] | None = None
        self._parsers: dict[str, Parser] = {}
        self._warned: set[str] = set()

    def parser(self, language: str | None) -> "Parser | None":
        if language is None or language not in TREE_SITTER_LANGUAGES:
            return None
        if language in self._parsers:
            return self._parsers[language]
        import tree_sitter_language_pack as pack

        if self._available is None:
            self._available = frozenset()
            if self._cache_dir.is_dir():
                pack.configure(pack.PackConfig(cache_dir=str(self._cache_dir)))
                self._available = frozenset(pack.downloaded_languages())
        if language not in self._available:
            if language not in self._warned:
                self._warned.add(language)
                log.warning(
                    "tree-sitter grammar %r is not in %s (run `make tools`); "
                    "chunking with the line window",
                    language,
                    self._cache_dir,
                )
            return None
        parser = pack.get_parser(language)
        self._parsers[language] = parser
        return parser
