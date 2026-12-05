"""Find the files of a source that should be indexed (TS§5.1).

Each file goes through the checks below in this order; the first that fails skips it with that
reason. Directories that are excluded or git-ignored are pruned as a whole.

1. `include` globs of the source        → not_included
2. default excludes + source `exclude`  → excluded
3. `.gitignore` (every level) and the
   repo's `info/exclude` (ADR-010)      → gitignored   (only if respect_gitignore)
4. size > max_file_bytes                → too_large
5. NUL byte in the first 8 KiB          → binary       (except .pdf / .docx)
6. .js/.css/.json line > 5000 chars     → minified
7. no loader for the file               → unsupported

Symbolic links are never followed (→ symlink): they could point outside the source.
"""

import os
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pathspec

from rag.core.config import SourceConfig
from rag.core.errors import SourceError

SkipReason = Literal[
    "not_included",
    "excluded",
    "gitignored",
    "too_large",
    "binary",
    "minified",
    "unsupported",
    "symlink",
]

DEFAULT_EXCLUDES = [
    # directories
    ".git/", "node_modules/", ".venv/", "venv/", "__pycache__/", "dist/", "build/", "target/",
    ".next/", ".cache/", "coverage/", ".mypy_cache/", ".pytest_cache/", ".ruff_cache/", "data/",
    "tools/", ".worktrees/",
    # lock files
    "*.lock", "package-lock.json", "pnpm-lock.yaml", "yarn.lock", "poetry.lock", "uv.lock",
    "Cargo.lock",
    # generated, compiled, binary and media files
    "*.min.js", "*.min.css", "*.map", "*.pyc", "*.so", "*.dll", "*.exe", "*.bin", "*.pt",
    "*.safetensors", "*.onnx", "*.sqlite", "*.db", "*.png", "*.jpg", "*.jpeg", "*.gif", "*.ico",
    "*.svg", "*.zip", "*.tar", "*.gz", "*.mp3", "*.mp4",
]  # fmt: skip

BINARY_PROBE_BYTES = 8192
BINARY_ALLOWED_SUFFIXES = frozenset({".pdf", ".docx"})
MINIFIED_SUFFIXES = frozenset({".js", ".css", ".json"})
MINIFIED_LINE_CHARS = 5000


@dataclass(frozen=True, slots=True)
class ScannedFile:
    """A file that passed every check."""

    path: str  # POSIX, relative to the source root, NFC
    abs_path: Path
    size: int
    mtime: float


@dataclass(frozen=True, slots=True)
class Skipped:
    """A file or a pruned directory (path ends with "/") and why it was left out."""

    path: str
    reason: SkipReason


@dataclass(frozen=True, slots=True)
class ScanResult:
    """Files to index, sorted by path, plus everything skipped."""

    files: tuple[ScannedFile, ...]
    skipped: tuple[Skipped, ...]


def _spec(lines: list[str]) -> pathspec.GitIgnoreSpec:
    return pathspec.GitIgnoreSpec.from_lines(lines)


class _GitIgnores:
    """`.gitignore` files met on the way down, each applied relative to its own directory."""

    def __init__(self) -> None:
        self._specs: list[tuple[str, pathspec.GitIgnoreSpec]] = []  # (dir prefix, spec)

    def add(self, rel_dir: str, gitignore: Path) -> None:
        try:
            lines = gitignore.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            return
        self._specs.append((f"{rel_dir}/" if rel_dir else "", _spec(lines)))

    def ignored(self, rel_path: str) -> bool:
        """Last matching rule wins, deeper files after shallower ones (git semantics)."""
        result = False
        for prefix, spec in self._specs:
            if not rel_path.startswith(prefix):
                continue
            check = spec.check_file(rel_path[len(prefix) :])
            if check.include is not None:
                result = check.include
        return result


def git_info_exclude(root: Path) -> Path | None:
    """`info/exclude` of the git repository whose top is `root`, if there is one.

    In a checkout `.git` is a directory. In a linked worktree it is a file `gitdir: <dir>`, and
    `<dir>/commondir` points to the shared directory that holds `info/exclude`.
    """
    dotgit = root / ".git"
    if dotgit.is_dir():
        git_dir = dotgit
    elif dotgit.is_file():
        try:
            first = dotgit.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            return None
        if not first.startswith("gitdir:"):
            return None
        git_dir = (root / first.removeprefix("gitdir:").strip()).resolve()
        common = git_dir / "commondir"
        if common.is_file():
            try:
                git_dir = (git_dir / common.read_text(encoding="utf-8").strip()).resolve()
            except OSError:
                return None
    else:
        return None
    exclude = git_dir / "info" / "exclude"
    return exclude if exclude.is_file() else None


def _nfc(rel: str) -> str:
    return unicodedata.normalize("NFC", rel)


def _is_binary(path: Path) -> bool:
    with path.open("rb") as f:
        return b"\0" in f.read(BINARY_PROBE_BYTES)


def _is_minified(path: Path) -> bool:
    """A line longer than MINIFIED_LINE_CHARS characters, counted on the text the loaders see:
    UTF-8 characters (not bytes), leading BOM dropped, lines split at LF, CRLF and lone CR,
    line endings excluded."""
    # Imported here, not at the top: the loaders package imports this module.
    from rag.ingest.loaders.base import decode, normalize_newlines

    raw = path.read_bytes()
    if not any(len(line) > MINIFIED_LINE_CHARS for line in raw.split(b"\n")):
        return False  # fast path: a line has at least as many bytes as characters
    text = normalize_newlines(decode(raw)[0])
    return any(len(line) > MINIFIED_LINE_CHARS for line in text.split("\n"))


def _default_supports(path: Path) -> bool:
    # Imported here, not at the top: the loaders package imports this module.
    from rag.ingest.loaders import loader_for

    return loader_for(path) is not None


def scan(source: SourceConfig, *, supports: Callable[[Path], bool] | None = None) -> ScanResult:
    """Walk `source.path` and apply the checks of the module docstring."""
    root = source.path
    if not root.is_dir():
        raise SourceError(f"source {source.id!r}: {root} is not a directory")
    supports = supports or _default_supports
    include = _spec(source.include)
    exclude = _spec(DEFAULT_EXCLUDES + list(source.exclude))
    gitignores = _GitIgnores()
    if source.respect_gitignore and (info_exclude := git_info_exclude(root)) is not None:
        # First, so that any `.gitignore` can override it: git reads it with lower precedence.
        gitignores.add("", info_exclude)
    files: list[ScannedFile] = []
    skipped: list[Skipped] = []

    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        current = Path(dirpath)
        rel_dir = current.relative_to(root).as_posix()
        rel_dir = "" if rel_dir == "." else _nfc(rel_dir)
        if source.respect_gitignore and (current / ".gitignore").is_file():
            gitignores.add(rel_dir, current / ".gitignore")

        kept_dirs: list[str] = []
        for name in sorted(dirnames):
            rel = f"{rel_dir}/{_nfc(name)}" if rel_dir else _nfc(name)
            if (current / name).is_symlink():
                skipped.append(Skipped(f"{rel}/", "symlink"))
            elif exclude.match_file(f"{rel}/"):
                skipped.append(Skipped(f"{rel}/", "excluded"))
            elif source.respect_gitignore and gitignores.ignored(f"{rel}/"):
                skipped.append(Skipped(f"{rel}/", "gitignored"))
            else:
                kept_dirs.append(name)
        dirnames[:] = kept_dirs  # prune in place (os.walk contract)

        for name in sorted(filenames):
            path = current / name
            rel = f"{rel_dir}/{_nfc(name)}" if rel_dir else _nfc(name)
            reason = _check_file(path, rel, source, include, exclude, gitignores, supports)
            if reason is not None:
                skipped.append(Skipped(rel, reason))
                continue
            stat = path.stat()
            files.append(ScannedFile(rel, path, stat.st_size, stat.st_mtime))

    files.sort(key=lambda f: f.path)
    skipped.sort(key=lambda s: s.path)
    return ScanResult(tuple(files), tuple(skipped))


def _check_file(
    path: Path,
    rel: str,
    source: SourceConfig,
    include: pathspec.GitIgnoreSpec,
    exclude: pathspec.GitIgnoreSpec,
    gitignores: _GitIgnores,
    supports: Callable[[Path], bool],
) -> SkipReason | None:
    if path.is_symlink():
        return "symlink"
    if not include.match_file(rel):
        return "not_included"
    if exclude.match_file(rel):
        return "excluded"
    if source.respect_gitignore and gitignores.ignored(rel):
        return "gitignored"
    if path.stat().st_size > source.max_file_bytes:
        return "too_large"
    suffix = path.suffix.lower()
    if suffix not in BINARY_ALLOWED_SUFFIXES and _is_binary(path):
        return "binary"
    if suffix in MINIFIED_SUFFIXES and _is_minified(path):
        return "minified"
    if not supports(path):
        return "unsupported"
    return None
