"""Paths of documents in the REST API (ADR-014, TS§11.5): relative to their source, never out
of it. `..`, an absolute path, a control character and a symbolic link on the way are refused.
"""

import errno
import stat
from pathlib import Path

from rag.core.ids import normalize_path


class PathRefused(ValueError):
    """A path the API does not accept; the message says why."""


def document_path(raw: str) -> str:
    """`raw` as the path of a document inside its source: POSIX, relative, NFC (TS§4).
    Empty segments and `.` are dropped, as the ingest does."""
    if any(ord(c) < 0x20 or c == "\x7f" for c in raw):
        raise PathRefused("the path has a control character")
    if raw.startswith("/"):
        raise PathRefused("the path is absolute; give it relative to its source")
    if ".." in raw.split("/"):
        raise PathRefused("the path has `..`; it must stay inside its source")
    try:
        return normalize_path(raw)
    except ValueError:
        raise PathRefused("the path is empty") from None


def check_no_symlink(root: Path, path: str) -> None:
    """Refuse `path` (from `document_path`) if a part of it under `root` is a symbolic link.
    Parts that do not exist are fine: the document may be missing."""
    current = root
    for part in path.split("/"):
        current = current / part
        try:
            mode = current.lstat().st_mode
        except (FileNotFoundError, NotADirectoryError):
            return
        except OSError as exc:
            if exc.errno == errno.ENAMETOOLONG:
                raise PathRefused("a name in the path is too long") from None
            raise
        if stat.S_ISLNK(mode):
            shown = current.relative_to(root).as_posix()
            raise PathRefused(f"`{shown}` is a symbolic link; the API never follows one")
