"""Writing a document into its source (ADR-014, TS§11.5): checks, then an atomic replace.

- Only sources with `api.write: true`; only the suffixes `rag watch` indexes as documents;
  no more bytes than the source's `max_file_bytes`; not a path the source excludes.
- Every folder on the way is opened without following a symbolic link (`O_NOFOLLOW`, relative
  to the folder above), so a link put there after the path check still cannot lead out.
- The bytes go to a temporary file next to the target (a name no loader reads, so `rag watch`
  never indexes half a file), are flushed to disk and renamed over the target.
- A file that is replaced is first copied into the archive (`Archive`); so is one the API
  removes (`remove_document`, the old path of a replace), before it is deleted.
- `If-Match` / `If-None-Match` (RFC 9110) compare with the sha256 of the current file, the ETag
  of `GET /api/documents/...`.
"""

import errno
import hashlib
import logging
import os
import re
import stat
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import pathspec

from rag.api.db import ArchivedVersion, db_time
from rag.core.config import SourceConfig
from rag.ingest.scanner import BINARY_PROBE_BYTES, DEFAULT_EXCLUDES

WRITABLE_SUFFIXES = frozenset({".md", ".txt", ".rst", ".html", ".htm", ".pdf", ".docx"})
_BINARY_SUFFIXES = frozenset({".pdf", ".docx"})
_TEMP_PREFIX = ".rag-part-"  # + hex; no loader reads a file without a known suffix
_CHUNK = 1 << 20
_SHA256 = re.compile(r"[0-9a-f]{64}")

log = logging.getLogger(__name__)


class WriteRefused(Exception):
    """The write is not done; `status` and `code` are the HTTP answer."""

    def __init__(self, status: int, code: str, message: str, etag: str | None = None) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.etag = etag


@dataclass(frozen=True, slots=True)
class WriteResult:
    """What a write did. `unchanged`: the file already had these bytes, nothing was touched."""

    content_hash: str
    size: int
    created: bool
    unchanged: bool
    previous: ArchivedVersion | None


def check_writable(source: SourceConfig, path: str, size: int | None) -> None:
    """Refuse a write the source does not allow; `path` comes from `document_path`, `size` is
    the declared length if known."""
    if not source.api.write:
        raise WriteRefused(
            403, "write_not_allowed", f"source {source.id!r} does not allow writes (api.write)"
        )
    suffix = Path(path).suffix.lower()
    if suffix not in WRITABLE_SUFFIXES:
        allowed = " ".join(sorted(WRITABLE_SUFFIXES))
        raise WriteRefused(415, "unsupported_type", f"only {allowed} files can be written")
    if size is not None and size > source.max_file_bytes:
        raise too_large(source)
    reason = _not_indexed(source, path)
    if reason is not None:
        raise WriteRefused(
            422, "not_indexable", f"source {source.id!r} would not index this path: {reason}"
        )


def check_content(source: SourceConfig, path: str, body: bytes) -> None:
    """Refuse bytes the source would skip: too many, or binary in a text document."""
    if len(body) > source.max_file_bytes:
        raise too_large(source)
    suffix = Path(path).suffix.lower()
    if suffix not in _BINARY_SUFFIXES and b"\0" in body[:BINARY_PROBE_BYTES]:
        raise WriteRefused(
            415, "unsupported_type", f"a {suffix} document must be text; these bytes are binary"
        )


def parse_etags(header: str | None) -> frozenset[str] | None:
    """The entity tags of an `If-Match` / `If-None-Match` header: `*` or sha256 values
    (quotes and a weak `W/` dropped); None if there is no header."""
    if header is None:
        return None
    tags: set[str] = set()
    for raw in header.split(","):
        tag = raw.strip()
        tag = tag.removeprefix("W/").strip('"')
        if tag:
            tags.add(tag)
    return frozenset(tags)


class Archive:
    """`data/archive/`: the bytes of every version the API replaced, under their sha256
    (`ab/abcdef…`), so the same bytes are stored once. `api.db` says whose they were."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def path_of(self, content_hash: str) -> Path:
        """Where the bytes with this sha256 are (or would be) kept."""
        return self.root / content_hash[:2] / content_hash

    def store(self, fd: int) -> tuple[str, int]:
        """Copy the open file `fd` (from its start) into the archive; its sha256 and size."""
        self.root.mkdir(parents=True, exist_ok=True)
        temp = self.root / f"{_TEMP_PREFIX}{uuid.uuid4().hex}"
        digest = hashlib.sha256()
        size = 0
        try:
            with open(temp, "xb") as out:
                os.lseek(fd, 0, os.SEEK_SET)
                while chunk := os.read(fd, _CHUNK):
                    digest.update(chunk)
                    out.write(chunk)
                    size += len(chunk)
                out.flush()
                os.fsync(out.fileno())
            content_hash = digest.hexdigest()
            target = self.path_of(content_hash)
            target.parent.mkdir(exist_ok=True)
            temp.replace(target)  # the same bytes if it is already there
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
        return content_hash, size

    def read(self, content_hash: str, *, limit: int) -> bytes | None:
        """The bytes kept under this sha256, checked against it; None if they are gone or
        damaged (a link counts as damaged and is never followed). `WriteRefused` 413 if there
        are more than `limit`."""
        target = self.path_of(_checked_hash(content_hash))
        try:
            fd = os.open(target, os.O_RDONLY | os.O_NOFOLLOW)
        except FileNotFoundError:
            return None
        except OSError as exc:
            if exc.errno != errno.ELOOP:
                raise
            log.warning("api: archived bytes %s are a symbolic link; not read", content_hash)
            return None
        with os.fdopen(fd, "rb") as f:
            size = os.fstat(f.fileno()).st_size
            if size > limit:
                raise WriteRefused(
                    413, "too_large", f"the version has {size} bytes; the source takes {limit}"
                )
            data = f.read(limit + 1)
        if len(data) > limit or hashlib.sha256(data).hexdigest() != content_hash:
            log.warning("api: archived bytes %s are damaged", content_hash)
            return None
        return data

    def remove(self, content_hash: str) -> bool:
        """Delete the bytes kept under this sha256 (once no version needs them); False if
        they were not there."""
        target = self.path_of(_checked_hash(content_hash))
        try:
            target.unlink()
        except FileNotFoundError:
            return False
        with suppress(OSError):  # not empty: other versions share the prefix
            target.parent.rmdir()
        return True


def write_document(
    root: Path,
    path: str,
    body: bytes,
    *,
    archive: Archive,
    if_match: frozenset[str] | None = None,
    if_none_match: frozenset[str] | None = None,
) -> WriteResult:
    """Write `body` to `root/path` (`path` from `document_path`), archiving the file it
    replaces. Missing folders are created. The caller serializes writes."""
    new_hash = hashlib.sha256(body).hexdigest()
    *folders, name = path.split("/")
    with _folder(root, folders) as dir_fd:
        current = _current(dir_fd, path, name)
        current_hash = _hash(dir_fd, name, path) if current is not None else None
        _check_preconditions(current_hash, if_match, if_none_match)
        if current_hash == new_hash:
            return WriteResult(new_hash, len(body), created=False, unchanged=True, previous=None)
        previous = None
        if current is not None:
            previous = _archive(dir_fd, name, path, archive, current)
        _replace(dir_fd, name, body)
    return WriteResult(
        new_hash, len(body), created=current is None, unchanged=False, previous=previous
    )


def current_hash(root: Path, path: str) -> str | None:
    """The sha256 of the file `root/path`, None if there is none; never through a symbolic
    link (`WriteRefused` 400)."""
    _check_root(root)
    *folders, name = path.split("/")
    try:
        with _folder(root, folders, create=False) as dir_fd:
            current = _current(dir_fd, path, name)
            return None if current is None else _hash(dir_fd, name, path)
    except FileNotFoundError:
        return None


def remove_document(
    root: Path,
    path: str,
    *,
    archive: Archive,
    expected: str,
    record: Callable[[ArchivedVersion], None],
) -> ArchivedVersion | None:
    """Move the file `root/path` into the archive if it still has the sha256 `expected`: copy
    it, let `record` write the version down, then delete the file and flush its folder. None
    if the file (or a folder on the way) is not there any more; `WriteRefused` 412 if it has
    other bytes now. Never through a symbolic link. The caller serializes writes."""
    _check_root(root)
    *folders, name = path.split("/")
    changed = WriteRefused(
        412, "precondition_failed", f"`{path}` has changed since the request; it is kept"
    )
    try:
        with _folder(root, folders, create=False) as dir_fd:
            current = _current(dir_fd, path, name)
            if current is None:
                return None
            if _hash(dir_fd, name, path) != expected:
                raise changed
            previous = _archive(dir_fd, name, path, archive, current)
            if previous.content_hash != expected:  # changed while it was being copied
                raise changed
            record(previous)
            os.unlink(name, dir_fd=dir_fd)
            os.fsync(dir_fd)
            return previous
    except FileNotFoundError:  # a folder on the way, or the file, went away meanwhile
        return None


def touch_document(root: Path, path: str, at: float) -> None:
    """Set the mtime of the file `root/path` to `at`, never through a symbolic link, so that
    `rag watch` takes it again (a retry). The file must exist."""
    *folders, name = path.split("/")
    with _folder(root, folders, create=False) as dir_fd:
        _current_or_missing(dir_fd, path, name)
        os.utime(name, (at, at), dir_fd=dir_fd, follow_symlinks=False)


def too_large(source: SourceConfig) -> WriteRefused:
    """The refusal of more bytes than the source's `max_file_bytes`."""
    return WriteRefused(
        413, "too_large", f"source {source.id!r} takes files up to {source.max_file_bytes} bytes"
    )


def _not_indexed(source: SourceConfig, path: str) -> str | None:
    include = pathspec.GitIgnoreSpec.from_lines(source.include)
    exclude = pathspec.GitIgnoreSpec.from_lines(DEFAULT_EXCLUDES + list(source.exclude))
    parts = path.split("/")
    for i in range(1, len(parts)):
        folder = "/".join(parts[:i]) + "/"
        if exclude.match_file(folder):
            return f"`{folder}` is excluded"
    if not include.match_file(path):
        return "not in `include`"
    if exclude.match_file(path):
        return "excluded"
    return None


@contextmanager
def _folder(root: Path, folders: list[str], *, create: bool = True) -> Iterator[int]:
    """The folder `root/folders...` opened for `*at` calls, created if missing (`create`);
    never through a symbolic link. The source root itself must exist (an unmounted disk is an
    OSError)."""
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        walked: list[str] = []
        for name in folders:
            walked.append(name)
            fd = _enter(fd, name, "/".join(walked), create)
        yield fd
    finally:
        os.close(fd)


def _enter(parent: int, name: str, shown: str, create: bool) -> int:
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    for _ in range(2):
        try:
            child = os.open(name, flags, dir_fd=parent)
        except FileNotFoundError:
            if not create:
                raise
            with suppress(FileExistsError):  # made at the same moment: open it next round
                os.mkdir(name, dir_fd=parent)
            continue
        except OSError as exc:
            raise _blocked(exc, shown, _is_link(parent, name)) from None
        os.close(parent)
        return child
    raise WriteRefused(409, "path_conflict", f"`{shown}` cannot be created")


def _is_link(dir_fd: int, name: str) -> bool:
    try:
        return stat.S_ISLNK(os.stat(name, dir_fd=dir_fd, follow_symlinks=False).st_mode)
    except OSError:
        return False


def _blocked(exc: OSError, shown: str, link: bool = False) -> Exception:
    # Linux answers a link opened with O_NOFOLLOW | O_DIRECTORY with ENOTDIR, not ELOOP.
    if link or exc.errno == errno.ELOOP:
        return WriteRefused(
            400, "invalid_path", f"`{shown}` is a symbolic link; the API never follows one"
        )
    if exc.errno == errno.ENOTDIR:
        return WriteRefused(409, "path_conflict", f"`{shown}` is a file, not a folder")
    if exc.errno == errno.ENAMETOOLONG:
        return WriteRefused(400, "invalid_path", "a name in the path is too long")
    return exc


def _current(dir_fd: int, path: str, name: str) -> os.stat_result | None:
    try:
        st = os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise _blocked(exc, path) from None
    if stat.S_ISLNK(st.st_mode):
        raise WriteRefused(
            400, "invalid_path", f"`{path}` is a symbolic link; the API never follows one"
        )
    if not stat.S_ISREG(st.st_mode):
        raise WriteRefused(409, "path_conflict", f"`{path}` is a folder or a special file")
    return st


def _current_or_missing(dir_fd: int, path: str, name: str) -> os.stat_result:
    current = _current(dir_fd, path, name)
    if current is None:
        raise WriteRefused(409, "not_failed", f"`{path}` is not there any more")
    return current


def _hash(dir_fd: int, name: str, path: str) -> str:
    fd = _open_file(dir_fd, name, path)
    with os.fdopen(fd, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _open_file(dir_fd: int, name: str, path: str) -> int:
    """`name` opened for reading, never through a link: one put there after `_current` looked
    is refused like any other (ELOOP), not reported as a disk error."""
    try:
        return os.open(name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=dir_fd)
    except OSError as exc:
        raise _blocked(exc, path) from None


def _check_root(root: Path) -> None:
    if not root.is_dir():  # an unmounted disk is an error, not a document that went away
        raise FileNotFoundError(errno.ENOENT, "the source folder is not there", str(root))


def _checked_hash(content_hash: str) -> str:
    if _SHA256.fullmatch(content_hash) is None:
        raise ValueError(f"not a sha256: {content_hash!r}")
    return content_hash


def _check_preconditions(
    current: str | None, if_match: frozenset[str] | None, if_none_match: frozenset[str] | None
) -> None:
    etag = f'"{current}"' if current is not None else None
    if if_match is not None and (
        current is None or ("*" not in if_match and current not in if_match)
    ):
        shown = "there is no file" if current is None else f"the file's ETag is {etag}"
        raise WriteRefused(
            412, "precondition_failed", f"If-Match does not hold: {shown}", etag=etag
        )
    if (
        if_none_match is not None
        and current is not None
        and ("*" in if_none_match or current in if_none_match)
    ):
        raise WriteRefused(
            412, "precondition_failed", f"If-None-Match does not hold: the file is {etag}", etag
        )


def _archive(
    dir_fd: int, name: str, path: str, archive: Archive, st: os.stat_result
) -> ArchivedVersion:
    fd = _open_file(dir_fd, name, path)
    try:
        content_hash, size = archive.store(fd)
    finally:
        os.close(fd)
    modified = db_time(datetime.fromtimestamp(st.st_mtime, UTC))
    return ArchivedVersion(content_hash=content_hash, size=size, modified_at=modified)


def _replace(dir_fd: int, name: str, body: bytes) -> None:
    temp = f"{_TEMP_PREFIX}{uuid.uuid4().hex}"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
    fd = os.open(temp, flags, 0o666, dir_fd=dir_fd)
    try:
        try:
            view = memoryview(body)
            while view:
                view = view[os.write(fd, view) :]
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(temp, name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
    except BaseException:
        with suppress(FileNotFoundError):
            os.unlink(temp, dir_fd=dir_fd)
        raise
    os.fsync(dir_fd)
