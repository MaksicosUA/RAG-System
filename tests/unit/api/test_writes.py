"""Writing documents into a source (ADR-014): checks, atomic replace, archive, preconditions."""

import hashlib
import os
import stat
from pathlib import Path
from typing import Any

import pytest

from rag.api import writes
from rag.api.writes import (
    Archive,
    WriteRefused,
    check_content,
    check_writable,
    parse_etags,
    remove_document,
    touch_document,
    write_document,
)
from rag.core.config import SourceConfig


def _source(root: Path, **extra: Any) -> SourceConfig:
    root.mkdir(parents=True, exist_ok=True)
    fields: dict[str, Any] = {"id": "articles", "kind": "files", "path": root}
    fields.setdefault("api", {"write": True})
    return SourceConfig.model_validate(fields | extra)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def archive(tmp_path: Path) -> Archive:
    return Archive(tmp_path / "data" / "archive")


@pytest.fixture
def root(tmp_path: Path) -> Path:
    path = tmp_path / "articles"
    path.mkdir()
    return path


# --- what may be written ------------------------------------------------------------------


def test_a_source_without_api_write_refuses(tmp_path: Path) -> None:
    source = _source(tmp_path / "s", api={"write": False})
    with pytest.raises(WriteRefused) as caught:
        check_writable(source, "a.md", 10)
    assert (caught.value.status, caught.value.code) == (403, "write_not_allowed")


@pytest.mark.parametrize("path", ["a.md", "b/c.TXT", "d.rst", "e.html", "f.htm", "g.pdf", "h.docx"])
def test_document_suffixes_are_writable(tmp_path: Path, path: str) -> None:
    check_writable(_source(tmp_path / "s"), path, 10)


@pytest.mark.parametrize("path", ["a.py", "a.json", "a", "a.md.exe", ".md"])
def test_other_suffixes_are_refused(tmp_path: Path, path: str) -> None:
    with pytest.raises(WriteRefused) as caught:
        check_writable(_source(tmp_path / "s"), path, 10)
    assert (caught.value.status, caught.value.code) == (415, "unsupported_type")


def test_the_size_limit_is_the_sources(tmp_path: Path) -> None:
    source = _source(tmp_path / "s", max_file_bytes=100)
    check_writable(source, "a.md", 100)
    check_writable(source, "a.md", None)
    with pytest.raises(WriteRefused) as caught:
        check_writable(source, "a.md", 101)
    assert (caught.value.status, caught.value.code) == (413, "too_large")
    check_content(source, "a.md", b"x" * 100)
    with pytest.raises(WriteRefused) as caught:
        check_content(source, "a.md", b"x" * 101)
    assert (caught.value.status, caught.value.code) == (413, "too_large")


@pytest.mark.parametrize(
    ("path", "why"),
    [
        ("drafts/a.md", "`drafts/` is excluded"),
        ("x/drafts/a.md", "`x/drafts/` is excluded"),
        ("node_modules/a.md", "`node_modules/` is excluded"),  # a default exclude
        ("notes.secret.md", "excluded"),
        ("a.txt", "not in `include`"),
    ],
)
def test_a_path_the_source_would_not_index_is_refused(tmp_path: Path, path: str, why: str) -> None:
    source = _source(
        tmp_path / "s", include=["*.md", "x/**", "drafts/**", "node_modules/**"],
        exclude=["drafts/", "*.secret.md"],
    )  # fmt: skip
    with pytest.raises(WriteRefused, match=why) as caught:
        check_writable(source, path, 1)
    assert (caught.value.status, caught.value.code) == (422, "not_indexable")


def test_binary_bytes_in_a_text_document_are_refused(tmp_path: Path) -> None:
    source = _source(tmp_path / "s")
    with pytest.raises(WriteRefused) as caught:
        check_content(source, "a.md", b"text\0more")
    assert (caught.value.status, caught.value.code) == (415, "unsupported_type")
    check_content(source, "a.pdf", b"%PDF-1.7\0binary")  # binary is what a pdf is
    check_content(source, "a.docx", b"PK\3\4\0")
    check_content(source, "a.md", b"x" * 8192 + b"\0")  # past the probe, as the scanner


@pytest.mark.parametrize(
    ("header", "tags"),
    [
        (None, None),
        ("*", {"*"}),
        ('"abc"', {"abc"}),
        ('W/"abc", "def" ,"ghi"', {"abc", "def", "ghi"}),
        ("abc", {"abc"}),
        (" , ", set[str]()),
    ],
)
def test_entity_tags_are_parsed(header: str | None, tags: set[str] | None) -> None:
    parsed = parse_etags(header)
    assert parsed == (None if tags is None else frozenset(tags))


# --- writing ------------------------------------------------------------------------------


def test_a_new_file_is_written_with_its_folders(root: Path, archive: Archive) -> None:
    result = write_document(root, "guides/pumps/a.md", b"# A\n", archive=archive)
    assert (root / "guides" / "pumps" / "a.md").read_bytes() == b"# A\n"
    assert (result.content_hash, result.size) == (_sha(b"# A\n"), 4)
    assert (result.created, result.unchanged, result.previous) == (True, False, None)
    assert not archive.root.exists()  # nothing replaced, nothing archived
    assert sorted(p.name for p in (root / "guides" / "pumps").iterdir()) == ["a.md"]


def test_a_replaced_file_goes_to_the_archive_first(root: Path, archive: Archive) -> None:
    (root / "a.md").write_bytes(b"old")
    os.utime(root / "a.md", (1_700_000_000, 1_700_000_000))
    result = write_document(root, "a.md", b"new", archive=archive)
    assert (root / "a.md").read_bytes() == b"new"
    assert (result.created, result.unchanged) == (False, False)
    assert result.previous is not None
    assert (result.previous.content_hash, result.previous.size) == (_sha(b"old"), 3)
    assert result.previous.modified_at == "2023-11-14T22:13:20.000Z"
    assert archive.path_of(_sha(b"old")).read_bytes() == b"old"
    assert archive.path_of(_sha(b"old")).parent.name == _sha(b"old")[:2]
    assert sorted(p.name for p in root.iterdir()) == ["a.md"]  # no temporary file left


def test_the_same_bytes_change_nothing(root: Path, archive: Archive) -> None:
    (root / "a.md").write_bytes(b"same")
    os.utime(root / "a.md", (1_700_000_000, 1_700_000_000))
    result = write_document(root, "a.md", b"same", archive=archive)
    assert (result.unchanged, result.created, result.previous) == (True, False, None)
    assert (root / "a.md").stat().st_mtime == 1_700_000_000  # not even touched
    assert not archive.root.exists()


def test_the_archive_keeps_the_same_bytes_once(root: Path, archive: Archive) -> None:
    (root / "a.md").write_bytes(b"v1")
    write_document(root, "a.md", b"v2", archive=archive)
    write_document(root, "a.md", b"v1", archive=archive)
    write_document(root, "a.md", b"v2", archive=archive)  # v1 archived again: stored once
    stored = sorted(p.name for p in archive.root.rglob("*") if p.is_file())
    assert stored == sorted([_sha(b"v1"), _sha(b"v2")])


def test_if_match_must_name_the_current_file(root: Path, archive: Archive) -> None:
    (root / "a.md").write_bytes(b"theirs")
    with pytest.raises(WriteRefused) as caught:
        write_document(root, "a.md", b"mine", archive=archive, if_match=frozenset({"stale"}))
    assert (caught.value.status, caught.value.code) == (412, "precondition_failed")
    assert caught.value.etag == f'"{_sha(b"theirs")}"'
    assert (root / "a.md").read_bytes() == b"theirs"
    assert not archive.root.exists()
    matched = frozenset({"other", _sha(b"theirs")})
    write_document(root, "a.md", b"mine", archive=archive, if_match=matched)
    assert (root / "a.md").read_bytes() == b"mine"
    write_document(root, "a.md", b"again", archive=archive, if_match=frozenset({"*"}))
    assert (root / "a.md").read_bytes() == b"again"


def test_if_match_needs_a_file(root: Path, archive: Archive) -> None:
    for tags in ({"*"}, {_sha(b"x")}):
        with pytest.raises(WriteRefused, match="there is no file") as caught:
            write_document(root, "a.md", b"x", archive=archive, if_match=frozenset(tags))
        assert (caught.value.status, caught.value.etag) == (412, None)
    assert not (root / "a.md").exists()


def test_if_none_match_star_only_creates(root: Path, archive: Archive) -> None:
    star = frozenset({"*"})
    write_document(root, "a.md", b"first", archive=archive, if_none_match=star)
    with pytest.raises(WriteRefused) as caught:
        write_document(root, "a.md", b"second", archive=archive, if_none_match=star)
    assert (caught.value.status, caught.value.etag) == (412, f'"{_sha(b"first")}"')
    with pytest.raises(WriteRefused):
        write_document(
            root, "a.md", b"second", archive=archive, if_none_match=frozenset({_sha(b"first")})
        )
    write_document(root, "a.md", b"second", archive=archive, if_none_match=frozenset({"other"}))
    assert (root / "a.md").read_bytes() == b"second"


def test_a_symbolic_link_on_the_way_is_never_followed(
    tmp_path: Path, root: Path, archive: Archive
) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "a.md").write_bytes(b"secret")
    (root / "out").symlink_to(outside)
    (root / "link.md").symlink_to(outside / "a.md")
    with pytest.raises(WriteRefused, match="`out` is a symbolic link") as caught:
        write_document(root, "out/a.md", b"x", archive=archive)
    assert (caught.value.status, caught.value.code) == (400, "invalid_path")
    with pytest.raises(WriteRefused, match=r"`link\.md` is a symbolic link"):
        write_document(root, "link.md", b"x", archive=archive)
    assert (outside / "a.md").read_bytes() == b"secret"
    assert (root / "link.md").is_symlink()


@pytest.mark.parametrize("step", ["_current", "_hash"])
def test_a_file_swapped_for_a_link_after_the_check_is_refused_as_a_link(
    tmp_path: Path, root: Path, archive: Archive, monkeypatch: pytest.MonkeyPatch, step: str
) -> None:
    # The swap after `_current` hits the hash, the one after `_hash` the copy into the archive.
    outside = tmp_path / "secret.md"
    outside.write_bytes(b"secret")
    (root / "a.md").write_bytes(b"old")
    real = getattr(writes, step)

    def then_swap(dir_fd: int, *args: Any) -> Any:
        result = real(dir_fd, *args)
        os.unlink("a.md", dir_fd=dir_fd)
        os.symlink(outside, "a.md", dir_fd=dir_fd)
        return result

    monkeypatch.setattr(writes, step, then_swap)
    with pytest.raises(WriteRefused, match=r"`a\.md` is a symbolic link") as caught:
        write_document(root, "a.md", b"new", archive=archive)
    assert (caught.value.status, caught.value.code) == (400, "invalid_path")
    assert outside.read_bytes() == b"secret"
    assert not archive.root.exists() or not any(archive.root.rglob("*"))


def test_a_file_where_a_folder_should_be_is_a_conflict(root: Path, archive: Archive) -> None:
    (root / "a.md").write_bytes(b"x")
    (root / "dir.md").mkdir()
    with pytest.raises(WriteRefused, match=r"`a\.md` is a file, not a folder") as caught:
        write_document(root, "a.md/b.md", b"x", archive=archive)
    assert (caught.value.status, caught.value.code) == (409, "path_conflict")
    with pytest.raises(WriteRefused, match="is a folder") as caught:
        write_document(root, "dir.md", b"x", archive=archive)
    assert (caught.value.status, caught.value.code) == (409, "path_conflict")


def test_a_name_too_long_is_refused(root: Path, archive: Archive) -> None:
    with pytest.raises(WriteRefused, match="too long") as caught:
        write_document(root, "x" * 300 + "/a.md", b"x", archive=archive)
    assert caught.value.status == 400
    with pytest.raises(WriteRefused, match="too long"):
        write_document(root, "x" * 300 + ".md", b"x", archive=archive)


def test_a_missing_source_folder_is_not_created(tmp_path: Path, archive: Archive) -> None:
    gone = tmp_path / "unmounted"
    with pytest.raises(FileNotFoundError):
        write_document(gone, "a.md", b"x", archive=archive)
    assert not gone.exists()


@pytest.mark.parametrize("failing", [1, 2])  # 1: copying into the archive, 2: the new file
def test_a_failed_write_leaves_the_old_file_and_no_temporary_one(
    root: Path, monkeypatch: pytest.MonkeyPatch, failing: int
) -> None:
    (root / "a.md").write_bytes(b"old")
    archive = Archive(root.parent / "arch")
    real_fsync = os.fsync
    calls = 0

    def fsync(fd: int) -> None:
        nonlocal calls
        calls += 1
        if calls == failing:
            raise OSError(28, "No space left on device")
        real_fsync(fd)

    monkeypatch.setattr(writes.os, "fsync", fsync)
    with pytest.raises(OSError, match="No space left"):
        write_document(root, "a.md", b"new", archive=archive)
    assert (root / "a.md").read_bytes() == b"old"
    assert sorted(p.name for p in root.iterdir()) == ["a.md"]
    kept = [p.name for p in archive.root.rglob("*") if p.is_file()]
    assert kept == ([] if failing == 1 else [_sha(b"old")])


def test_the_new_file_and_its_folder_reach_the_disk(
    root: Path, archive: Archive, monkeypatch: pytest.MonkeyPatch
) -> None:
    synced: list[str] = []
    real_fsync = os.fsync

    def fsync(fd: int) -> None:
        mode = os.fstat(fd).st_mode
        synced.append("folder" if stat.S_ISDIR(mode) else "file")
        real_fsync(fd)

    monkeypatch.setattr(writes.os, "fsync", fsync)
    write_document(root, "a.md", b"x", archive=archive)
    assert synced == ["file", "folder"]  # the rename is durable, not only the bytes


def test_the_temporary_file_is_one_no_loader_reads(root: Path, archive: Archive) -> None:
    from rag.ingest.scanner import scan

    (root / f"{writes._TEMP_PREFIX}0123abcd").write_bytes(b"# half a doc")  # pyright: ignore[reportPrivateUsage]
    (root / "a.md").write_bytes(b"# A")
    scanned = scan(_source(root))
    assert [f.path for f in scanned.files] == ["a.md"]
    assert [s.reason for s in scanned.skipped] == ["unsupported"]


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes anywhere")
def test_a_folder_it_cannot_write_is_an_os_error(root: Path, archive: Archive) -> None:
    (root / "closed").mkdir()
    (root / "closed").chmod(0o500)
    try:
        with pytest.raises(PermissionError):
            write_document(root, "closed/a.md", b"x", archive=archive)
    finally:
        (root / "closed").chmod(0o700)


# --- touching a file for a retry ----------------------------------------------------------


def test_touch_sets_the_mtime_and_keeps_the_bytes(root: Path) -> None:
    (root / "d").mkdir()
    (root / "d" / "a.pdf").write_bytes(b"pdf")
    touch_document(root, "d/a.pdf", 1_900_000_000.5)
    assert (root / "d" / "a.pdf").stat().st_mtime == 1_900_000_000.5
    assert (root / "d" / "a.pdf").read_bytes() == b"pdf"


def test_touch_never_follows_a_link_and_creates_nothing(tmp_path: Path, root: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "a.pdf").write_bytes(b"x")
    os.utime(outside / "a.pdf", (1_700_000_000, 1_700_000_000))
    (root / "out").symlink_to(outside)
    (root / "link.pdf").symlink_to(outside / "a.pdf")
    for path in ("out/a.pdf", "link.pdf"):
        with pytest.raises(WriteRefused, match="symbolic link") as caught:
            touch_document(root, path, 1_900_000_000)
        assert caught.value.status == 400
    assert (outside / "a.pdf").stat().st_mtime == 1_700_000_000
    with pytest.raises(WriteRefused, match="not there any more") as caught:
        touch_document(root, "gone.pdf", 1_900_000_000)
    assert (caught.value.status, caught.value.code) == (409, "not_failed")
    with pytest.raises(FileNotFoundError):
        touch_document(root, "new/a.pdf", 1_900_000_000)
    assert not (root / "new").exists()


# --- the archive and removing a file ------------------------------------------------------


def test_the_archive_gives_back_checked_bytes(tmp_path: Path, archive: Archive) -> None:
    (tmp_path / "v.md").write_bytes(b"version one")
    with open(tmp_path / "v.md", "rb") as f:
        content_hash, _ = archive.store(f.fileno())
    assert archive.read(content_hash, limit=100) == b"version one"
    assert archive.read(_sha(b"never stored"), limit=100) is None
    with pytest.raises(WriteRefused) as caught:
        archive.read(content_hash, limit=5)
    assert (caught.value.status, caught.value.code) == (413, "too_large")
    archive.path_of(content_hash).write_bytes(b"version two")  # damaged on disk
    assert archive.read(content_hash, limit=100) is None


def test_the_archive_never_reads_through_a_link(
    tmp_path: Path, archive: Archive, caplog: pytest.LogCaptureFixture
) -> None:
    secret = tmp_path / "secret.md"
    secret.write_bytes(b"secret")
    target = archive.path_of(_sha(b"secret"))
    target.parent.mkdir(parents=True)
    target.symlink_to(secret)
    assert archive.read(_sha(b"secret"), limit=100) is None
    assert "are a symbolic link; not read" in caplog.text


@pytest.mark.parametrize("bad", ["../../etc/passwd", "AB" * 32, "ab" * 31, ""])
def test_the_archive_takes_only_a_sha256(archive: Archive, bad: str) -> None:
    with pytest.raises(ValueError, match="not a sha256"):
        archive.read(bad, limit=100)
    with pytest.raises(ValueError, match="not a sha256"):
        archive.remove(bad)


def test_removing_from_the_archive_drops_the_bytes_and_an_empty_folder(
    tmp_path: Path, archive: Archive
) -> None:
    (tmp_path / "v.md").write_bytes(b"v")
    with open(tmp_path / "v.md", "rb") as f:
        content_hash, _ = archive.store(f.fileno())
    assert archive.remove(content_hash) is True
    assert not archive.path_of(content_hash).parent.exists()
    assert archive.remove(content_hash) is False


def test_a_removed_document_is_archived_recorded_then_deleted(root: Path, archive: Archive) -> None:
    (root / "d").mkdir()
    (root / "d" / "old.md").write_bytes(b"old text")
    seen: list[bool] = []

    def record(version: Any) -> None:
        seen.append((root / "d" / "old.md").exists())  # still there while it is recorded
        assert archive.read(version.content_hash, limit=100) == b"old text"

    previous = remove_document(
        root, "d/old.md", archive=archive, expected=_sha(b"old text"), record=record
    )
    assert previous is not None
    assert (previous.content_hash, previous.size) == (_sha(b"old text"), 8)
    assert seen == [True]
    assert not (root / "d" / "old.md").exists()
    assert (root / "d").is_dir()  # the folder stays


def test_a_document_that_changed_is_kept(root: Path, archive: Archive) -> None:
    (root / "old.md").write_bytes(b"edited by hand")
    recorded: list[Any] = []
    with pytest.raises(WriteRefused, match="has changed since the request") as caught:
        remove_document(
            root, "old.md", archive=archive, expected=_sha(b"old"), record=recorded.append
        )
    assert (caught.value.status, caught.value.code) == (412, "precondition_failed")
    assert (root / "old.md").read_bytes() == b"edited by hand"
    assert recorded == []


def test_a_document_that_went_away_is_nothing_to_remove(root: Path, archive: Archive) -> None:
    recorded: list[Any] = []
    for path in ("gone.md", "no/folder/gone.md"):
        assert (
            remove_document(root, path, archive=archive, expected="x", record=recorded.append)
            is None
        )
    assert recorded == []
    assert not (root / "no").exists()


def test_removing_from_a_missing_source_folder_is_an_error(
    tmp_path: Path, archive: Archive
) -> None:
    with pytest.raises(FileNotFoundError, match="source folder is not there"):
        remove_document(tmp_path / "unmounted", "a.md", archive=archive, expected="x", record=print)


def test_removing_never_follows_a_link(tmp_path: Path, root: Path, archive: Archive) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "a.md").write_bytes(b"secret")
    (root / "out").symlink_to(outside)
    (root / "link.md").symlink_to(outside / "a.md")
    for path in ("out/a.md", "link.md"):
        with pytest.raises(WriteRefused, match="symbolic link") as caught:
            remove_document(root, path, archive=archive, expected=_sha(b"secret"), record=print)
        assert caught.value.status == 400
    assert (outside / "a.md").read_bytes() == b"secret"


def test_a_failed_record_leaves_the_document(root: Path, archive: Archive) -> None:
    (root / "old.md").write_bytes(b"old")

    def record(version: Any) -> None:
        raise RuntimeError("api.db is locked")

    with pytest.raises(RuntimeError):
        remove_document(root, "old.md", archive=archive, expected=_sha(b"old"), record=record)
    assert (root / "old.md").read_bytes() == b"old"


def test_a_document_that_changed_while_it_was_copied_is_kept(
    root: Path, archive: Archive, monkeypatch: pytest.MonkeyPatch
) -> None:
    (root / "old.md").write_bytes(b"old")
    real = writes._archive

    def edited_meanwhile(dir_fd: int, name: str, *args: Any) -> Any:
        (root / "old.md").write_bytes(b"edited")
        return real(dir_fd, name, *args)

    monkeypatch.setattr(writes, "_archive", edited_meanwhile)
    recorded: list[Any] = []
    with pytest.raises(WriteRefused, match="has changed"):
        remove_document(
            root, "old.md", archive=archive, expected=_sha(b"old"), record=recorded.append
        )
    assert (root / "old.md").read_bytes() == b"edited"
    assert recorded == []
