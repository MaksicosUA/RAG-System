"""Paths of documents in the REST API (ADR-014): they never leave their source."""

import os
import unicodedata
from pathlib import Path

import pytest

from rag.api.paths import PathRefused, check_no_symlink, document_path


@pytest.mark.parametrize(
    ("raw", "path"),
    [
        ("a.md", "a.md"),
        ("docs/guide/a.md", "docs/guide/a.md"),
        ("./docs//a.md/", "docs/a.md"),  # empty segments and "." are dropped, as ingest does
        ("a\\b.md", "a\\b.md"),  # an ordinary character on Linux, not a separator
        ("..a/b..md", "..a/b..md"),  # dots inside a name are fine
        (unicodedata.normalize("NFD", "café.md"), unicodedata.normalize("NFC", "café.md")),
    ],
)
def test_a_relative_path_is_normalized(raw: str, path: str) -> None:
    assert document_path(raw) == path


@pytest.mark.parametrize(
    ("raw", "why"),
    [
        ("", "empty"),
        (".", "empty"),
        ("/", "absolute"),
        ("/etc/passwd", "absolute"),
        ("..", "`..`"),
        ("../secret.md", "`..`"),
        ("docs/../../secret.md", "`..`"),
        ("docs/..", "`..`"),
        ("a\x00b.md", "control character"),
        ("a\nb.md", "control character"),
        ("a\x7fb.md", "control character"),
    ],
)
def test_a_path_out_of_the_source_is_refused(raw: str, why: str) -> None:
    with pytest.raises(PathRefused, match=why):
        document_path(raw)


def test_parts_that_do_not_exist_are_fine(tmp_path: Path) -> None:
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "a.md").write_text("a")
    check_no_symlink(tmp_path, "docs/a.md")
    check_no_symlink(tmp_path, "docs/new/b.md")
    check_no_symlink(tmp_path, "docs/a.md/b.md")  # a file where a folder would be


def test_a_symbolic_link_on_the_way_is_refused(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.md").write_text("s")
    root = tmp_path / "root"
    (root / "docs").mkdir(parents=True)
    (root / "docs" / "out").symlink_to(outside)
    (root / "link.md").symlink_to(outside / "secret.md")
    (root / "dangling.md").symlink_to(tmp_path / "nowhere.md")
    with pytest.raises(PathRefused, match="`docs/out` is a symbolic link"):
        check_no_symlink(root, "docs/out/secret.md")
    with pytest.raises(PathRefused, match=r"`link\.md` is a symbolic link"):
        check_no_symlink(root, "link.md")
    with pytest.raises(PathRefused, match=r"`dangling\.md` is a symbolic link"):
        check_no_symlink(root, "dangling.md")


def test_a_name_too_long_is_refused(tmp_path: Path) -> None:
    with pytest.raises(PathRefused, match="too long"):
        check_no_symlink(tmp_path, "x" * 300 + ".md")


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads any folder")
def test_a_folder_it_cannot_search_is_an_os_error(tmp_path: Path) -> None:
    closed = tmp_path / "closed"
    closed.mkdir()
    closed.chmod(0)
    try:
        with pytest.raises(PermissionError):
            check_no_symlink(tmp_path, "closed/a.md")
    finally:
        closed.chmod(0o700)
