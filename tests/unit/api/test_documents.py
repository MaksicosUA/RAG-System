"""The status of documents (ADR-014, TS§11.5): files compared with the manifest."""

import os
from pathlib import Path

import pytest

from rag.api.documents import (
    OnDisk,
    describe,
    disk_entry,
    file_hash,
    last_run,
    on_disk,
    source_documents,
    source_ids,
)
from rag.core.config import SourceConfig
from rag.core.ids import sha256_hex
from rag.ingest.manifest import DocRow, JobRow
from rag.ingest.scanner import scan

T0 = 1_796_000_000.0  # 2026-11-30T00:53:20Z


def row(
    path: str = "a.md",
    *,
    status: str = "ok",
    content: bytes = b"# A\n",
    mtime: float = T0,
    size: int | None = None,
    indexed: bool = True,
    source: str = "notes",
) -> DocRow:
    return DocRow(
        doc_id=f"{source}:{path}",
        source_id=source,
        path=path,
        doc_type="markdown",
        content_hash=sha256_hex(content),
        mtime=mtime,
        size=len(content) if size is None else size,
        chunk_count=3,
        bm25_terms=5,
        indexed_at="2026-11-30T01:00:00Z" if indexed else None,
        status=status,  # type: ignore[arg-type]
        error="LoaderError: broken" if status == "error" else None,
    )


def job(started: str, finished: str | None) -> JobRow:
    status = "running" if finished is None else "ok"
    return JobRow("j", None, None, status, started, finished, {}, None)


def write(path: Path, content: bytes, mtime: float = T0) -> OnDisk:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    os.utime(path, (mtime, mtime))
    return OnDisk(path, len(content), mtime)


def source(root: Path, **extra: object) -> SourceConfig:
    root.mkdir(exist_ok=True)
    return SourceConfig.model_validate({"id": "notes", "kind": "files", "path": root, **extra})


# --- one document ------------------------------------------------------------------------


def test_neither_a_file_nor_a_document_is_missing() -> None:
    info = describe("notes", "a.md", None, None, None)
    assert (info.status, info.in_index, info.chunks, info.content_hash) == (
        "missing", False, 0, None,
    )  # fmt: skip
    assert (info.size, info.modified_at, info.indexed_at, info.error) == (None, None, None, None)


def test_an_unchanged_file_is_indexed_without_reading_it(tmp_path: Path) -> None:
    disk = OnDisk(tmp_path / "gone.md", 4, T0)  # reading it would fail: it is not there
    info = describe("notes", "a.md", disk, row(), None)
    assert (info.status, info.content_hash) == ("indexed", sha256_hex(b"# A\n"))
    assert (info.in_index, info.chunks, info.indexed_at) == (True, 3, "2026-11-30T01:00:00Z")
    assert (info.size, info.modified_at, info.doc_type) == (4, "2026-11-30T00:53:20Z", "markdown")


def test_a_file_touched_without_a_change_is_indexed(tmp_path: Path) -> None:
    disk = write(tmp_path / "a.md", b"# A\n", mtime=T0 + 60)
    info = describe("notes", "a.md", disk, row(), None)
    assert (info.status, info.content_hash) == ("indexed", sha256_hex(b"# A\n"))


def test_a_changed_file_is_pending_with_its_new_hash(tmp_path: Path) -> None:
    disk = write(tmp_path / "a.md", b"# A, edited\n", mtime=T0 + 60)
    info = describe("notes", "a.md", disk, row(), None)
    assert (info.status, info.content_hash) == ("pending", sha256_hex(b"# A, edited\n"))
    assert info.in_index  # the old version is still searched


def test_a_changed_file_that_cannot_be_read_is_pending(tmp_path: Path) -> None:
    disk = OnDisk(tmp_path / "gone.md", 99, T0 + 60)
    info = describe("notes", "a.md", disk, row(), None)
    assert (info.status, info.content_hash) == ("pending", None)


def test_a_new_file_is_pending_and_hashed_only_when_asked(tmp_path: Path) -> None:
    disk = write(tmp_path / "b.md", b"# B\n")
    listed = describe("notes", "b.md", disk, None, None)
    alone = describe("notes", "b.md", disk, None, None, hash_new=True)
    assert (listed.status, listed.content_hash, listed.in_index) == ("pending", None, False)
    assert (alone.status, alone.content_hash) == ("pending", sha256_hex(b"# B\n"))


def test_a_failed_file_is_an_error_until_it_changes(tmp_path: Path) -> None:
    disk = write(tmp_path / "c.pdf", b"not a pdf", mtime=T0)
    failed = row("c.pdf", status="error", indexed=False, content=b"")
    seen = T0 + 10  # the last ingest run ended after the file was written
    info = describe("notes", "c.pdf", disk, failed, seen, hash_new=True)
    assert (info.status, info.error) == ("error", "LoaderError: broken")
    assert (info.content_hash, info.in_index, info.chunks) == (sha256_hex(b"not a pdf"), False, 0)
    assert describe("notes", "c.pdf", disk, failed, seen).content_hash is None  # in a list
    fixed = write(tmp_path / "c.pdf", b"%PDF-1.7 fixed", mtime=T0 + 20)
    again = describe("notes", "c.pdf", fixed, failed, seen)
    assert (again.status, again.error) == ("pending", "LoaderError: broken")  # the last error
    assert describe("notes", "c.pdf", disk, failed, None).status == "error"  # no run known


def test_a_failed_new_version_keeps_the_old_one_searchable(tmp_path: Path) -> None:
    disk = write(tmp_path / "a.md", b"# A, broken\n", mtime=T0 + 60)
    failed = row(status="error")  # the ingest keeps the indexed version's row, marked error
    info = describe("notes", "a.md", disk, failed, T0 + 70)
    assert (info.status, info.in_index, info.chunks) == ("error", True, 3)


def test_a_document_whose_file_is_gone_is_pending(tmp_path: Path) -> None:
    info = describe("notes", "a.md", None, row(), None)
    assert (info.status, info.in_index, info.size) == ("pending", True, None)


def test_a_skipped_file_is_skipped_or_pending_if_still_indexed(tmp_path: Path) -> None:
    disk = OnDisk(tmp_path / "a.md", 5_000_000, T0, "too_large")
    alone = describe("notes", "a.md", disk, None, None, hash_new=True)
    assert (alone.status, alone.skip_reason, alone.content_hash, alone.size) == (
        "skipped", "too_large", None, 5_000_000,
    )  # fmt: skip
    still = describe("notes", "a.md", disk, row(), None)
    assert (still.status, still.skip_reason, still.in_index) == ("pending", "too_large", True)


def test_a_source_no_longer_configured_is_read_from_the_manifest() -> None:
    def info(r: DocRow | None) -> tuple[str, str | None, int | None]:
        got = describe("old", "a.md", None, r, None, configured=False)
        return got.status, got.content_hash, got.size

    assert info(row(source="old")) == ("indexed", None, None)
    assert info(row(source="old", status="error")) == ("error", None, None)
    assert info(None) == ("missing", None, None)


# --- the last run ------------------------------------------------------------------------


def test_the_last_run_is_its_end_or_its_start_while_it_runs() -> None:
    base = 1_796_947_200.0  # 2026-12-11T00:00:00Z
    assert last_run(None) is None
    assert last_run(job("2026-12-11T00:00:00Z", "2026-12-11T00:00:05Z")) == base + 5 + 1
    assert last_run(job("2026-12-11T00:00:00Z", None)) == base + 1
    assert last_run(job("2026-12-11T00:00:00", "2026-12-11T00:00:05")) == base + 5 + 1  # UTC
    assert last_run(job("2026-12-11T02:00:00+02:00", None)) == base + 1
    assert last_run(job("yesterday", None)) is None


# --- the disk ----------------------------------------------------------------------------


def test_file_hash_reads_bytes_but_never_through_a_link(tmp_path: Path) -> None:
    (tmp_path / "a.md").write_bytes(b"\x00\xffbytes")
    (tmp_path / "link.md").symlink_to(tmp_path / "a.md")
    assert file_hash(tmp_path / "a.md") == sha256_hex(b"\x00\xffbytes")
    assert file_hash(tmp_path / "link.md") is None
    assert file_hash(tmp_path / "gone.md") is None
    assert file_hash(tmp_path) is None  # a folder


def test_on_disk_has_indexable_and_skipped_files_but_no_pruned_folders(tmp_path: Path) -> None:
    src = source(tmp_path / "notes", max_file_bytes=100)
    root = src.path
    write(root / "a.md", b"# A\n")
    write(root / "big.md", b"x" * 200)
    write(root / "logo.png", b"png")
    write(root / "node_modules" / "x.md", b"# X\n")
    (root / "link.md").symlink_to(root / "a.md")
    (root / "outside").symlink_to(tmp_path)  # a linked folder is pruned, not a document
    files = on_disk(src, scan(src))
    assert {p: d.skipped for p, d in files.items()} == {
        "a.md": None, "big.md": "too_large", "logo.png": "excluded", "link.md": "symlink",
    }  # fmt: skip
    assert (files["big.md"].size, files["a.md"].size, files["a.md"].mtime) == (200, 4, T0)


def test_a_skipped_file_that_went_away_is_left_out(tmp_path: Path) -> None:
    src = source(tmp_path / "notes")
    write(src.path / "logo.png", b"png")
    scanned = scan(src)
    (src.path / "logo.png").unlink()
    assert on_disk(src, scanned) == {}


def test_disk_entry_finds_a_file_under_a_pruned_folder(tmp_path: Path) -> None:
    src = source(tmp_path / "notes")
    write(src.path / "a.md", b"# A\n")
    write(src.path / "node_modules" / "pkg" / "x.md", b"# X\n")
    (src.path / "docs").mkdir()
    scanned = scan(src)
    entry = disk_entry(src, scanned, "a.md")
    assert entry is not None and entry.skipped is None
    pruned = disk_entry(src, scanned, "node_modules/pkg/x.md")
    assert pruned is not None and (pruned.skipped, pruned.size) == ("excluded", 4)
    assert disk_entry(src, scanned, "node_modules/pkg/none.md") is None
    assert disk_entry(src, scanned, "node_modules") is None  # a folder is not a document
    assert disk_entry(src, scanned, "node_modules/pkg") is None
    assert disk_entry(src, scanned, "docs") is None
    assert disk_entry(src, scanned, "none.md") is None


# --- a source ----------------------------------------------------------------------------


def test_a_source_lists_its_files_and_its_documents_by_path(tmp_path: Path) -> None:
    src = source(tmp_path / "notes")
    write(src.path / "a.md", b"# A\n")
    write(src.path / "docs" / "b.md", b"# B\n")
    write(src.path / "docsx" / "c.md", b"# C\n")
    rows = [row("a.md"), row("gone.md"), row("a.md", source="other")]
    listed = source_documents("notes", src, rows, None, scan)
    assert [(d.path, d.status) for d in listed] == [
        ("a.md", "indexed"), ("docs/b.md", "pending"), ("docsx/c.md", "pending"),
        ("gone.md", "pending"),
    ]  # fmt: skip
    under = source_documents("notes", src, rows, None, scan, prefix="docs")
    assert [d.path for d in under] == ["docs/b.md"]  # a folder, not a string prefix
    assert [d.path for d in source_documents("notes", src, rows, None, scan, "a.md")] == ["a.md"]


def test_a_source_no_longer_configured_lists_its_documents(tmp_path: Path) -> None:
    rows = [row("b.md", source="old"), row("a.md", source="old", status="error"), row("a.md")]
    listed = source_documents("old", None, rows, None, scan)
    assert [(d.path, d.status) for d in listed] == [("a.md", "error"), ("b.md", "indexed")]


def test_source_ids_are_sorted_with_the_ones_only_the_manifest_has(tmp_path: Path) -> None:
    sources = [source(tmp_path / "z").model_copy(update={"id": "zeta"}), source(tmp_path / "n")]
    assert source_ids(sources, [row(source="old"), row(source="notes")]) == [
        "notes", "old", "zeta",
    ]  # fmt: skip


@pytest.mark.parametrize("mtime", [T0, T0 + 0.25])
def test_the_modification_time_is_utc_to_the_second(tmp_path: Path, mtime: float) -> None:
    disk = write(tmp_path / "a.md", b"# A\n", mtime=mtime)
    assert describe("notes", "a.md", disk, None, None).modified_at == "2026-11-30T00:53:20Z"
