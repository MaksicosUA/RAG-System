import os
import unicodedata
from pathlib import Path

import pytest

from rag.core.config import SourceConfig
from rag.core.errors import SourceError
from rag.ingest.scanner import MINIFIED_LINE_CHARS, ScanResult, scan

FIXTURE_REPO = Path(__file__).parents[2] / "fixtures" / "corpus" / "repo"


def _tree(root: Path, files: dict[str, bytes | str]) -> Path:
    for rel, content in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, str):
            path.write_text(content)
        else:
            path.write_bytes(content)
    return root


def _source(root: Path, **over: object) -> SourceConfig:
    return SourceConfig.model_validate({"id": "s", "kind": "repo", "path": root, **over})


def _reasons(result: ScanResult) -> dict[str, str]:
    return {s.path: s.reason for s in result.skipped}


def _paths(result: ScanResult) -> list[str]:
    return [f.path for f in result.files]


# --- one test per check (TS§5.1) ----------------------------------------------------------


def test_include(tmp_path: Path) -> None:
    root = _tree(tmp_path, {"a.md": "x", "b.py": "x", "d/c.md": "x"})
    result = scan(_source(root, include=["**/*.md"]))
    assert _paths(result) == ["a.md", "d/c.md"]
    assert _reasons(result)["b.py"] == "not_included"


def test_default_and_source_excludes(tmp_path: Path) -> None:
    root = _tree(
        tmp_path,
        {"node_modules/x/i.js": "x", "uv.lock": "x", "app.min.js": "x", "keep.py": "x",
         "secret/plan.md": "x", "nested/dist/out.py": "x"},
    )  # fmt: skip
    result = scan(_source(root, exclude=["secret/**"]))
    assert _paths(result) == ["keep.py"]
    reasons = _reasons(result)
    assert reasons["node_modules/"] == "excluded"  # a pruned directory, not its files
    assert "node_modules/x/i.js" not in reasons
    assert reasons["nested/dist/"] == "excluded"  # directory patterns apply at any depth
    assert reasons["uv.lock"] == reasons["app.min.js"] == "excluded"
    assert reasons["secret/"] == "excluded"  # "secret/**" prunes the whole directory


def test_gitignore_at_every_level_with_negation(tmp_path: Path) -> None:
    root = _tree(
        tmp_path,
        {
            ".gitignore": "*.log\n!keep.log\ngenerated/\n",
            "a.log": "x", "keep.log": "x", "generated/g.py": "x", "src/ok.py": "x",
            "src/.gitignore": "tmp_*.py\n!tmp_keep.py\n",
            "src/tmp_1.py": "x", "src/tmp_keep.py": "x", "other/tmp_1.py": "x",
        },
    )  # fmt: skip
    result = scan(_source(root), supports=lambda p: p.suffix in {".py", ".log"})
    assert _paths(result) == ["keep.log", "other/tmp_1.py", "src/ok.py", "src/tmp_keep.py"]
    reasons = _reasons(result)
    assert reasons["a.log"] == "gitignored"
    assert reasons["generated/"] == "gitignored"
    assert reasons["src/tmp_1.py"] == "gitignored"  # nested .gitignore applies under src/ only


def test_deeper_gitignore_can_re_include(tmp_path: Path) -> None:
    root = _tree(
        tmp_path,
        {".gitignore": "*.log\n", "a.log": "x", "src/.gitignore": "!keep.log\n",
         "src/keep.log": "x", "src/drop.log": "x"},
    )  # fmt: skip
    result = scan(_source(root), supports=lambda p: p.suffix == ".log")
    assert _paths(result) == ["src/keep.log"]  # last matching rule wins across files
    assert _reasons(result)["src/drop.log"] == "gitignored"


def test_gitignore_is_ignored_when_disabled(tmp_path: Path) -> None:
    root = _tree(tmp_path, {".gitignore": "*.py\n", "a.py": "x"})
    result = scan(_source(root, respect_gitignore=False), supports=lambda p: p.suffix == ".py")
    assert _paths(result) == ["a.py"]


def test_the_repo_info_exclude_hides_local_files(tmp_path: Path) -> None:
    """ADR-010: files kept out of git by `.git/info/exclude` stay out of the index too."""
    root = _tree(
        tmp_path,
        {".git/info/exclude": "# local\nNOTES.md\n.agent/\n", ".gitignore": "!keep.md\n",
         "NOTES.md": "x", ".agent/rules.md": "x", "keep.md": "x", "src/NOTES.md": "x",
         "README.md": "x"},
    )  # fmt: skip
    (root / ".git" / "info" / "exclude").write_text("NOTES.md\n.agent/\nkeep.md\n")
    result = scan(_source(root), supports=lambda p: p.suffix == ".md")
    assert _paths(result) == ["README.md", "keep.md"]  # a .gitignore can re-include, as in git
    reasons = _reasons(result)
    assert reasons["NOTES.md"] == reasons["src/NOTES.md"] == "gitignored"
    assert reasons[".agent/"] == "gitignored"
    disabled = scan(_source(root, respect_gitignore=False), supports=lambda p: p.suffix == ".md")
    assert "NOTES.md" in _paths(disabled)


def test_a_linked_worktree_reads_the_shared_info_exclude(tmp_path: Path) -> None:
    """In a worktree `.git` is a file `gitdir: …/.git/worktrees/<name>`; `commondir` leads to
    the main `.git`, whose `info/exclude` is shared by every worktree."""
    main_git = tmp_path / "main" / ".git"
    _tree(main_git, {"info/exclude": "LOCAL.md\n", "worktrees/w/commondir": "../..\n"})
    root = _tree(tmp_path / "w", {"LOCAL.md": "x", "a.md": "x",
                                  ".git": f"gitdir: {main_git / 'worktrees' / 'w'}\n"})  # fmt: skip
    result = scan(_source(root), supports=lambda p: p.suffix == ".md")
    assert _paths(result) == ["a.md"]
    assert _reasons(result)["LOCAL.md"] == "gitignored"


@pytest.mark.parametrize(
    "dotgit",
    [
        None,  # not a repository
        "gitdir: nowhere\n",  # a broken link
        "something else\n",  # not a gitdir file
    ],
)
def test_without_an_info_exclude_nothing_more_is_skipped(
    tmp_path: Path, dotgit: str | None
) -> None:
    root = _tree(tmp_path, {"LOCAL.md": "x"})
    if dotgit is not None:
        (root / ".git").write_text(dotgit)
    assert _paths(scan(_source(root), supports=lambda p: p.suffix == ".md")) == ["LOCAL.md"]


def test_too_large(tmp_path: Path) -> None:
    root = _tree(tmp_path, {"big.py": "x" * 101, "small.py": "x" * 100})
    result = scan(_source(root, max_file_bytes=100))
    assert _paths(result) == ["small.py"]
    assert _reasons(result)["big.py"] == "too_large"


def test_binary_except_pdf_and_docx(tmp_path: Path) -> None:
    root = _tree(
        tmp_path,
        {"blob.py": b"ok\x00ok", "late.py": b"x" * 9000 + b"\x00", "doc.pdf": b"%PDF\x00",
         "w.docx": b"PK\x00"},
    )  # fmt: skip
    result = scan(_source(root))
    assert _reasons(result)["blob.py"] == "binary"
    assert "late.py" in _paths(result)  # NUL after the first 8 KiB is not looked at
    assert {"doc.pdf", "w.docx"} <= set(_paths(result))


def test_minified_only_for_js_css_json(tmp_path: Path) -> None:
    long = "a" * (MINIFIED_LINE_CHARS + 1)
    root = _tree(
        tmp_path,
        {"b.js": long, "s.css": long, "d.json": long, "ok.js": "a" * MINIFIED_LINE_CHARS,
         "long.py": long},
    )  # fmt: skip
    result = scan(_source(root))
    reasons = _reasons(result)
    assert reasons["b.js"] == reasons["s.css"] == reasons["d.json"] == "minified"
    assert {"ok.js", "long.py"} <= set(_paths(result))


def test_minified_counts_unicode_characters_not_utf8_bytes(tmp_path: Path) -> None:
    # Found by the tester: 3000 times "界" is 9000 UTF-8 bytes but only 3000 characters.
    root = _tree(tmp_path, {"unicode.js": "界" * 3000, "long.js": "界" * (MINIFIED_LINE_CHARS + 1)})
    result = scan(_source(root))
    assert "unicode.js" in _paths(result)
    assert _reasons(result)["long.js"] == "minified"


@pytest.mark.parametrize("ending", ["\n", "\r\n", "\r"])
def test_minified_threshold_excludes_the_line_ending(tmp_path: Path, ending: str) -> None:
    # Found by the tester: exactly MINIFIED_LINE_CHARS characters plus a line ending is fine.
    root = _tree(tmp_path, {"boundary.js": ("a" * MINIFIED_LINE_CHARS + ending) * 2})
    result = scan(_source(root))
    assert "boundary.js" in _paths(result)


@pytest.mark.parametrize(
    ("name", "reason"), [("bom.js", None), ("bom.json", None), ("bom.css", "unsupported")]
)
def test_minified_ignores_a_leading_bom_like_the_loaders(
    tmp_path: Path, name: str, reason: str | None
) -> None:
    # Found in review: the loaders drop a leading BOM, so it is not the 5001st character.
    # CSS has no loader: it passes the minified check and is skipped by the next one.
    bom = b"\xef\xbb\xbf"
    root = _tree(
        tmp_path,
        {
            name: bom + b"a" * MINIFIED_LINE_CHARS + b"\n",
            "long" + name: bom + b"a" * (MINIFIED_LINE_CHARS + 1),
        },
    )
    result = scan(_source(root))
    assert _reasons(result).get(name) == reason
    assert _reasons(result)["long" + name] == "minified"


def test_lone_cr_splits_lines_like_the_loaders(tmp_path: Path) -> None:
    half = "a" * (MINIFIED_LINE_CHARS - 1)
    root = _tree(tmp_path, {"cr.js": half + "\r" + half})  # one physical line for b"\n"
    assert "cr.js" in _paths(scan(_source(root)))


def test_unsupported(tmp_path: Path) -> None:
    root = _tree(tmp_path, {"a.xyz": "x", "b.py": "x"})
    result = scan(_source(root))
    assert _paths(result) == ["b.py"]
    assert _reasons(result)["a.xyz"] == "unsupported"


def test_symlinks_are_not_followed(tmp_path: Path) -> None:
    outside = _tree(tmp_path / "outside", {"secret.py": "x"})
    root = _tree(tmp_path / "root", {"a.py": "x"})
    os.symlink(outside / "secret.py", root / "link.py")
    os.symlink(outside, root / "linked_dir")
    result = scan(_source(root))
    assert _paths(result) == ["a.py"]
    assert _reasons(result) == {"link.py": "symlink", "linked_dir/": "symlink"}


# --- order of the checks ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("files", "over", "expected"),
    [
        ({"a.md": "x" * 200}, {"include": ["*.py"], "max_file_bytes": 10}, "not_included"),
        ({"a.lock": "x" * 200}, {"max_file_bytes": 10}, "excluded"),
        ({".gitignore": "a.py\n", "a.py": "x" * 200}, {"max_file_bytes": 10}, "gitignored"),
        ({"a.py": b"\x00" * 200}, {"max_file_bytes": 10}, "too_large"),
        ({"a.js": b"\x00" + b"a" * (MINIFIED_LINE_CHARS + 1)}, {}, "binary"),
        ({"a.xyz": b"\x00"}, {}, "binary"),
    ],
)
def test_the_first_failing_check_wins(
    tmp_path: Path, files: dict[str, bytes | str], over: dict[str, object], expected: str
) -> None:
    result = scan(_source(_tree(tmp_path, files), **over))
    assert _reasons(result)[next(f for f in files if f != ".gitignore")] == expected


# --- paths ----------------------------------------------------------------------------------


def test_paths_are_relative_posix_sorted_and_deterministic(tmp_path: Path) -> None:
    root = _tree(tmp_path, {"b/z.py": "x", "a.py": "x", "b/a.py": "x", "A.py": "x", "z.py": "x"})
    first, second = scan(_source(root)), scan(_source(root))
    # os.walk would give the root files first (z.py before b/…); the result is sorted by path.
    assert _paths(first) == ["A.py", "a.py", "b/a.py", "b/z.py", "z.py"]
    assert first == second
    f = first.files[2]  # b/a.py
    assert f.abs_path == root / "b" / "a.py"
    assert (f.size, f.mtime) == (1, (root / "b" / "a.py").stat().st_mtime)


def test_paths_are_nfc(tmp_path: Path) -> None:
    decomposed = unicodedata.normalize("NFD", "café.py")
    root = _tree(tmp_path, {decomposed: "x"})
    (f,) = scan(_source(root)).files
    assert f.path == unicodedata.normalize("NFC", "café.py")
    assert f.abs_path.exists()  # the real (decomposed) name is kept for reading


def test_missing_source_directory(tmp_path: Path) -> None:
    source = _source(tmp_path)
    tmp_path.rmdir()
    with pytest.raises(SourceError, match="not a directory"):
        scan(source)


def test_fixture_repo() -> None:
    result = scan(_source(FIXTURE_REPO))
    assert _paths(result) == ["Makefile", "src/app.py", "src/pkg/main.go", "src/pkg/util.ts"]
    assert _reasons(result) == {".gitignore": "unsupported", "web/bundle.js": "minified"}
