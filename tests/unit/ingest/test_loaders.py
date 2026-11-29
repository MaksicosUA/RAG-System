import itertools
from pathlib import Path

import pytest

from rag.core.config import SourceConfig
from rag.core.errors import LoaderError
from rag.core.ids import doc_id, sha256_hex
from rag.core.protocols import Loader
from rag.ingest.loaders import LOADERS, load_file, load_source, loader_for
from rag.ingest.loaders.base import WARNING_KEY
from rag.ingest.loaders.code import CodeLoader
from rag.ingest.loaders.docx import DocxLoader
from rag.ingest.loaders.html import HtmlLoader
from rag.ingest.loaders.markdown import MarkdownLoader, split_frontmatter
from rag.ingest.loaders.pdf import PdfLoader, join_pages

CORPUS = Path(__file__).parents[2] / "fixtures" / "corpus"


def _src(root: Path, kind: str = "files", sid: str = "s") -> SourceConfig:
    return SourceConfig.model_validate({"id": sid, "kind": kind, "path": root})


def test_loaders_satisfy_the_protocol() -> None:
    loaders: list[Loader] = [
        CodeLoader(), MarkdownLoader(), HtmlLoader(), PdfLoader(), DocxLoader()
    ]  # fmt: skip
    assert len(loaders) == len(LOADERS)


@pytest.mark.parametrize(
    ("name", "doc_type", "language"),
    [
        ("a.py", "code", "python"), ("a.tsx", "code", "tsx"), ("a.TS", "code", "typescript"),
        ("a.h", "code", "c"), ("a.yml", "code", "yaml"), ("Makefile", "code", "make"),
        ("Dockerfile", "code", "dockerfile"), ("a.md", "markdown", None),
        ("a.rst", "markdown", None), ("a.txt", "markdown", None),
    ],
)  # fmt: skip
def test_text_types_and_languages(
    tmp_path: Path, name: str, doc_type: str, language: str | None
) -> None:
    (tmp_path / name).write_text("x\n")
    doc = load_file(tmp_path / name, _src(tmp_path))
    assert (doc.doc_type, doc.language) == (doc_type, language)


def test_unknown_files_have_no_loader(tmp_path: Path) -> None:
    assert loader_for(Path("a.xyz")) is None
    (tmp_path / "a.xyz").write_text("x")
    with pytest.raises(LoaderError, match="no loader"):
        load_file(tmp_path / "a.xyz", _src(tmp_path))


def test_document_ids_hashes_and_paths(tmp_path: Path) -> None:
    raw = b"print(1)\r\n"
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "m.py").write_bytes(raw)
    doc = load_file(tmp_path / "pkg" / "m.py", _src(tmp_path, sid="repo-x"))
    assert doc.path == "pkg/m.py"
    assert doc.doc_id == doc_id("repo-x", "pkg/m.py")
    assert doc.source_id == "repo-x"
    assert doc.content_hash == sha256_hex(raw)  # of the raw bytes, before normalization
    assert (doc.size, doc.title) == (len(raw), "m.py")


def test_file_outside_the_source_is_rejected(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("x")
    (tmp_path / "src").mkdir()
    with pytest.raises(LoaderError, match="not inside source"):
        load_file(tmp_path / "a.py", _src(tmp_path / "src"))


# --- line invariant: line i of text is line i of the file (TS§5.2) --------------------------


@pytest.mark.parametrize("name", ["a.py", "a.md", "note.md"])
@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r"])
def test_line_numbers_match_the_file(tmp_path: Path, name: str, newline: str) -> None:
    lines = ["first", "", "  indented\tline  ", "last"]
    (tmp_path / name).write_bytes(newline.join(lines).encode())
    kind = "memory" if name == "note.md" else "files"
    doc = load_file(tmp_path / name, _src(tmp_path, kind=kind))
    assert doc.text.split("\n") == lines


def test_bom_is_dropped_without_shifting_lines(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_bytes("﻿x = 1\ny = 2\n".encode())
    assert load_file(tmp_path / "a.py", _src(tmp_path)).text == "x = 1\ny = 2\n"


def test_invalid_utf8_is_replaced_with_a_warning(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_bytes(b"ok = 1\nbad = '\xff'\n")
    doc = load_file(tmp_path / "a.py", _src(tmp_path))
    assert "�" in doc.text
    assert doc.text.count("\n") == 2
    assert "UTF-8" in doc.meta[WARNING_KEY]
    clean = tmp_path / "b.py"
    clean.write_text("ok\n")
    assert WARNING_KEY not in load_file(clean, _src(tmp_path)).meta


# --- markdown and memory --------------------------------------------------------------------


def test_markdown_title_is_the_first_heading(tmp_path: Path) -> None:
    (tmp_path / "a.md").write_text("intro\n\n## Second level first\n\n# Top\n")
    assert load_file(tmp_path / "a.md", _src(tmp_path)).title == "Second level first"
    (tmp_path / "b.md").write_text("no headings\n")
    assert load_file(tmp_path / "b.md", _src(tmp_path)).title == "b.md"


# CommonMark block structure (ADR-005): the first ATX heading with a title, wherever it is,
# but never text in a code or HTML block.
@pytest.mark.parametrize(
    ("text", "title"),
    [
        ("```sh\n# literal\necho hi\n```\n\n# Guide\n\ntext\n", "Guide"),  # review of T-102
        ("- ```\n  # inside\n  ```\n\n# Real\n", "Real"),  # a code block in a list item
        ("<div>\n# x\n</div>\n\n# Real\n", "Real"),  # an HTML block
        ("    # indented code\n\n# Real\n", "Real"),
        ("Title\n=====\n\n# Atx\n", "Atx"),  # a setext heading does not count
        ("#\n\n# Real\n", "Real"),  # nor an empty one
        ("- # Item title\n\n# Later\n", "Item title"),  # a heading in a list item counts
        ("> # Quoted\n", "Quoted"),
        ("## Search ##\n", "Search"),  # a closing sequence is not part of the title
        ("# Learn C#\n", "Learn C#"),  # "#" without a space before it is
    ],
)
def test_the_title_is_the_first_commonmark_heading(tmp_path: Path, text: str, title: str) -> None:
    (tmp_path / "doc.md").write_text(text)
    assert load_file(tmp_path / "doc.md", _src(tmp_path)).title == title


def test_memory_frontmatter_goes_to_meta_and_its_lines_are_blanked() -> None:
    path = CORPUS / "memory" / "2026-11-24-note.md"
    doc = load_file(path, _src(CORPUS / "memory", kind="memory"))
    assert doc.doc_type == "memory"
    assert dict(doc.meta) == {"author": "developer", "type": "log", "date": "2026-11-24"}
    file_lines = path.read_text().split("\n")
    text_lines = doc.text.split("\n")
    assert len(text_lines) == len(file_lines)
    assert text_lines[:5] == [""] * 5  # "---", 3 keys, "---"
    assert text_lines[5:] == file_lines[5:]
    assert doc.title == "Session note"


def test_memory_kind_only_changes_markdown_files(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("---\nauthor: x\n---\n")
    doc = load_file(tmp_path / "a.txt", _src(tmp_path, kind="memory"))
    assert doc.doc_type == "markdown"
    assert doc.text.startswith("---")  # frontmatter is only parsed for memory .md


def test_frontmatter_edge_cases() -> None:
    assert split_frontmatter("no frontmatter\n") == ("no frontmatter\n", {})
    assert split_frontmatter("---\nunclosed: 1\n") == ("---\nunclosed: 1\n", {})
    assert split_frontmatter("---\n---\nbody") == ("\n\nbody", {})
    with pytest.raises(ValueError, match="mapping"):
        split_frontmatter("---\n- a list\n---\n")
    with pytest.raises(ValueError, match="invalid frontmatter"):
        split_frontmatter("---\nkey: [unclosed\n---\n")


def test_broken_frontmatter_is_a_loader_error(tmp_path: Path) -> None:
    (tmp_path / "a.md").write_text("---\ndate: 2026-02-30\n---\n")  # impossible date
    with pytest.raises(LoaderError, match="invalid frontmatter") as err:
        load_file(tmp_path / "a.md", _src(tmp_path, kind="memory"))
    assert err.value.path == str(tmp_path / "a.md")


# --- html, pdf, docx ------------------------------------------------------------------------


def test_html_keeps_content_and_headings_and_drops_boilerplate() -> None:
    doc = load_file(CORPUS / "docs" / "page.html", _src(CORPUS / "docs"))
    assert doc.doc_type == "html"
    assert doc.title == "Fusion & Ranking"  # entities unescaped
    assert "# Fusion" in doc.text
    assert "## Parameters" in doc.text
    assert "Reciprocal rank fusion" in doc.text
    assert "NAVIGATION-BOILERPLATE" not in doc.text
    assert "FOOTER-BOILERPLATE" not in doc.text


def test_html_falls_back_to_markdownify(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import trafilatura

    monkeypatch.setattr(trafilatura, "extract", lambda *a, **k: None)
    (tmp_path / "a.html").write_text("<h2>Only</h2><p>tiny</p>")
    doc = load_file(tmp_path / "a.html", _src(tmp_path))
    assert "## Only" in doc.text
    assert doc.title == "Only"


def test_pdf_pages_cover_the_text_and_start_where_the_page_does() -> None:
    doc = load_file(CORPUS / "docs" / "manual.pdf", _src(CORPUS / "docs"))
    assert doc.doc_type == "pdf"
    assert doc.title == "Qdrant Manual"
    lines = doc.text.split("\n")
    assert [p.page for p in doc.pages] == [1, 2]
    assert doc.pages[0].start_line == 1
    assert doc.pages[-1].end_line == len(lines)
    assert all(a.end_line + 1 == b.start_line for a, b in itertools.pairwise(doc.pages))
    assert lines[doc.pages[0].start_line - 1].strip() == "# Qdrant Manual"
    assert lines[doc.pages[1].start_line - 1].strip() == "# Hybrid Queries"


def test_join_pages_with_empty_and_multiline_pages() -> None:
    text, spans = join_pages(["a", "", "b\nc"])
    assert text == "a\n\n\n\nb\nc"
    assert [(s.start_line, s.end_line) for s in spans] == [(1, 2), (3, 4), (5, 6)]
    lines = text.split("\n")
    assert [lines[s.start_line - 1] for s in spans] == ["a", "", "b"]


def test_pdf_loading_prints_nothing(capfd: pytest.CaptureFixture[str]) -> None:
    load_file(CORPUS / "docs" / "manual.pdf", _src(CORPUS / "docs"))
    out, err = capfd.readouterr()
    assert "parser messages" not in out + err


def test_docx_headings_become_atx() -> None:
    doc = load_file(CORPUS / "docs" / "report.docx", _src(CORPUS / "docs"))
    assert doc.doc_type == "docx"
    assert doc.title == "Quarterly Report"
    assert doc.text.split("\n")[0] == "# Quarterly Report"
    assert "## Latency" in doc.text
    assert "under 600 ms" in doc.text


@pytest.mark.parametrize("name", ["broken.pdf", "broken.docx"])
def test_broken_binary_documents_are_loader_errors(tmp_path: Path, name: str) -> None:
    (tmp_path / name).write_bytes(b"this is not a real document")
    with pytest.raises(LoaderError) as err:
        load_file(tmp_path / name, _src(tmp_path))
    assert err.value.path == str(tmp_path / name)


def test_one_broken_file_does_not_stop_the_rest(tmp_path: Path) -> None:
    (tmp_path / "a.md").write_text("# A\n")
    (tmp_path / "b.pdf").write_bytes(b"not a pdf")
    (tmp_path / "c.py").write_text("x = 1\n")
    result = load_source(_src(tmp_path))
    assert [d.path for d in result.documents] == ["a.md", "c.py"]
    assert [Path(e.path).name for e in result.errors] == ["b.pdf"]


def test_whole_fixture_corpus_loads_without_errors() -> None:
    for sub, kind in [("repo", "repo"), ("docs", "files"), ("memory", "memory")]:
        result = load_source(_src(CORPUS / sub, kind=kind))
        assert result.errors == ()
        assert result.documents
