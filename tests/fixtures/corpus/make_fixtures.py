"""Regenerate the binary fixtures: `uv run python tests/fixtures/corpus/make_fixtures.py`."""

import zipfile
from pathlib import Path

import pymupdf

HERE = Path(__file__).parent
W = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
PKG = "http://schemas.openxmlformats.org/package/2006"
OFFICE = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"


def make_pdf(path: Path) -> None:
    """Two pages, each with a large heading and a paragraph."""
    doc = pymupdf.open()
    for heading, body in [
        ("Qdrant Manual", "Collections store points with dense and sparse vectors."),
        ("Hybrid Queries", "Prefetch both branches, then fuse them with RRF."),
    ]:
        page = doc.new_page()
        page.insert_text((72, 80), heading, fontsize=22)
        page.insert_text((72, 120), body, fontsize=11)
    doc.set_metadata({"title": "Qdrant Manual"})
    doc.save(path, garbage=4, deflate=True)


def _paragraph(text: str, style: str | None = None) -> str:
    ppr = f'<w:pPr><w:pStyle w:val="{style}"/></w:pPr>' if style else ""
    return f"<w:p>{ppr}<w:r><w:t>{text}</w:t></w:r></w:p>"


def make_docx(path: Path) -> None:
    """A minimal valid .docx with two heading levels."""
    body = "".join([
        _paragraph("Quarterly Report", "Heading1"),
        _paragraph("Retrieval quality improved."),
        _paragraph("Latency", "Heading2"),
        _paragraph("The p95 latency stayed under 600 ms."),
    ])  # fmt: skip
    files = {
        "[Content_Types].xml": (
            f'<?xml version="1.0" encoding="UTF-8"?><Types xmlns="{PKG}/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.'
            'relationships+xml"/><Default Extension="xml" ContentType="application/xml"/>'
            '<Override PartName="/word/document.xml" ContentType="application/vnd.openxml'
            'formats-officedocument.wordprocessingml.document.main+xml"/>'
            '<Override PartName="/word/styles.xml" ContentType="application/vnd.openxml'
            'formats-officedocument.wordprocessingml.styles+xml"/></Types>'
        ),
        "_rels/.rels": (
            f'<Relationships xmlns="{PKG}/relationships"><Relationship Id="rId1" '
            f'Type="{OFFICE}/officeDocument" Target="word/document.xml"/></Relationships>'
        ),
        "word/_rels/document.xml.rels": (
            f'<Relationships xmlns="{PKG}/relationships"><Relationship Id="rId1" '
            f'Type="{OFFICE}/styles" Target="styles.xml"/></Relationships>'
        ),
        "word/styles.xml": (
            f"<w:styles {W}>"
            '<w:style w:type="paragraph" w:styleId="Heading1"><w:name w:val="heading 1"/>'
            '</w:style><w:style w:type="paragraph" w:styleId="Heading2">'
            '<w:name w:val="heading 2"/></w:style></w:styles>'
        ),
        "word/document.xml": f"<w:document {W}><w:body>{body}</w:body></w:document>",
    }
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for name, content in files.items():
            z.writestr(name, content)


if __name__ == "__main__":
    make_pdf(HERE / "docs" / "manual.pdf")
    make_docx(HERE / "docs" / "report.docx")
