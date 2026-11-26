"""Importing the scanner and loaders must stay cheap: no torch, and parser libraries are only
loaded when a file of their type is met (pymupdf4llm even prints to stdout on import)."""

import subprocess
import sys
import textwrap
from pathlib import Path

HEAVY = [
    "torch", "transformers", "sentence_transformers", "trafilatura", "pymupdf4llm", "pymupdf",
    "tree_sitter_language_pack", "huggingface_hub",
]  # fmt: skip


def test_importing_ingest_loads_no_heavy_library() -> None:
    probe = textwrap.dedent(
        f"""
        import sys
        import rag.ingest.scanner, rag.ingest.loaders, rag.ingest.chunkers, rag.ingest.tokens
        loaded = [m for m in sys.modules if m.split(".")[0] in {HEAVY!r}]
        print(loaded)
        sys.exit(1 if loaded else 0)
        """
    )
    result = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip() == "[]"  # nothing else printed on import either


def test_loading_a_pdf_in_a_fresh_process_prints_nothing() -> None:
    # In one pytest process the parser may already be imported; only a fresh one shows
    # whether its import-time notices leak to stdout.
    corpus = Path(__file__).parents[2] / "fixtures" / "corpus" / "docs"
    probe = textwrap.dedent(
        f"""
        from pathlib import Path
        from rag.core.config import SourceConfig
        from rag.ingest.loaders import load_file
        source = SourceConfig(id="d", kind="files", path=Path({str(corpus)!r}))
        load_file(Path({str(corpus / "manual.pdf")!r}), source)
        """
    )
    result = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout == ""
