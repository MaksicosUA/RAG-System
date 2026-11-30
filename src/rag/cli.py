"""Command-line entry point: ``rag``.

Each command is a stub until its task lands (see docs/memory/BOARD.md). Stubs already declare
the options from TS§12, so valid calls reach the stub (exit 1) and invalid ones fail in option
parsing (exit 2). Each command belongs to the owner of the module it drives.
"""

import logging
from enum import StrEnum
from pathlib import Path
from typing import Annotated, NoReturn

import typer

app = typer.Typer(
    help="Local hybrid-search RAG for LLM agents.",
    no_args_is_help=True,
    add_completion=False,
)


class Mode(StrEnum):
    """Retrieval mode (TS§3.1 SearchMode)."""

    hybrid = "hybrid"
    dense = "dense"
    bm25 = "bm25"


def _not_implemented(task: str) -> NoReturn:
    typer.echo(f"not implemented yet (see {task})", err=True)
    raise typer.Exit(code=1)


@app.command()
def ingest(
    source: Annotated[list[str] | None, typer.Option(help="Source id (repeatable).")] = None,
    path: Annotated[Path | None, typer.Option(help="Only this path inside a source.")] = None,
    full: Annotated[bool, typer.Option(help="Reprocess all documents.")] = False,
    rebuild: Annotated[bool, typer.Option(help="Index into a new collection.")] = False,
    dry_run: Annotated[bool, typer.Option(help="Only show the diff.")] = False,
) -> None:
    """Index configured sources (incremental by default)."""
    if full and rebuild:
        raise typer.BadParameter("--full and --rebuild are mutually exclusive")
    _not_implemented("T-104")


@app.command()
def search(
    query: Annotated[str, typer.Argument(help="Search query.")],
    top_k: Annotated[int, typer.Option(min=1, max=50)] = 8,
    mode: Annotated[Mode, typer.Option()] = Mode.hybrid,
    no_rerank: Annotated[bool, typer.Option(help="Skip the reranker.")] = False,
    doc_type: Annotated[list[str] | None, typer.Option(help="Repeatable.")] = None,
    source: Annotated[list[str] | None, typer.Option(help="Repeatable.")] = None,
    language: Annotated[list[str] | None, typer.Option(help="Repeatable.")] = None,
    path_prefix: Annotated[str | None, typer.Option()] = None,
    json: Annotated[bool, typer.Option(help="Print SearchResponse as JSON.")] = False,
    no_cache: Annotated[bool, typer.Option(help="Bypass the cache.")] = False,
) -> None:
    """Search the index and print ranked passages."""
    _not_implemented("T-115")


@app.command()
def status() -> None:
    """Show sources, documents, errors, index version and service health."""
    _not_implemented("T-104")


@app.command("eval")
def eval_(
    dataset: Annotated[Path, typer.Option(help="Golden dataset (.jsonl).")],
    modes: Annotated[str, typer.Option()] = "bm25,dense,hybrid,hybrid+rerank",
    k: Annotated[int, typer.Option(min=1)] = 10,
    out: Annotated[Path, typer.Option()] = Path("eval/reports"),
) -> None:
    """Run retrieval quality and latency evaluation on a golden dataset."""
    _not_implemented("T-201")


@app.command()
def serve(
    allow_remote: Annotated[bool, typer.Option(help="Allow binding beyond 127.0.0.1.")] = False,
) -> None:
    """Run the MCP server (streamable HTTP)."""
    _not_implemented("T-115")


@app.command()
def models() -> None:
    """Run the model server (embeddings and reranker on GPU)."""
    from rag.core.config import load_settings
    from rag.core.errors import RagError
    from rag.model_server.serve import serve

    try:
        settings = load_settings()
        _configure_logging(settings.log_level)
        serve(settings)
    except RagError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from None


def _configure_logging(level: str) -> None:
    logging.basicConfig(format="%(asctime)s %(levelname)s %(name)s: %(message)s", level=level)
