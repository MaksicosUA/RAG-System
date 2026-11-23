"""Command-line entry point: ``rag``.

Each command is a stub until its task lands (see docs/memory/BOARD.md). Each command belongs to
the owner of the module it drives.
"""

from typing import NoReturn

import typer

# Stubs accept any arguments, so callers such as `make eval --dataset …` reach the stub instead of
# failing in option parsing. Owners replace this with real options when the command lands.
_STUB = {"allow_extra_args": True, "ignore_unknown_options": True}

app = typer.Typer(
    help="Local hybrid-search RAG for LLM agents.",
    no_args_is_help=True,
    add_completion=False,
)


def _not_implemented(task: str) -> NoReturn:
    typer.echo(f"not implemented yet (see {task})", err=True)
    raise typer.Exit(code=1)


@app.command(context_settings=_STUB)
def ingest() -> None:
    """Index configured sources (incremental by default)."""
    _not_implemented("T-104")


@app.command(context_settings=_STUB)
def search() -> None:
    """Search the index and print ranked passages."""
    _not_implemented("T-115")


@app.command(context_settings=_STUB)
def status() -> None:
    """Show sources, documents, errors, index version and service health."""
    _not_implemented("T-104")


@app.command("eval", context_settings=_STUB)
def eval_() -> None:
    """Run retrieval quality and latency evaluation on a golden dataset."""
    _not_implemented("T-201")


@app.command(context_settings=_STUB)
def serve() -> None:
    """Run the MCP server (streamable HTTP)."""
    _not_implemented("T-115")


@app.command(context_settings=_STUB)
def models() -> None:
    """Run the model server (embeddings and reranker on GPU)."""
    _not_implemented("T-111")
