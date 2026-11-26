"""Download what ingest needs once (`make tools`): tree-sitter grammars and the tokenizer.

Run as `python -m rag.ingest.fetch`. Ingest and tests then work without the network.
"""

import typer

from rag.core.config import load_settings
from rag.ingest.chunkers.grammars import fetch_grammars, grammar_dir
from rag.ingest.tokens import fetch_tokenizer, tokenizer_dir


def main() -> None:
    """Fetch the grammars into data/cache/tree-sitter and the tokenizer into data/models."""
    settings = load_settings()
    languages = fetch_grammars(grammar_dir(settings.data_dir))
    typer.echo(f"tree-sitter grammars: {', '.join(languages)}")
    path = fetch_tokenizer(settings.models.embed_model, tokenizer_dir(settings.data_dir))
    typer.echo(f"tokenizer: {path}")


if __name__ == "__main__":
    main()
