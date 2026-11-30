"""Download the embedding and rerank model weights once (`make models-fetch`).

Run as `python -m rag.model_server.fetch`; the files go into the Hugging Face cache in
`data/models/`. The model server then loads them from there and never downloads.
"""

from collections.abc import Sequence
from pathlib import Path

import typer

from rag.core.config import load_settings
from rag.ingest.tokens import tokenizer_dir

# Formats the server does not load: only safetensors weights, configs and tokenizer files.
_SKIP = [
    "*.bin", "*.pt", "*.pth", "*.h5", "*.msgpack", "*.ot", "*.onnx", "*.gguf", "onnx/*",
    "openvino/*",
]  # fmt: skip


def fetch_models(models: Sequence[str], cache_dir: Path) -> list[Path]:
    """Download each model repository (without other weight formats) into `cache_dir`."""
    from huggingface_hub import snapshot_download

    return [Path(snapshot_download(m, cache_dir=cache_dir, ignore_patterns=_SKIP)) for m in models]


def main() -> None:
    """Fetch the configured embedding and rerank models into data/models."""
    settings = load_settings()
    models = [settings.models.embed_model, settings.models.rerank_model]
    for model, path in zip(
        models, fetch_models(models, tokenizer_dir(settings.data_dir)), strict=True
    ):
        typer.echo(f"{model}: {path}")


if __name__ == "__main__":
    main()
