"""`rag models`: check what the server needs, then run it with uvicorn (TS§7.1).

Nothing is downloaded at run time: the weights must be in `data/models/` already
(`make models-fetch`), and the Hugging Face hub is switched to offline mode.
"""

import json
import logging
import os
from pathlib import Path

from rag.core.config import Settings
from rag.core.errors import ConfigError
from rag.ingest.tokens import tokenizer_dir

log = logging.getLogger(__name__)


def missing_models(models: list[str], cache_dir: Path) -> list[str]:
    """The models whose config and weights are not all in the local cache.

    A snapshot folder alone is not enough (an interrupted download leaves one): it needs
    `config.json` and `model.safetensors`, or every shard named in `model.safetensors.index.json`.
    """
    from huggingface_hub import snapshot_download

    missing: list[str] = []
    for model in models:
        try:
            snapshot = Path(snapshot_download(model, cache_dir=cache_dir, local_files_only=True))
        except OSError:  # LocalEntryNotFoundError is a FileNotFoundError
            missing.append(model)
            continue
        if not _complete(snapshot):
            missing.append(model)
    return missing


def _complete(snapshot: Path) -> bool:
    index = snapshot / "model.safetensors.index.json"
    if index.is_file():
        try:
            weight_map = json.loads(index.read_text())["weight_map"]
        except (ValueError, KeyError, TypeError):
            return False
        if not isinstance(weight_map, dict) or not weight_map:
            return False  # an index without weights is not a download of them
        shards = set(weight_map.values())
        if not all(isinstance(s, str) and s and Path(s).name == s for s in shards):
            return False  # every shard is a plain file name of the snapshot
    else:
        shards = {"model.safetensors"}
    # Files of a snapshot are links to blobs: is_file() is False while a blob is missing.
    return (snapshot / "config.json").is_file() and all((snapshot / s).is_file() for s in shards)


def serve(settings: Settings) -> None:
    """Run the model server on `model_server.host:port` until it is stopped."""
    cache_dir = tokenizer_dir(settings.data_dir)
    # Read by huggingface_hub when it is imported: set them before anything imports it.
    os.environ["HF_HUB_CACHE"] = str(cache_dir)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    names = [settings.models.embed_model, settings.models.rerank_model]
    if missing := missing_models(names, cache_dir):
        raise ConfigError(
            f"model weights {missing} are not in {cache_dir}; run `make models-fetch`"
        )
    try:
        import uvicorn

        from rag.model_server.app import create_app
        from rag.model_server.backend import load_models
    except ImportError as exc:
        raise ConfigError(
            f"the model server needs the `models` group ({exc.name}): uv sync --group models"
        ) from None
    server = settings.model_server
    app = create_app(
        lambda: load_models(server, settings.models),
        embed_model=settings.models.embed_model,
        rerank_model=settings.models.rerank_model,
        max_batch_inputs=server.max_batch_inputs,
        max_rerank_texts=server.max_rerank_texts,
    )
    log.info("model server on %s:%s, loading %s", server.host, server.port, ", ".join(names))
    uvicorn.run(
        app,
        host=server.host,
        port=server.port,
        log_level=settings.log_level.lower(),
        access_log=False,
    )
