"""The real models: sentence-transformers on torch (TS§7.1). Only `rag models` imports this.

Qwen3-Embedding: fp16, the tokenizer pads on the left, `max_seq_length = embed_max_seq_length`.
The reranker: a fp16 `CrossEncoder` with `max_length = rerank_max_length`, raw logits (the
server applies the sigmoid). Weights come from the local cache only: `serve` points the
Hugging Face cache (`HF_HUB_CACHE`) at data/models before this module is imported.
Needs the `models` group; without it, missing imports are not reported in this file.
"""
# pyright: reportMissingImports=false

import logging
from collections.abc import Sequence

import torch
from sentence_transformers import CrossEncoder, SentenceTransformer
from sentence_transformers.sentence_transformer.modules import Normalize

from rag.core.config import ModelsConfig, ModelServerConfig
from rag.model_server.app import Models

log = logging.getLogger(__name__)


class SentenceEmbedder:
    """`EmbedModel` over a `SentenceTransformer`."""

    def __init__(self, model: SentenceTransformer, max_length: int) -> None:
        self._model = model
        self.max_length = max_length
        # Qwen3's pipeline ends in a Normalize module: `normalize=false` must skip it, so the
        # same modules (the same weights) without the last one give the raw vectors.
        modules = list(model)
        self._raw = (
            SentenceTransformer(modules=modules[:-1], device=str(model.device))
            if modules and isinstance(modules[-1], Normalize)
            else model
        )

    def length(self, text: str) -> int:
        """Tokens of `text`, special tokens included."""
        return len(self._model.tokenizer(text, verbose=False)["input_ids"])

    def embed(self, texts: Sequence[str], normalize: bool) -> list[list[float]]:
        """One vector per text; float32 values."""
        model = self._model if normalize else self._raw
        vectors = model.encode(
            list(texts),
            batch_size=len(texts),
            normalize_embeddings=normalize,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return vectors.astype("float32").tolist()


class CrossEncoderReranker:
    """`RerankModel` over a `CrossEncoder`."""

    def __init__(self, model: CrossEncoder, max_length: int) -> None:
        self._model = model
        self.max_length = max_length

    def length(self, query: str, text: str) -> int:
        """Tokens of the (query, text) pair, special tokens included."""
        return len(self._model.tokenizer(query, text, verbose=False)["input_ids"])

    def logits(self, query: str, texts: Sequence[str]) -> list[float]:
        """Raw relevance of each text (no activation)."""
        scores = self._model.predict(
            [(query, text) for text in texts],
            batch_size=len(texts),
            activation_fn=torch.nn.Identity(),
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return scores.astype("float64").tolist()


def load_models(server: ModelServerConfig, models: ModelsConfig, *, rerank: bool = True) -> Models:
    """Load the models onto the configured device (the CPU, with a warning, without CUDA).

    `rerank=False` leaves the reranker out (rerank switched off, ADR-018).
    """
    device = server.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        log.warning("CUDA is not available: the models run on the CPU (for debugging only)")
        device = "cpu"
    # Half precision is for the GPU; on the CPU it is slow and some kernels are missing.
    dtype = getattr(torch, server.dtype) if device != "cpu" else torch.float32
    embedder = SentenceTransformer(
        models.embed_model,
        device=device,
        local_files_only=True,
        model_kwargs={"dtype": dtype},
        processor_kwargs={"padding_side": "left"},
    )
    embedder.max_seq_length = server.embed_max_seq_length
    reranker = None
    if rerank:
        reranker = CrossEncoderReranker(
            CrossEncoder(
                models.rerank_model,
                device=device,
                local_files_only=True,
                max_length=server.rerank_max_length,
                model_kwargs={"dtype": dtype},
            ),
            server.rerank_max_length,
        )
    return Models(SentenceEmbedder(embedder, server.embed_max_seq_length), reranker, device)
