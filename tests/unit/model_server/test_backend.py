"""`load_models` with the model classes replaced: which models it builds (ADR-018).

Needs the `models` group (torch, sentence-transformers); skipped without it. Nothing is loaded.
"""
# pyright: reportMissingImports=false

from typing import Any, ClassVar

import pytest

pytest.importorskip("sentence_transformers")

import rag.model_server.backend as backend
from rag.core.config import Settings


class _Fake:
    """Stands in for SentenceTransformer and CrossEncoder; records how it was built."""

    built: ClassVar[list[str]] = []

    def __init__(self, name: str, **kwargs: Any) -> None:
        self.built.append(name)
        self.device = "cpu"
        self.max_seq_length = 0

    def __iter__(self) -> Any:
        return iter([])


@pytest.fixture(autouse=True)
def _fakes(monkeypatch: pytest.MonkeyPatch) -> None:
    _Fake.built = []
    monkeypatch.setattr(backend, "SentenceTransformer", _Fake)
    monkeypatch.setattr(backend, "CrossEncoder", _Fake)


@pytest.mark.parametrize("rerank", [True, False])
def test_the_reranker_is_built_only_when_rerank_is_on(rerank: bool) -> None:
    settings = Settings.model_validate({"model_server": {"device": "cpu"}})
    models = backend.load_models(settings.model_server, settings.models, rerank=rerank)
    assert (models.rerank is not None) is rerank
    expected = [settings.models.embed_model] + ([settings.models.rerank_model] if rerank else [])
    assert _Fake.built == expected
    assert models.device == "cpu"
