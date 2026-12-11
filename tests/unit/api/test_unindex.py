"""The API's own ingest of a deleted path (`rag.api.unindex`)."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest

from rag.api import unindex as module
from rag.core.config import Settings, SourceConfig
from rag.core.errors import RagError
from rag.ingest.pipeline import IngestOptions, Planner


class FakeIngester:
    def __init__(self, status: str = "ok") -> None:
        self.runs: list[IngestOptions] = []
        self.status = status

    async def run(self, options: IngestOptions) -> Any:
        self.runs.append(options)
        return type("Report", (), {"status": self.status, "error": "Qdrant is down"})()


def _setup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ingester: FakeIngester
) -> tuple[Settings, SourceConfig]:
    root = tmp_path / "articles"
    root.mkdir()
    settings = Settings.model_validate({"data_dir": str(tmp_path / "data")})
    source = SourceConfig.model_validate(
        {"id": "articles", "kind": "files", "path": root, "api": {"write": True}}
    )
    planners: list[Planner] = []

    @asynccontextmanager
    async def opened(settings: Settings, planner: Planner) -> AsyncIterator[FakeIngester]:
        planners.append(planner)
        yield ingester

    monkeypatch.setattr(module, "open_ingester", opened)
    return settings, source


def test_a_path_is_ingested_alone(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ingester = FakeIngester()
    settings, source = _setup(tmp_path, monkeypatch, ingester)
    unindex = module.ingest_unindex(settings, [source])
    unindex(source, "docs/a.md")
    unindex(source, None)
    assert ingester.runs == [
        IngestOptions(sources=("articles",), path=source.path / "docs" / "a.md"),
        IngestOptions(sources=("articles",), path=None),  # the whole source
    ]


def test_a_failed_ingest_is_an_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings, source = _setup(tmp_path, monkeypatch, FakeIngester(status="error"))
    with pytest.raises(RagError, match="Qdrant is down"):
        module.ingest_unindex(settings, [source])(source, "a.md")
