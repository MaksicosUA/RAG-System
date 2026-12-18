"""`services()` behind `rag status` and `list_sources`: what is probed and how a switched-off
reranker is shown (ADR-018). The probes are replaced: no network."""

import pytest

from rag.core.config import Settings
from rag.mcp_server import health


@pytest.fixture
def probed(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    urls: list[str] = []

    async def http_ok(url: str) -> str:
        urls.append(url)
        return "ok"

    async def redis_ok(url: str) -> str:
        urls.append(url)
        return "ok"

    monkeypatch.setattr(health, "_http_ok", http_ok)
    monkeypatch.setattr(health, "_redis_ok", redis_ok)
    return urls


def _settings(rerank_enabled: bool) -> Settings:
    return Settings.model_validate(
        {
            "retrieval": {"rerank_enabled": rerank_enabled},
            "models": {"embed_url": "http://127.0.0.1:8081", "rerank_url": "http://10.0.0.9:9090"},
        }
    )


async def test_a_separate_reranker_is_probed_when_rerank_is_on(probed: list[str]) -> None:
    rows = await health.services(_settings(True))
    assert ("rerank", "10.0.0.9:9090", "ok") in rows
    assert "http://10.0.0.9:9090/health" in probed


async def test_a_switched_off_reranker_is_listed_as_disabled_without_a_probe(
    probed: list[str],
) -> None:
    rows = await health.services(_settings(False))
    assert [name for name, _, _ in rows] == ["qdrant", "redis", "embed", "rerank"]
    assert rows[-1] == ("rerank", "-", "disabled")
    assert not any("10.0.0.9" in url for url in probed)


async def test_with_one_model_server_and_rerank_on_there_is_no_rerank_row(
    probed: list[str],
) -> None:
    rows = await health.services(Settings())
    assert [name for name, _, _ in rows] == ["qdrant", "redis", "embed"]
