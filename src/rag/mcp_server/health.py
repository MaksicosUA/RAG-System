"""Health of the services search depends on (TS§12 `rag status`, TS§11.1 `list_sources`)."""

import asyncio
from collections.abc import Awaitable
from urllib.parse import urlsplit

from rag.core.config import Settings

_PROBE_S = 1.0


async def services(settings: Settings) -> list[tuple[str, str, str]]:
    """Name, host:port and state of qdrant, redis and the model server, probed in parallel.

    A reranker switched off in the config is listed as `disabled` without a probe (ADR-018).
    """
    models = settings.models
    checks: list[tuple[str, str, Awaitable[str]]] = [
        ("qdrant", settings.qdrant.url, _http_ok(settings.qdrant.url.rstrip("/") + "/readyz")),
        ("redis", settings.redis.url, _redis_ok(settings.redis.url)),
        ("embed", models.embed_url, _http_ok(models.embed_url.rstrip("/") + "/health")),
    ]
    rerank_on = settings.retrieval.rerank_enabled
    if rerank_on and models.rerank_url.rstrip("/") != models.embed_url.rstrip("/"):
        checks.append(
            ("rerank", models.rerank_url, _http_ok(models.rerank_url.rstrip("/") + "/health"))
        )
    states = await asyncio.gather(*(check for _, _, check in checks))
    rows = [(name, _host(url), state) for (name, url, _), state in zip(checks, states, strict=True)]
    if not rerank_on:
        rows.append(("rerank", "-", "disabled"))  # switched off in the config, not probed (ADR-018)
    return rows


def _host(url: str) -> str:
    """host:port only: a URL may carry a password."""
    try:
        parts = urlsplit(url)
        return f"{parts.hostname}:{parts.port}" if parts.port else str(parts.hostname)
    except ValueError:
        return "?"


async def _http_ok(url: str) -> str:
    import httpx

    try:
        async with httpx.AsyncClient(timeout=_PROBE_S) as client:
            response = await client.get(url)
    except (httpx.HTTPError, ValueError) as exc:
        return f"unavailable ({type(exc).__name__})"
    return "ok" if response.status_code == 200 else f"unhealthy (HTTP {response.status_code})"


async def _redis_ok(url: str) -> str:
    from redis.asyncio import Redis

    try:
        client = Redis.from_url(url, socket_timeout=_PROBE_S, socket_connect_timeout=_PROBE_S)
    except ValueError as exc:
        return f"unavailable ({type(exc).__name__})"
    try:
        await client.ping()
    except Exception as exc:
        return f"unavailable ({type(exc).__name__})"
    finally:
        await client.aclose()
    return "ok"
