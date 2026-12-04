"""The cache on real Redis: our instance on 6380 (`make up`) and a throwaway one to break.

Keys written here use model names of their own (`test-<random>`) and are deleted afterwards.
The system Redis on 6379 is never connected to: the keys are found on 6380 by a separate
client, and the cache's client is checked to point there.
"""

import asyncio
import logging
import os
import shutil
import signal
import socket
import subprocess
import time
import uuid
from collections.abc import AsyncIterator, Iterator, Sequence
from pathlib import Path

import numpy as np
import pytest
import redis
import redis.exceptions

from rag.cache import (
    CachedEmbedder,
    CachedReranker,
    RedisCache,
    ResultCache,
    embed_key,
    pipeline_version,
    query_text,
    rerank_key,
    result_key,
)
from rag.core.api import SearchRequest, SearchResponse
from rag.core.config import RedisConfig, load_settings
from rag.core.fakes import HashEmbedder

pytestmark = pytest.mark.integration
QUERY = "how is rrf fused"
TAG = f"test-{uuid.uuid4().hex[:10]}"  # in the model names, so the keys are ours


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class Passages:
    """A reranker that records what it is asked to score."""

    def __init__(self) -> None:
        self.seen: list[list[str]] = []

    async def rerank(self, query: str, passages: Sequence[str]) -> list[float]:
        self.seen.append(list(passages))
        return [1 / (1 + len(p)) for p in passages]


class Ours:
    """A separate client of our Redis (6380) and the keys a test wrote there."""

    def __init__(self) -> None:
        self.client = redis.Redis(host="127.0.0.1", port=6380, socket_timeout=1)
        self.written: list[str] = []


@pytest.fixture
def ours() -> Iterator[Ours]:
    o = Ours()
    yield o
    for key in [*o.client.scan_iter(match=f"*{TAG}*"), *o.written]:
        o.client.delete(key)
    o.client.close()


@pytest.fixture
async def cache() -> AsyncIterator[RedisCache]:
    c = RedisCache(load_settings().redis)
    yield c
    await c.aclose()


async def test_all_three_levels_on_our_redis(cache: RedisCache, ours: Ours) -> None:
    settings = load_settings()
    ttl = settings.redis.ttl_s
    assert settings.redis.url == "redis://127.0.0.1:6380/0"
    kwargs = cache._client.connection_pool.connection_kwargs
    assert (kwargs["host"], kwargs["port"]) == ("127.0.0.1", 6380)

    # L1
    models = settings.models.model_copy(update={"embed_model": TAG, "embed_dim": 8})
    embedder = HashEmbedder(8)
    l1 = CachedEmbedder(embedder, cache, models, ttl_s=ttl.embed)
    vector = await l1.embed_query(QUERY)
    assert await l1.embed_query(QUERY) == vector and embedder.calls == 1
    key = embed_key(TAG, query_text(models.query_instruction, QUERY))
    assert ours.client.get(key) == np.asarray(embedder.vector(QUERY), "<f4").tobytes()
    assert ttl.embed - 5 <= ours.client.ttl(key) <= ttl.embed

    # L3
    reranker = Passages()
    l3 = CachedReranker(reranker, cache, TAG, ttl_s=ttl.rerank)
    passages = [f"passage {i}" for i in range(40)]
    await l3.rerank(QUERY, passages[:30])
    scores = await l3.rerank(QUERY, passages)
    assert reranker.seen[1] == passages[30:]
    assert scores == [1 / (1 + len(p)) for p in passages]
    key = rerank_key(TAG, QUERY, passages[0])
    assert ours.client.get(key) == repr(1 / (1 + len(passages[0]))).encode("ascii")
    assert ttl.rerank - 5 <= ours.client.ttl(key) <= ttl.rerank

    # L2
    pipe = f"{pipeline_version(settings)}-{TAG}"
    l2 = ResultCache(cache, pipeline_ver=pipe, ttl_s=ttl.results)
    request = SearchRequest(query=QUERY)
    response = SearchResponse(
        query=QUERY,
        mode="hybrid",
        reranked=True,
        degraded=[],
        index_version=1,
        hits=[],
        truncated=False,
        took_ms=3.0,
    )
    await l2.set(1, QUERY, request, response)
    assert await l2.get(1, QUERY, request) == response.model_copy(
        update={"cache_hit": True, "took_ms": 0.0}
    )
    key = result_key(1, QUERY, request, pipe)
    ours.written.append(key)
    assert ours.client.exists(key)
    assert ttl.results - 5 <= ours.client.ttl(key) <= ttl.results
    assert cache.available


# --- a throwaway Redis to stop and to hang -----------------------------------------------


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Server:
    def __init__(self, port: int, workdir: Path) -> None:
        self.port = port
        self.workdir = workdir
        self.proc: subprocess.Popen[bytes] | None = None

    def start(self) -> None:
        binary = shutil.which("redis-server")
        assert binary is not None
        self.proc = subprocess.Popen(
            [
                binary,
                "--port",
                str(self.port),
                "--bind",
                "127.0.0.1",
                "--dir",
                str(self.workdir),
                "--save",
                "",
                "--appendonly",
                "no",
                "--daemonize",
                "no",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        client = redis.Redis(host="127.0.0.1", port=self.port, socket_timeout=0.5)
        deadline = time.monotonic() + 10
        while True:
            try:
                if client.ping():
                    break
            except redis.exceptions.ConnectionError:
                if time.monotonic() > deadline:
                    raise
                time.sleep(0.05)
        client.close()

    def kill(self) -> None:
        if self.proc is not None:
            os.kill(self.proc.pid, signal.SIGCONT)
            self.proc.kill()
            self.proc.wait(10)
            self.proc = None


@pytest.fixture
def server(tmp_path: Path) -> Iterator[Server]:
    if shutil.which("redis-server") is None:
        pytest.skip("redis-server is not installed")
    s = Server(_free_port(), tmp_path)
    assert s.port not in (6379, 6380)
    s.start()
    yield s
    s.kill()


def _config(port: int) -> RedisConfig:
    return RedisConfig(url=f"redis://127.0.0.1:{port}/0", socket_timeout_s=0.2, retry_after_s=30)


async def test_a_stopped_redis_turns_the_cache_off_until_retry_after_s(
    server: Server, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING, "rag.cache")
    clock = Clock()
    cache = RedisCache(_config(server.port), clock=clock)
    await cache.set("k", b"v", 60)
    assert await cache.get("k") == b"v"

    server.kill()
    started = time.monotonic()
    assert await cache.get("k") is None
    assert await cache.get_many(["k", "j"]) == [None, None]
    await cache.set_many([("k", b"w")], 60)
    assert time.monotonic() - started < 1.0
    assert not cache.available
    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 1 and "ConnectionError" in warnings[0]

    server.start()  # a fresh, empty Redis on the same port
    clock.now += 29
    assert await cache.get("k") is None and not cache.available
    clock.now += 1
    await cache.set("k", b"again", 60)
    assert cache.available
    assert await cache.get("k") == b"again"
    await cache.aclose()


async def test_a_hung_redis_costs_one_socket_timeout(
    server: Server, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING, "rag.cache")
    clock = Clock()
    cache = RedisCache(_config(server.port), clock=clock)
    await cache.set("k", b"v", 60)
    assert server.proc is not None
    os.kill(server.proc.pid, signal.SIGSTOP)
    try:
        started = time.monotonic()
        assert await cache.get("k") is None
        first = time.monotonic() - started
        started = time.monotonic()
        assert await asyncio.wait_for(cache.get_many(["k"] * 3), 5) == [None] * 3
        second = time.monotonic() - started
    finally:
        os.kill(server.proc.pid, signal.SIGCONT)
    assert 0.15 <= first < 1.0
    assert second < 0.05  # off: Redis is not asked
    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 1 and "Timeout" in warnings[0]
    clock.now += 30
    assert await cache.get("k") == b"v"
    await cache.aclose()
