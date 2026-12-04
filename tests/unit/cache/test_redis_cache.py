"""`RedisCache` with a fake Redis client and a fake clock (TS§10): no network."""

import asyncio
import logging
from collections.abc import Sequence
from typing import Any, cast

import pytest
import redis.exceptions

from rag.cache import RedisCache
from rag.core.config import RedisConfig
from rag.core.errors import ConfigError
from rag.core.protocols import Cache

CONFIG = RedisConfig(retry_after_s=30)


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class FakePipeline:
    def __init__(self, redis: "FakeRedis", transaction: bool) -> None:
        self.redis = redis
        self.transaction = transaction
        self.ops: list[tuple[str, bytes, int | None]] = []

    async def __aenter__(self) -> "FakePipeline":
        return self

    async def __aexit__(self, *exc: object) -> None:
        return None

    def set(self, key: str, value: bytes, ex: int | None = None) -> None:
        self.ops.append((key, value, ex))

    async def execute(self) -> list[bool]:
        await self.redis.touch("execute", self.transaction)
        for key, value, ex in self.ops:
            self.redis.data[key] = (value, ex)
        return [True] * len(self.ops)


class FakeRedis:
    """The few calls RedisCache makes; `error` makes every call fail with it."""

    def __init__(self) -> None:
        self.data: dict[str, tuple[bytes, int | None]] = {}
        self.calls: list[tuple[str, Any]] = []
        self.error: BaseException | None = None
        self.delay = 0.0

    async def touch(self, name: str, arg: Any) -> None:
        self.calls.append((name, arg))
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.error is not None:
            raise self.error

    async def get(self, key: str) -> bytes | None:
        await self.touch("get", key)
        item = self.data.get(key)
        return None if item is None else item[0]

    async def set(self, key: str, value: bytes, ex: int | None = None) -> bool:
        await self.touch("set", (key, ex))
        self.data[key] = (value, ex)
        return True

    async def mget(self, keys: Sequence[str]) -> list[bytes | None]:
        await self.touch("mget", list(keys))
        return [self.data[k][0] if k in self.data else None for k in keys]

    def pipeline(self, transaction: bool = True) -> FakePipeline:
        return FakePipeline(self, transaction)

    async def aclose(self) -> None:
        await self.touch("aclose", None)


def _cache(fake: FakeRedis, clock: Clock | None = None, config: RedisConfig = CONFIG) -> RedisCache:
    return RedisCache(config, client=cast(Any, fake), clock=clock or Clock())


def test_redis_cache_is_the_protocol() -> None:
    _: Cache = RedisCache(CONFIG)


def test_the_default_client_is_our_redis_with_short_timeouts_and_no_retries() -> None:
    cache = RedisCache(RedisConfig())
    pool = cache._client.connection_pool
    kwargs = pool.connection_kwargs
    assert (kwargs["host"], kwargs["port"], kwargs["db"]) == ("127.0.0.1", 6380, 0)
    assert kwargs["socket_timeout"] == kwargs["socket_connect_timeout"] == 0.2
    assert pool.make_connection().retry._retries == 0  # one attempt per call


@pytest.mark.parametrize("url", ["http://127.0.0.1:6380/0", "127.0.0.1:6380"])
def test_a_url_that_is_not_redis_is_a_config_error(url: str) -> None:
    with pytest.raises(ConfigError, match=r"redis\.url"):
        RedisCache(RedisConfig(url=url))


async def test_values_go_through_get_set_mget_and_a_pipeline() -> None:
    fake = FakeRedis()
    cache = _cache(fake)
    await cache.set("a", b"1", 60)
    await cache.set_many([("b", b"2"), ("c", b"3")], 90)
    assert await cache.get("a") == b"1"
    assert await cache.get("zz") is None
    assert await cache.get_many(["c", "zz", "a"]) == [b"3", None, b"1"]
    assert fake.data == {"a": (b"1", 60), "b": (b"2", 90), "c": (b"3", 90)}
    assert [c for c in fake.calls if c[0] in ("mget", "execute")] == [
        ("execute", False),  # one pipeline, not a transaction
        ("mget", ["c", "zz", "a"]),
    ]


async def test_empty_batches_do_not_touch_redis() -> None:
    fake = FakeRedis()
    cache = _cache(fake)
    assert await cache.get_many([]) == []
    await cache.set_many([], 60)
    assert fake.calls == []


@pytest.mark.parametrize(
    "error",
    [
        redis.exceptions.ConnectionError("refused"),
        redis.exceptions.TimeoutError("timed out"),
        redis.exceptions.ResponseError("OOM command not allowed"),
        TimeoutError(),
        ConnectionResetError(),
        RuntimeError("Event loop is closed"),
    ],
)
async def test_a_failure_never_leaves_the_cache(
    error: Exception, caplog: pytest.LogCaptureFixture
) -> None:
    fake = FakeRedis()
    fake.error = error
    caplog.set_level(logging.INFO, "rag.cache")
    # A new cache for each call, so that the breaker does not skip Redis.
    assert await _cache(fake).get("a") is None
    await _cache(fake).set("a", b"1", 60)
    assert await _cache(fake).get_many(["a", "b"]) == [None, None]
    await _cache(fake).set_many([("a", b"1")], 60)
    await _cache(fake).aclose()  # a failed close is not a failure of the cache: no WARNING
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 4
    assert type(error).__name__ in warnings[0].getMessage()


async def test_after_a_failure_the_cache_is_off_for_retry_after_s_then_comes_back(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, "rag.cache")
    fake, clock = FakeRedis(), Clock()
    fake.data["a"] = (b"1", None)
    cache = _cache(fake, clock)
    fake.error = redis.exceptions.ConnectionError("refused")

    assert await cache.get("a") is None
    assert not cache.available
    calls = len(fake.calls)
    clock.now += 29.9
    assert await cache.get("a") is None
    await cache.set("b", b"2", 60)
    assert await cache.get_many(["a"]) == [None]
    await cache.set_many([("c", b"3")], 60)
    assert len(fake.calls) == calls  # Redis is not touched while the cache is off
    assert "b" not in fake.data and "c" not in fake.data

    clock.now += 0.1  # retry_after_s has passed: the next call tries Redis again
    assert cache.available
    assert await cache.get("a") is None
    assert len(fake.calls) == calls + 1
    assert not cache.available  # still failing: off for another 30 s

    clock.now += 30
    fake.error = None
    assert await cache.get("a") == b"1"
    assert cache.available
    assert await cache.get("a") == b"1"  # "back" is said once
    messages = [(r.levelno, r.getMessage()) for r in caplog.records]
    assert [level for level, _ in messages] == [logging.WARNING, logging.WARNING, logging.INFO]
    assert "cache off for 30 s" in messages[0][1]
    assert "is back" in messages[2][1]


async def test_calls_that_fail_together_warn_once(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.WARNING, "rag.cache")
    fake = FakeRedis()
    fake.error = redis.exceptions.TimeoutError("timed out")
    fake.delay = 0.01
    cache = _cache(fake)
    results = await asyncio.gather(*(cache.get(str(i)) for i in range(5)))
    assert results == [None] * 5
    assert len(fake.calls) == 5
    assert len(caplog.records) == 1


async def test_cancellation_is_not_swallowed_and_does_not_turn_the_cache_off() -> None:
    fake = FakeRedis()
    fake.error = asyncio.CancelledError()
    cache = _cache(fake)
    with pytest.raises(asyncio.CancelledError):
        await cache.get("a")
    assert cache.available


async def test_the_log_shows_where_redis_is_but_not_the_password(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING, "rag.cache")
    fake = FakeRedis()
    fake.error = redis.exceptions.ConnectionError("refused")
    config = RedisConfig(url="redis://user:s3cret@127.0.0.1:6380/0?password=hidden2")
    await _cache(fake, config=config).get("a")
    message = caplog.records[0].getMessage()
    assert "redis://127.0.0.1:6380/0" in message
    assert "s3cret" not in message and "hidden2" not in message and "user" not in message


class Controlled(FakeRedis):
    """`get` of "slow-*" waits for `gate`; "*failure" raises a timeout; other keys succeed."""

    def __init__(self) -> None:
        super().__init__()
        self.gate = asyncio.Event()

    async def get(self, key: str) -> bytes | None:
        self.calls.append(("get", key))
        if key.startswith("slow-"):
            await self.gate.wait()
        if key.endswith("failure"):
            raise redis.exceptions.TimeoutError("timed out")
        return key.encode()


async def test_a_success_that_started_before_a_failure_does_not_end_the_pause() -> None:
    fake, clock = Controlled(), Clock()
    cache = _cache(fake, clock)
    slow = asyncio.create_task(cache.get("slow-success"))
    await asyncio.sleep(0)  # the slow call is inside Redis now
    assert await cache.get("failure") is None
    assert not cache.available

    fake.gate.set()
    assert await slow == b"slow-success"
    assert not cache.available  # still the same 30 s
    calls = len(fake.calls)
    assert await cache.get("during-cooldown") is None
    assert len(fake.calls) == calls

    clock.now += 30  # the first call after the pause ends it
    assert await cache.get("after") == b"after"
    assert cache.available


async def test_a_failure_that_started_before_a_recovery_does_not_start_a_new_pause(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING, "rag.cache")
    fake, clock = Controlled(), Clock()
    cache = _cache(fake, clock)
    slow = asyncio.create_task(cache.get("slow-failure"))
    await asyncio.sleep(0)
    assert await cache.get("failure") is None
    clock.now += 30
    assert await cache.get("after") == b"after"

    fake.gate.set()
    assert await slow is None  # its old connection broke before Redis came back
    assert cache.available
    assert len(caplog.records) == 1


async def test_close_reaches_the_client_even_while_the_cache_is_off() -> None:
    fake = FakeRedis()
    fake.error = redis.exceptions.ConnectionError("refused")
    cache = _cache(fake)
    assert await cache.get("a") is None
    assert not cache.available
    await cache.aclose()  # fails too, and is not raised
    assert fake.calls[-1] == ("aclose", None)
    fake.error = None
    await _cache(fake).aclose()
    assert fake.calls[-1] == ("aclose", None)
