"""`Cache` over our own Redis (port 6380, TS§10) that never raises.

Any failure (a stopped process, a timeout, a refused command) is logged once as a WARNING and
turns the cache off for `redis.retry_after_s`. Meanwhile reads miss and writes are dropped without
touching Redis, so a dead Redis costs a search at most one `socket_timeout_s`. After that the next
call tries Redis again, and a success turns the cache back on.

Only calls that started after the latest failure change that state: a call that was already
waiting on Redis when it failed reports on an older connection, so its success does not end the
pause and its failure does not start another one.
"""

import logging
import time
from collections.abc import Awaitable, Callable, Sequence
from typing import Any, cast
from urllib.parse import urlsplit

from redis.asyncio import Redis
from redis.asyncio.retry import Retry
from redis.backoff import NoBackoff

from rag.core.config import RedisConfig
from rag.core.errors import ConfigError

log = logging.getLogger(__name__)


class RedisCache:
    """`Cache` on Redis with a breaker: a failure turns it off for `retry_after_s`, never raises."""

    def __init__(
        self,
        config: RedisConfig,
        *,
        client: Redis | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._where = _safe_url(config.url)
        if client is None:
            try:
                client = Redis.from_url(
                    config.url,
                    socket_timeout=config.socket_timeout_s,
                    socket_connect_timeout=config.socket_timeout_s,
                    retry=Retry(NoBackoff(), 0),  # one attempt: the breaker decides what is next
                )
            except ValueError as exc:  # an unknown scheme or a malformed URL
                raise ConfigError(f"redis.url: {exc}") from None
        self._client = client
        self._retry_after = config.retry_after_s
        self._clock = clock
        self._off_until: float | None = None
        self._failures = 0  # how many pauses have started; a call remembers it when it starts

    @property
    def available(self) -> bool:
        """False while the cache is off after a failure (searches report `cache_unavailable`)."""
        return self._off_until is None or self._clock() >= self._off_until

    async def get(self, key: str) -> bytes | None:
        """The value, or None if missing, expired or Redis failed."""
        return await self._call(lambda: self._client.get(key), None)

    async def set(self, key: str, value: bytes, ttl_s: int) -> None:
        """`SET key value EX ttl_s`; dropped if Redis failed."""
        await self._call(lambda: self._client.set(key, value, ex=ttl_s), None)

    async def get_many(self, keys: Sequence[str]) -> list[bytes | None]:
        """One `MGET`; all None if Redis failed."""
        if not keys:
            return []  # MGET without keys is an error in Redis
        values = await self._call(lambda: self._client.mget(list(keys)), None)
        return [None] * len(keys) if values is None else list(values)

    async def set_many(self, items: Sequence[tuple[str, bytes]], ttl_s: int) -> None:
        """`SET … EX` for every item in one pipeline (no transaction); dropped if Redis failed."""
        if not items:
            return

        async def write() -> None:
            async with self._client.pipeline(transaction=False) as pipe:
                for key, value in items:
                    pipe.set(key, value, ex=ttl_s)
                await pipe.execute()

        await self._call(write, None)

    async def aclose(self) -> None:
        """Close the connections, even while the cache is off; never raises."""
        try:
            await self._client.aclose()
        except Exception as exc:  # nothing to do about it: the connections are dropped anyway
            log.debug(
                "cache: closing redis at %s failed: %s: %s", self._where, type(exc).__name__, exc
            )

    async def _call(self, op: Callable[[], Awaitable[Any]], default: Any) -> Any:
        if not self.available:
            return default
        started = self._failures
        try:
            result = await cast(Awaitable[Any], op())
        except Exception as exc:  # the cache never raises (TS§10); CancelledError still does
            if started == self._failures:  # no pause has started since this call did
                self._fail(exc)
            return default
        if self._off_until is not None and started == self._failures:
            log.info("cache: redis at %s is back", self._where)
            self._off_until = None
        return result

    def _fail(self, exc: Exception) -> None:
        self._failures += 1
        self._off_until = self._clock() + self._retry_after
        log.warning(
            "cache: redis at %s failed (%s: %s); cache off for %g s",
            self._where,
            type(exc).__name__,
            exc,
            self._retry_after,
        )


def _safe_url(url: str) -> str:
    """The URL without user, password and query (`?password=` is allowed there), for logs."""
    parts = urlsplit(url)
    return parts._replace(netloc=parts.netloc.rpartition("@")[2], query="", fragment="").geturl()
