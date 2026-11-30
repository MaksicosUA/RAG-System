"""HTTP clients of the model server (TS§7.2); they work with a real TEI just the same.

Retries: only connection errors and 5xx answers, `retries` more times, after `0.2 * 3**i` s;
then `ProviderUnavailable`. A 4xx answer, a read timeout or a malformed answer is not retried
and also becomes `ProviderUnavailable`, so callers have a single failure to handle.
"""

import asyncio
import math
from collections.abc import Awaitable, Callable, Sequence
from typing import Any, TypeGuard

import httpx

from rag.core.config import ModelsConfig
from rag.core.errors import ProviderUnavailable

Sleep = Callable[[float], Awaitable[None]]
# The connection was never made or broke before an answer: safe to send again.
_RETRIED = (httpx.ConnectError, httpx.ConnectTimeout, httpx.RemoteProtocolError)


class _Endpoint:
    def __init__(
        self,
        url: str,
        read_timeout: float,
        config: ModelsConfig,
        client: httpx.AsyncClient | None,
        sleep: Sleep,
    ) -> None:
        self.url = url
        self._timeout = httpx.Timeout(read_timeout, connect=config.timeout_s.connect)
        self._retries = config.retries
        self._client = client or httpx.AsyncClient()
        self._own = client is None
        self._sleep = sleep

    async def post(self, payload: dict[str, Any]) -> Any:
        problem = ""
        for attempt in range(self._retries + 1):
            if attempt:
                await self._sleep(0.2 * 3 ** (attempt - 1))
            try:
                response = await self._client.post(self.url, json=payload, timeout=self._timeout)
            except _RETRIED as exc:
                problem = f"cannot connect: {type(exc).__name__}: {exc}"
                continue
            except httpx.TimeoutException as exc:
                raise ProviderUnavailable(f"{self.url}: timed out ({type(exc).__name__})") from None
            except httpx.HTTPError as exc:
                raise ProviderUnavailable(f"{self.url}: {type(exc).__name__}: {exc}") from None
            if response.status_code >= 500:
                problem = f"HTTP {response.status_code}: {_error_text(response)}"
                continue
            if response.status_code >= 400:
                raise ProviderUnavailable(
                    f"{self.url}: rejected, HTTP {response.status_code}: {_error_text(response)}"
                )
            try:
                return response.json()
            except ValueError:
                raise ProviderUnavailable(f"{self.url}: the answer is not JSON") from None
        raise ProviderUnavailable(f"{self.url}: {problem} (after {self._retries + 1} attempts)")

    async def aclose(self) -> None:
        if self._own:
            await self._client.aclose()


def _error_text(response: httpx.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        return response.text[:200]
    return str(body.get("error", body)) if isinstance(body, dict) else str(body)[:200]


def _number(value: object) -> TypeGuard[int | float]:
    return isinstance(value, int | float) and not isinstance(value, bool)  # JSON true is no 1


def _integer(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _bad(url: str, what: str) -> ProviderUnavailable:
    return ProviderUnavailable(f"{url}: malformed answer: {what}")


class HttpEmbedder:
    """`DenseEmbedder` over `POST {embed_url}/embed`."""

    def __init__(
        self,
        config: ModelsConfig,
        *,
        client: httpx.AsyncClient | None = None,
        sleep: Sleep = asyncio.sleep,
    ) -> None:
        url = config.embed_url.rstrip("/") + "/embed"
        self._endpoint = _Endpoint(url, config.timeout_s.embed, config, client, sleep)
        self._batch = config.embed_batch_size
        self._dim = config.embed_dim
        self._instruction = config.query_instruction

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Vectors of `texts` in order, sent in batches of `embed_batch_size`, no instruction."""
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self._batch):
            vectors += await self._embed(list(texts[start : start + self._batch]))
        return vectors

    async def embed_query(self, text: str) -> list[float]:
        """Vector of a query, with the Qwen3 instruction in front."""
        (vector,) = await self._embed([f"Instruct: {self._instruction}\nQuery:{text}"])
        return vector

    async def aclose(self) -> None:
        """Close the HTTP client if this embedder created it."""
        await self._endpoint.aclose()

    async def _embed(self, batch: list[str]) -> list[list[float]]:
        url = self._endpoint.url
        answer = await self._endpoint.post({"inputs": batch, "normalize": True, "truncate": True})
        if not isinstance(answer, list) or len(answer) != len(batch):
            raise _bad(url, f"expected {len(batch)} vectors")
        for vector in answer:
            if not isinstance(vector, list) or len(vector) != self._dim:
                raise _bad(url, f"expected vectors of {self._dim} numbers")
            if not all(_number(x) and math.isfinite(x) for x in vector):
                raise _bad(url, "a vector has a non-number")
        return [[float(x) for x in vector] for vector in answer]


class HttpReranker:
    """`Reranker` over `POST {rerank_url}/rerank`; scores come back in the order of the input."""

    def __init__(
        self,
        config: ModelsConfig,
        *,
        client: httpx.AsyncClient | None = None,
        sleep: Sleep = asyncio.sleep,
    ) -> None:
        url = config.rerank_url.rstrip("/") + "/rerank"
        self._endpoint = _Endpoint(url, config.timeout_s.rerank, config, client, sleep)

    async def rerank(self, query: str, passages: Sequence[str]) -> list[float]:
        """Sigmoid scores in [0, 1] of each passage, in the order of `passages`."""
        if not passages:
            return []
        url = self._endpoint.url
        payload = {"query": query, "texts": list(passages), "raw_scores": False, "truncate": True}
        answer = await self._endpoint.post(payload)
        scores: dict[int, float] = {}
        if not isinstance(answer, list):
            raise _bad(url, "expected a list")
        for item in answer:
            index = item.get("index") if isinstance(item, dict) else None
            score = item.get("score") if isinstance(item, dict) else None
            if not _integer(index) or not 0 <= index < len(passages) or index in scores:
                raise _bad(url, f"bad or repeated index {index!r}")
            if not _number(score) or not 0 <= score <= 1:
                raise _bad(url, f"score {score!r} is not within [0, 1]")
            scores[index] = float(score)
        if len(scores) != len(passages):
            raise _bad(url, f"{len(scores)} scores for {len(passages)} passages")
        return [scores[i] for i in range(len(passages))]

    async def aclose(self) -> None:
        """Close the HTTP client if this reranker created it."""
        await self._endpoint.aclose()
