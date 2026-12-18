"""TEI-compatible HTTP API of the model server (TS§7.1); no torch here.

The models come from a loader that runs in a thread once the server listens: until it
returns, every endpoint answers 503. Calls to one model are serialized (a lock per model,
held until the call is done even if its request is cancelled) and run in a thread, so the
event loop keeps answering `/health`. Needs the `models` group (fastapi): without it, pyright
cannot see those imports, so missing imports are not reported in this file.
"""
# pyright: reportMissingImports=false

import asyncio
import logging
import math
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Literal, Protocol

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel

log = logging.getLogger(__name__)

ErrorType = Literal["Validation", "Overloaded", "Backend"]


class EmbedModel(Protocol):
    """The embedding model as the server uses it."""

    max_length: int  # tokens; longer inputs are truncated

    def length(self, text: str) -> int:
        """Tokens of `text` as the model sees it (special tokens included)."""
        ...

    def embed(self, texts: Sequence[str], normalize: bool) -> list[list[float]]:
        """One vector per text, in order."""
        ...


class RerankModel(Protocol):
    """The cross-encoder as the server uses it."""

    max_length: int  # tokens of a (query, text) pair

    def length(self, query: str, text: str) -> int:
        """Tokens of the pair as the model sees it."""
        ...

    def logits(self, query: str, texts: Sequence[str]) -> list[float]:
        """Raw relevance of each text to the query, in order."""
        ...


@dataclass(frozen=True, slots=True)
class Models:
    """The loaded models and the device they run on; no reranker when rerank is off (ADR-018)."""

    embed: EmbedModel
    rerank: RerankModel | None
    device: str


class EmbedRequest(BaseModel):
    """`POST /embed`; unknown TEI fields are ignored."""

    inputs: str | list[str]
    normalize: bool = True
    truncate: bool = True


class RerankRequest(BaseModel):
    """`POST /rerank`; unknown TEI fields are ignored."""

    query: str
    texts: list[str]
    raw_scores: bool = False
    truncate: bool = True


class RankedText(BaseModel):
    """One `/rerank` result: the input position and its score."""

    index: int
    score: float


class _Failure(Exception):
    def __init__(self, status: int, message: str, error_type: ErrorType) -> None:
        super().__init__(message)
        self.status = status
        self.message = message
        self.error_type: ErrorType = error_type


def _error(status: int, message: str, error_type: ErrorType) -> JSONResponse:
    return JSONResponse({"error": message, "error_type": error_type}, status_code=status)


def sigmoid(x: float) -> float:
    """1 / (1 + e^-x) without overflow for any finite x."""
    if x >= 0:
        return 1 / (1 + math.exp(-x))
    e = math.exp(x)
    return e / (1 + e)


class _State:
    def __init__(self) -> None:
        self.models: Models | None = None
        self.failure: str | None = None
        self.embed_lock = asyncio.Lock()
        self.rerank_lock = asyncio.Lock()

    async def load(self, loader: Callable[[], Models]) -> None:
        try:
            self.models = await asyncio.to_thread(loader)
        except Exception as exc:
            log.exception("loading the models failed")
            self.failure = f"loading the models failed: {exc}"
        else:
            log.info("models loaded on %s", self.models.device)

    def ready(self) -> Models:
        if self.models is None:
            raise _Failure(503, self.failure or "the models are still loading", "Backend")
        return self.models


def create_app(
    load: Callable[[], Models],
    *,
    embed_model: str,
    rerank_model: str | None,
    max_batch_inputs: int,
    max_rerank_texts: int,
) -> FastAPI:
    """The server app; `load` runs in a thread after startup and returns the models.

    `rerank_model` is None when rerank is switched off (ADR-018): `/rerank` answers 503 and
    `/health` reports `"rerank_model": null`.
    """
    state = _State()

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        loading = asyncio.create_task(state.load(load))
        yield
        if not loading.done():
            loading.cancel()  # the thread itself cannot be stopped; the process is exiting

    app = FastAPI(title="rag model server", lifespan=lifespan, docs_url=None, redoc_url=None)

    @app.exception_handler(_Failure)
    async def _failure(_: Request, exc: _Failure) -> JSONResponse:
        return _error(exc.status, exc.message, exc.error_type)

    @app.exception_handler(RequestValidationError)
    async def _invalid(_: Request, exc: RequestValidationError) -> JSONResponse:
        problems = "; ".join(
            f"{'.'.join(str(p) for p in e['loc'][1:]) or 'body'}: {e['msg']}" for e in exc.errors()
        )
        return _error(422, problems, "Validation")

    @app.get("/health")
    async def health() -> dict[str, str | None]:
        models = state.ready()
        return {
            "status": "ok",
            "embed_model": embed_model,
            "rerank_model": rerank_model,
            "device": models.device,
        }

    @app.post("/embed")
    async def embed(request: EmbedRequest) -> list[list[float]]:
        models = state.ready()
        texts = [request.inputs] if isinstance(request.inputs, str) else request.inputs
        _check_count(len(texts), max_batch_inputs, "batch size")
        if not request.truncate:
            lengths = await _call(None, lambda: [models.embed.length(t) for t in texts])
            _check_length(max(lengths), models.embed.max_length)
        return await _call(state.embed_lock, models.embed.embed, texts, request.normalize)

    @app.post("/rerank")
    async def rerank(request: RerankRequest) -> list[RankedText]:
        models = state.ready()
        reranker = models.rerank
        if reranker is None:
            raise _Failure(503, "rerank disabled", "Backend")
        query, texts = request.query, request.texts
        _check_count(len(texts), max_rerank_texts, "number of texts")
        if not request.truncate:
            lengths = await _call(None, lambda: [reranker.length(query, t) for t in texts])
            _check_length(max(lengths), reranker.max_length)
        logits = await _call(state.rerank_lock, reranker.logits, query, texts)
        scores = logits if request.raw_scores else [sigmoid(x) for x in logits]
        ranked = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
        return [RankedText(index=i, score=scores[i]) for i in ranked]

    return app


async def _call[**P, R](
    lock: asyncio.Lock | None, function: Callable[P, R], *args: P.args, **kwargs: P.kwargs
) -> R:
    """Run a model or tokenizer call in a thread; its failure is a 500 Backend error.

    With `lock`, the lock is held until the thread is done, also when the request is cancelled
    (a client that went away): the thread cannot be stopped, so the next call has to wait.
    """
    if lock is not None:
        await lock.acquire()
    work = asyncio.ensure_future(asyncio.to_thread(function, *args, **kwargs))

    def done(finished: asyncio.Future[R]) -> None:
        if lock is not None:
            lock.release()
        if not finished.cancelled():
            finished.exception()  # retrieved here too, in case the request is gone

    work.add_done_callback(done)
    try:
        return await asyncio.shield(work)
    except Exception as exc:
        log.exception("model call failed")
        raise _Failure(500, f"{type(exc).__name__}: {exc}", "Backend") from None


def _check_count(count: int, limit: int, what: str) -> None:
    if count == 0:
        raise _Failure(422, "inputs cannot be empty", "Validation")
    if count > limit:
        raise _Failure(413, f"{what} {count} is over the limit of {limit}", "Validation")


def _check_length(longest: int, limit: int) -> None:
    if longest > limit:
        raise _Failure(
            413, f"an input has {longest} tokens, over the limit of {limit}", "Validation"
        )
