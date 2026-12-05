"""Run a dataset through the search pipeline in several modes: quality, then latency.

Per mode:
1. `WARMUP` queries, not measured (models and connections warm up);
2. every query without the cache (`use_cache=False`): the hits for the metrics and the latency
   for p50/p95;
3. every query twice with the cache: the first run fills it, the second gives p95 cached.

A degraded answer (no embedder, no reranker) would measure a different mode, so the run stops.
"""

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Protocol

from rag.core.api import SearchHit, SearchRequest, SearchResponse
from rag.core.types import SearchMode
from rag.eval.dataset import EvalQuery
from rag.eval.metrics import first_rank, ndcg_at, percentile, recall_at, reciprocal_rank

WARMUP = 3
RANK_DEPTH = 10  # MRR@10 and nDCG@10
MAX_CHARS = 50000  # the largest budget: it must not cut hits out of the metrics
MODES: tuple[SearchMode, ...] = ("bm25", "dense", "hybrid")
_BY_NAME: dict[str, SearchMode] = {m: m for m in MODES}


class EvalError(RuntimeError):
    """The run cannot give honest numbers (a degraded answer, a changing index)."""


class Searcher(Protocol):
    """What `Retriever` offers to the eval."""

    async def search(self, request: SearchRequest, *, use_cache: bool = True) -> SearchResponse:
        """Answer one request (TS§9)."""
        ...


@dataclass(frozen=True)
class EvalMode:
    """A column of the comparison: a search mode, with or without the reranker."""

    mode: SearchMode
    rerank: bool

    @property
    def name(self) -> str:
        """`hybrid+rerank` or `bm25`."""
        return f"{self.mode}+rerank" if self.rerank else self.mode


def parse_modes(text: str) -> list[EvalMode]:
    """`bm25,dense,hybrid,hybrid+rerank` → modes; each is `<mode>` or `<mode>+rerank`."""
    modes: list[EvalMode] = []
    for raw in text.split(","):
        name = raw.strip()
        base, plus, suffix = name.partition("+")
        search_mode = _BY_NAME.get(base)
        if search_mode is None or (plus and suffix != "rerank"):
            allowed = ", ".join(f"{m}, {m}+rerank" for m in MODES)
            raise ValueError(f"unknown mode {name!r}; use {allowed}")
        mode = EvalMode(search_mode, bool(plus))
        if mode in modes:
            raise ValueError(f"mode {name!r} is given twice")
        modes.append(mode)
    return modes


@dataclass(frozen=True)
class QueryResult:
    """One query in one mode."""

    query: EvalQuery
    hits: list[SearchHit]
    recall: float
    reciprocal_rank: float
    ndcg: float
    first_rank: int | None  # of a relevant hit, in all the hits
    latency_ms: float


@dataclass(frozen=True)
class Scores:
    """Means over a group of queries."""

    queries: int
    recall: float
    mrr: float
    ndcg: float


@dataclass
class ModeResult:
    """All queries in one mode, with latency."""

    mode: EvalMode
    results: list[QueryResult] = field(default_factory=lambda: [])
    cached_ms: list[float] = field(default_factory=lambda: [])
    cache_hits: int = 0

    def scores(self, tag: str | None = None) -> Scores:
        """Mean Recall@k, MRR@10 and nDCG@10, over the queries with `tag` (or all)."""
        chosen = [r for r in self.results if tag is None or tag in r.query.tags]
        n = len(chosen)
        if not n:
            return Scores(0, 0.0, 0.0, 0.0)
        return Scores(
            n,
            sum(r.recall for r in chosen) / n,
            sum(r.reciprocal_rank for r in chosen) / n,
            sum(r.ndcg for r in chosen) / n,
        )

    def latency(self, p: float) -> float:
        """Percentile of the latency without the cache, ms."""
        return percentile([r.latency_ms for r in self.results], p)

    def cached_latency(self, p: float) -> float | None:
        """Percentile of the cached run, ms; None when the cache answered nothing."""
        return percentile(self.cached_ms, p) if self.cache_hits else None


@dataclass
class EvalRun:
    """Every mode, against one index version."""

    k: int
    index_version: int
    modes: list[ModeResult]


def _request(query: EvalQuery, mode: EvalMode, k: int) -> SearchRequest:
    return SearchRequest(
        query=query.query,
        top_k=max(k, RANK_DEPTH),
        filters=query.filters,
        mode=mode.mode,
        rerank=mode.rerank,
        max_chars=MAX_CHARS,
    )


async def run_eval(
    searcher: Searcher,
    queries: Sequence[EvalQuery],
    modes: Sequence[EvalMode],
    *,
    k: int,
    clock: Callable[[], float] = time.perf_counter,
) -> EvalRun:
    """Measure every mode on every query (see the module docstring)."""
    versions: set[int] = set()

    async def timed(request: SearchRequest, *, use_cache: bool) -> tuple[SearchResponse, float]:
        start = clock()
        response = await searcher.search(request, use_cache=use_cache)
        took = (clock() - start) * 1000
        versions.add(response.index_version)
        if len(versions) > 1:
            raise EvalError(f"the index changed during the run: versions {sorted(versions)}")
        return response, took

    results: list[ModeResult] = []
    for mode in modes:
        result = ModeResult(mode)
        for i in range(WARMUP):
            await timed(_request(queries[i % len(queries)], mode, k), use_cache=False)
        for query in queries:
            response, took = await timed(_request(query, mode, k), use_cache=False)
            degraded = [d for d in response.degraded if d != "cache_unavailable"]
            if degraded:
                raise EvalError(
                    f"{mode.name}: {query.id}: {', '.join(degraded)}; "
                    "the numbers would not measure this mode"
                )
            result.results.append(_score(query, response.hits, k, took))
        for query in queries:
            await timed(_request(query, mode, k), use_cache=True)
            response, took = await timed(_request(query, mode, k), use_cache=True)
            result.cached_ms.append(took)
            result.cache_hits += response.cache_hit
        results.append(result)
    return EvalRun(k=k, index_version=versions.pop() if versions else 0, modes=results)


def _score(query: EvalQuery, hits: list[SearchHit], k: int, took: float) -> QueryResult:
    found = [
        frozenset(i for i, item in enumerate(query.relevant) if item.matches(hit)) for hit in hits
    ]
    n = len(query.relevant)
    return QueryResult(
        query=query,
        hits=hits,
        recall=recall_at(found, n, k),
        reciprocal_rank=reciprocal_rank(found, RANK_DEPTH),
        ndcg=ndcg_at(found, n, RANK_DEPTH),
        first_rank=first_rank(found),
        latency_ms=took,
    )
