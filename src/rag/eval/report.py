"""The eval report: `eval/reports/<date>-<dataset>.md` for people and `.json` with every hit.

The Markdown names queries by id only: the report may be indexed with the repo, and query texts
there would answer the queries themselves.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rag.eval.runner import RANK_DEPTH, WARMUP, EvalRun, ModeResult, Scores


@dataclass(frozen=True)
class ReportMeta:
    """What the numbers were measured against."""

    dataset: str  # the path as given
    date: str  # YYYY-MM-DD
    pipeline_ver: str
    embed_model: str
    rerank_model: str


def _score_cells(scores: Scores) -> list[str]:
    return [f"{scores.recall:.3f}", f"{scores.mrr:.3f}", f"{scores.ndcg:.3f}"]


def _cached_cell(result: ModeResult) -> str:
    p95 = result.cached_latency(95)
    if p95 is None:
        return "—"
    total = len(result.cached_ms)
    hits = "" if result.cache_hits == total else f" ({result.cache_hits}/{total} hits)"
    return f"{p95:.1f}{hits}"


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return lines + ["| " + " | ".join(row) + " |" for row in rows]


def results_table(run: EvalRun) -> list[str]:
    """Rows are modes; columns are the metrics and the latency."""
    names = [f"Recall@{run.k}", f"MRR@{RANK_DEPTH}", f"nDCG@{RANK_DEPTH}"]
    return _table(
        ["mode", *names, "p50 ms", "p95 ms", "p95 cached ms"],
        [
            [
                r.mode.name,
                *_score_cells(r.scores()),
                f"{r.latency(50):.1f}",
                f"{r.latency(95):.1f}",
                _cached_cell(r),
            ]
            for r in run.modes
        ],
    )


def to_markdown(run: EvalRun, meta: ReportMeta) -> str:
    """The report for people: summary per mode, the same per tag, the first relevant rank."""
    k = run.k
    queries = run.modes[0].results if run.modes else []
    metric_names = [f"Recall@{k}", f"MRR@{RANK_DEPTH}", f"nDCG@{RANK_DEPTH}"]
    lines = [
        f"# Eval · {Path(meta.dataset).stem} · {meta.date}",
        "",
        f"- dataset: `{meta.dataset}`, {len(queries)} queries",
        f"- index version: {run.index_version}",
        f"- pipeline_ver: `{meta.pipeline_ver}`",
        f"- embed model: `{meta.embed_model}`",
        f"- rerank model: `{meta.rerank_model}`",
        f"- latency: {WARMUP} warm-up queries per mode, then every query without the cache; "
        "cached: every query again after a run that fills the cache",
        "",
        "## Results",
        "",
        *results_table(run),
    ]
    tags = sorted({tag for result in queries for tag in result.query.tags})
    if tags:
        lines += ["", "## By tag"]
    for tag in tags:
        count = run.modes[0].scores(tag).queries
        lines += [
            "",
            f"### {tag} ({count} queries)",
            "",
            *_table(
                ["mode", *metric_names],
                [[r.mode.name, *_score_cells(r.scores(tag))] for r in run.modes],
            ),
        ]
    lines += [
        "",
        "## First relevant rank",
        "",
        f"Rank of the first hit that answers the query, in the top {max(k, RANK_DEPTH)}; "
        "— when none does.",
        "",
        *_table(
            ["id", "tags", *(r.mode.name for r in run.modes)],
            [
                [
                    result.query.id,
                    ", ".join(result.query.tags),
                    *(_rank_cell(r.results[i].first_rank) for r in run.modes),
                ]
                for i, result in enumerate(queries)
            ],
        ),
    ]
    return "\n".join(lines) + "\n"


def _rank_cell(rank: int | None) -> str:
    return "—" if rank is None else str(rank)


def _scores_json(scores: Scores) -> dict[str, Any]:
    return {
        "queries": scores.queries,
        "recall": scores.recall,
        "mrr": scores.mrr,
        "ndcg": scores.ndcg,
    }


def to_json(run: EvalRun, meta: ReportMeta) -> dict[str, Any]:
    """Everything, with each query's text and hits, for comparing runs."""
    queries = run.modes[0].results if run.modes else []
    tags = sorted({tag for result in queries for tag in result.query.tags})
    return {
        "dataset": meta.dataset,
        "date": meta.date,
        "index_version": run.index_version,
        "pipeline_ver": meta.pipeline_ver,
        "models": {"embed": meta.embed_model, "rerank": meta.rerank_model},
        "k": run.k,
        "warmup": WARMUP,
        "modes": [
            {
                "mode": r.mode.name,
                "scores": _scores_json(r.scores()),
                "tags": {tag: _scores_json(r.scores(tag)) for tag in tags},
                "latency_ms": {
                    "p50": r.latency(50),
                    "p95": r.latency(95),
                    "p95_cached": r.cached_latency(95),
                },
                "cache_hits": r.cache_hits,
                "queries": [
                    {
                        "id": q.query.id,
                        "query": q.query.query,
                        "tags": q.query.tags,
                        "recall": q.recall,
                        "reciprocal_rank": q.reciprocal_rank,
                        "ndcg": q.ndcg,
                        "first_rank": q.first_rank,
                        "latency_ms": q.latency_ms,
                        "hits": [
                            {
                                "rank": h.rank,
                                "source_id": h.source_id,
                                "path": h.path,
                                "lines": [h.start_line, h.end_line],
                                "pages": [h.page_start, h.page_end] if h.page_start else None,
                                "breadcrumbs": h.breadcrumbs,
                                "score": h.score,
                            }
                            for h in q.hits
                        ],
                    }
                    for q in r.results
                ],
            }
            for r in run.modes
        ],
    }


def write_reports(run: EvalRun, meta: ReportMeta, out: Path) -> tuple[Path, Path]:
    """Write `<date>-<dataset>.md` and `.json` into `out`; a run on the same day replaces them."""
    out.mkdir(parents=True, exist_ok=True)
    name = f"{meta.date}-{Path(meta.dataset).stem}"
    markdown, data = out / f"{name}.md", out / f"{name}.json"
    markdown.write_text(to_markdown(run, meta), encoding="utf-8")
    data.write_text(json.dumps(to_json(run, meta), ensure_ascii=False, indent=2) + "\n", "utf-8")
    return markdown, data
