"""`rag eval`: the runner over a scripted searcher, the report and the command."""

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from rag import cli
from rag.cache import PIPELINE_VERSION
from rag.core.api import SearchHit, SearchRequest, SearchResponse
from rag.core.types import Degraded
from rag.eval.dataset import EvalQuery
from rag.eval.report import ReportMeta, to_json, to_markdown, write_reports
from rag.eval.runner import EvalError, EvalMode, parse_modes, run_eval
from rag.ingest.manifest import DocRow, Manifest


def hit(rank: int, path: str, **fields: Any) -> SearchHit:
    """A hit with defaults for everything but the path."""
    base: dict[str, Any] = {
        "rank": rank, "chunk_ids": [f"c{rank}"], "doc_id": path, "source_id": "repo",
        "path": path, "doc_type": "code", "language": "python", "symbol": None,
        "breadcrumbs": [], "start_line": 1, "end_line": 10, "page_start": None,
        "page_end": None, "score": 1 / rank, "text": "t",
    }  # fmt: skip
    return SearchHit(**{**base, **fields})


def query(id_: str, *relevant: str, tags: list[str] | None = None) -> EvalQuery:
    """A query whose relevant items are whole documents."""
    return EvalQuery(
        id=id_,
        query=f"text of {id_}",
        relevant=[{"path": p} for p in relevant],  # type: ignore[misc]
        tags=tags or [],
    )


@dataclass
class Call:
    """What the searcher was asked."""

    query: str
    mode: str
    rerank: bool
    use_cache: bool
    top_k: int
    max_chars: int


@dataclass
class FakeSearcher:
    """Answers each query with the paths in `ranking[(mode name, query text)]`, else `default`.

    The cache answers a request it has seen with `use_cache=True` before, unless `cache_down`.
    """

    ranking: dict[tuple[str, str], list[str]] = field(default_factory=lambda: {})
    default: list[str] = field(default_factory=lambda: ["src/other.py"])
    degraded: dict[tuple[str, str], list[Degraded]] = field(default_factory=lambda: {})
    versions: list[int] = field(default_factory=lambda: [])  # index version per call, then 4
    cache_down: bool = False
    calls: list[Call] = field(default_factory=lambda: [])
    _cached: set[tuple[str, str, bool]] = field(default_factory=lambda: set())

    async def search(self, request: SearchRequest, *, use_cache: bool = True) -> SearchResponse:
        name = f"{request.mode}+rerank" if request.rerank else request.mode
        self.calls.append(
            Call(
                request.query,
                request.mode,
                request.rerank,
                use_cache,
                request.top_k,
                request.max_chars,
            )
        )
        key = (request.query, request.mode, request.rerank)
        cache_hit = use_cache and not self.cache_down and key in self._cached
        if use_cache and not self.cache_down:
            self._cached.add(key)
        paths = self.ranking.get((name, request.query), self.default)
        degraded = list(self.degraded.get((name, request.query), []))
        if self.cache_down:  # flagged even without the cache, as Retriever does
            degraded.append("cache_unavailable")
        version = self.versions.pop(0) if self.versions else 4
        return SearchResponse(
            query=request.query,
            mode=request.mode,
            reranked=request.rerank,
            degraded=degraded,
            index_version=version,
            hits=[hit(i, p) for i, p in enumerate(paths, start=1)],
            truncated=False,
            cache_hit=cache_hit,
        )


class StepClock:
    """Each search takes the next of `steps` seconds (cycling); the clock is read twice."""

    def __init__(self, steps: list[float]) -> None:
        self._steps = steps
        self._i = 0
        self._now = 0.0
        self._started = False

    def __call__(self) -> float:
        if self._started:
            self._now += self._steps[self._i % len(self._steps)]
            self._i += 1
        self._started = not self._started
        return self._now


# --- modes -------------------------------------------------------------------------------


def test_modes_are_parsed() -> None:
    assert [m.name for m in parse_modes("bm25, dense,hybrid,hybrid+rerank")] == [
        "bm25", "dense", "hybrid", "hybrid+rerank",
    ]  # fmt: skip
    assert parse_modes("dense+rerank") == [EvalMode("dense", True)]


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("fuzzy", "unknown mode 'fuzzy'"),
        ("hybrid+boost", "unknown mode 'hybrid\\+boost'"),
        ("hybrid+", "unknown mode 'hybrid\\+'"),
        ("", "unknown mode ''"),
        ("bm25,bm25", "mode 'bm25' is given twice"),
    ],
)
def test_bad_modes(text: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        parse_modes(text)


# --- the run -------------------------------------------------------------------------------

Q1 = query("q1", "src/a.py", tags=["code", "exact-identifier"])
Q2 = query("q2", "docs/b.md", tags=["docs"])
# Per mode: 3 warm-up searches, 2 measured, then two runs each with the cache (fill, measure).
STEPS = [0.5, 0.5, 0.5, 0.010, 0.030, 0.001, 0.002, 0.001, 0.002]


def _searcher() -> FakeSearcher:
    return FakeSearcher(
        ranking={
            ("bm25", Q1.query): ["src/a.py"],
            ("bm25", Q2.query): ["src/x.py", "docs/b.md"],
            ("hybrid+rerank", Q1.query): ["src/a.py"],
            ("hybrid+rerank", Q2.query): ["docs/b.md"],
        }
    )


async def test_the_run_warms_up_measures_without_the_cache_then_with_it() -> None:
    searcher = _searcher()
    run = await run_eval(searcher, [Q1, Q2], parse_modes("bm25,hybrid+rerank"), k=5,
                         clock=StepClock(STEPS))  # fmt: skip
    bm25 = [c for c in searcher.calls if c.mode == "bm25"]
    assert [(c.query, c.use_cache) for c in bm25] == [
        (Q1.query, False), (Q2.query, False), (Q1.query, False),  # warm-up
        (Q1.query, False), (Q2.query, False),  # measured
        (Q1.query, True), (Q1.query, True), (Q2.query, True), (Q2.query, True),  # cached
    ]  # fmt: skip
    assert {(c.top_k, c.max_chars, c.rerank) for c in bm25} == {(10, 50000, False)}
    assert {c.rerank for c in searcher.calls if c.mode == "hybrid"} == {True}
    plain, reranked = run.modes
    assert run.index_version == 4 and run.k == 5
    assert [r.first_rank for r in plain.results] == [1, 2]
    scores = plain.scores()
    assert (scores.queries, scores.recall, scores.mrr) == (2, 1.0, 0.75)
    assert scores.ndcg == pytest.approx((1 + 0.630930) / 2, abs=1e-6)
    assert plain.scores("docs").mrr == 0.5 and plain.scores("code").mrr == 1.0
    assert plain.scores("absent").queries == 0
    assert reranked.scores().ndcg == 1.0
    assert [round(r.latency_ms, 6) for r in plain.results] == [10.0, 30.0]
    assert (round(plain.latency(50), 6), round(plain.latency(95), 6)) == (10.0, 30.0)
    assert plain.cache_hits == 2 and plain.cached_latency(95) == pytest.approx(2.0)


async def test_k_beyond_ten_asks_for_k_hits() -> None:
    searcher = _searcher()
    await run_eval(searcher, [Q1], parse_modes("bm25"), k=20)
    assert {c.top_k for c in searcher.calls} == {20}


async def test_a_degraded_answer_stops_the_run() -> None:
    searcher = _searcher()
    searcher.degraded[("hybrid+rerank", Q2.query)] = ["reranker_unavailable"]
    with pytest.raises(EvalError, match="hybrid\\+rerank: q2: reranker_unavailable"):
        await run_eval(searcher, [Q1, Q2], parse_modes("bm25,hybrid+rerank"), k=10)


async def test_without_the_cache_there_is_no_cached_latency() -> None:
    searcher = _searcher()
    searcher.cache_down = True  # every cached search is flagged cache_unavailable
    run = await run_eval(searcher, [Q1, Q2], parse_modes("bm25"), k=10)
    assert run.modes[0].cache_hits == 0 and run.modes[0].cached_latency(95) is None
    assert run.modes[0].scores().recall == 1.0


async def test_a_changing_index_stops_the_run() -> None:
    searcher = _searcher()
    searcher.versions = [4, 4, 4, 4, 5]
    with pytest.raises(EvalError, match=r"the index changed during the run: versions \[4, 5\]"):
        await run_eval(searcher, [Q1, Q2], parse_modes("bm25"), k=10)


# --- the report ----------------------------------------------------------------------------

META = ReportMeta(
    dataset="eval/datasets/set.jsonl",
    date="2026-12-05",
    pipeline_ver="1:abcd1234",
    embed_model="embed-m",
    rerank_model="rerank-m",
)


async def test_the_markdown_report() -> None:
    run = await run_eval(_searcher(), [Q1, Q2], parse_modes("bm25,hybrid+rerank"), k=10,
                         clock=StepClock(STEPS))  # fmt: skip
    assert to_markdown(run, META) == (
        "# Eval · set · 2026-12-05\n"
        "\n"
        "- dataset: `eval/datasets/set.jsonl`, 2 queries\n"
        "- index version: 4\n"
        "- pipeline_ver: `1:abcd1234`\n"
        "- embed model: `embed-m`\n"
        "- rerank model: `rerank-m`\n"
        "- latency: 3 warm-up queries per mode, then every query without the cache; "
        "cached: every query again after a run that fills the cache\n"
        "\n"
        "## Results\n"
        "\n"
        "| mode | Recall@10 | MRR@10 | nDCG@10 | p50 ms | p95 ms | p95 cached ms |\n"
        "|---|---|---|---|---|---|---|\n"
        "| bm25 | 1.000 | 0.750 | 0.815 | 10.0 | 30.0 | 2.0 |\n"
        "| hybrid+rerank | 1.000 | 1.000 | 1.000 | 10.0 | 30.0 | 2.0 |\n"
        "\n"
        "## By tag\n"
        "\n"
        "### code (1 queries)\n"
        "\n"
        "| mode | Recall@10 | MRR@10 | nDCG@10 |\n"
        "|---|---|---|---|\n"
        "| bm25 | 1.000 | 1.000 | 1.000 |\n"
        "| hybrid+rerank | 1.000 | 1.000 | 1.000 |\n"
        "\n"
        "### docs (1 queries)\n"
        "\n"
        "| mode | Recall@10 | MRR@10 | nDCG@10 |\n"
        "|---|---|---|---|\n"
        "| bm25 | 1.000 | 0.500 | 0.631 |\n"
        "| hybrid+rerank | 1.000 | 1.000 | 1.000 |\n"
        "\n"
        "### exact-identifier (1 queries)\n"
        "\n"
        "| mode | Recall@10 | MRR@10 | nDCG@10 |\n"
        "|---|---|---|---|\n"
        "| bm25 | 1.000 | 1.000 | 1.000 |\n"
        "| hybrid+rerank | 1.000 | 1.000 | 1.000 |\n"
        "\n"
        "## First relevant rank\n"
        "\n"
        "Rank of the first hit that answers the query, in the top 10; — when none does.\n"
        "\n"
        "| id | tags | bm25 | hybrid+rerank |\n"
        "|---|---|---|---|\n"
        "| q1 | code, exact-identifier | 1 | 1 |\n"
        "| q2 | docs | 2 | 1 |\n"
    )
    assert "text of q1" not in to_markdown(run, META)  # ids only: the report may be indexed


async def test_a_partly_cached_run_and_a_missed_query_in_the_report() -> None:
    searcher = _searcher()
    searcher.ranking[("bm25", Q2.query)] = ["src/x.py"]
    run = await run_eval(searcher, [Q1, Q2], parse_modes("bm25"), k=10,
                         clock=StepClock(STEPS))  # fmt: skip
    run.modes[0].cache_hits = 1
    markdown = to_markdown(run, META)
    assert "| bm25 | 0.500 | 0.500 | 0.500 | 10.0 | 30.0 | 2.0 (1/2 hits) |" in markdown
    assert "| q2 | docs | — |" in markdown
    run.modes[0].cache_hits = 0
    assert "| bm25 | 0.500 | 0.500 | 0.500 | 10.0 | 30.0 | — |" in to_markdown(run, META)


async def test_the_json_report_has_every_hit(tmp_path: Path) -> None:
    run = await run_eval(_searcher(), [Q1, Q2], parse_modes("bm25"), k=10,
                         clock=StepClock(STEPS))  # fmt: skip
    markdown, data = write_reports(run, META, tmp_path / "out")
    assert (markdown.name, data.name) == ("2026-12-05-set.md", "2026-12-05-set.json")
    assert markdown.read_text(encoding="utf-8") == to_markdown(run, META)
    report = json.loads(data.read_text(encoding="utf-8"))
    assert report == json.loads(json.dumps(to_json(run, META)))
    assert (report["index_version"], report["pipeline_ver"], report["k"]) == (4, "1:abcd1234", 10)
    assert report["models"] == {"embed": "embed-m", "rerank": "rerank-m"}
    (mode,) = report["modes"]
    assert mode["scores"] == {"queries": 2, "recall": 1.0, "mrr": 0.75,
                              "ndcg": pytest.approx(0.815465, abs=1e-6)}  # fmt: skip
    assert set(mode["tags"]) == {"code", "docs", "exact-identifier"}
    assert mode["latency_ms"]["p95_cached"] == pytest.approx(2.0)
    second = mode["queries"][1]
    assert (second["id"], second["query"], second["first_rank"]) == ("q2", Q2.query, 2)
    assert [(h["rank"], h["path"], h["lines"]) for h in second["hits"]] == [
        (1, "src/x.py", [1, 10]), (2, "docs/b.md", [1, 10]),
    ]  # fmt: skip


# --- rag eval ------------------------------------------------------------------------------

runner = CliRunner()


def _row(source_id: str, path: str) -> DocRow:
    return DocRow(
        doc_id=f"{source_id}:{path}", source_id=source_id, path=path, doc_type="code",
        content_hash="h", mtime=1.0, size=1, chunk_count=1, bm25_terms=1,
        indexed_at="2026-12-05T10:00:00Z", status="ok", error=None,
    )  # fmt: skip


@dataclass
class _Services:
    retriever: FakeSearcher


@pytest.fixture
def cli_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeSearcher:
    data = tmp_path / "data"
    data.mkdir()
    with Manifest.open(data / "state.db") as manifest:
        for path in ("src/a.py", "docs/b.md"):
            manifest.save(_row("repo", path))
        manifest.save(replace(_row("repo", "src/broken.py"), status="error", error="bad"))
    (tmp_path / "rag.yaml").write_text(f"data_dir: {data}\n")
    monkeypatch.setenv("RAG_CONFIG", str(tmp_path / "rag.yaml"))
    lines = [json.dumps(q.model_dump(mode="json")) for q in (Q1, Q2)]
    (tmp_path / "set.jsonl").write_text("\n".join(lines) + "\n")
    monkeypatch.chdir(tmp_path)
    searcher = _searcher()

    @asynccontextmanager
    async def services(settings: Any) -> AsyncIterator[_Services]:
        yield _Services(searcher)

    monkeypatch.setattr(cli, "_searcher", services)
    return searcher


def test_rag_eval_writes_the_reports_and_prints_the_table(cli_env: FakeSearcher) -> None:
    result = runner.invoke(
        cli.app, ["eval", "--dataset", "set.jsonl", "--modes", "bm25,hybrid+rerank", "--out", "r"]
    )
    assert result.exit_code == 0, result.output
    lines = result.stdout.splitlines()
    assert lines[0] == "| mode | Recall@10 | MRR@10 | nDCG@10 | p50 ms | p95 ms | p95 cached ms |"
    assert lines[2].startswith("| bm25 | 1.000 | 0.750 | 0.815 | ")
    assert lines[3].startswith("| hybrid+rerank | 1.000 | 1.000 | 1.000 | ")
    (markdown,) = Path("r").glob("*-set.md")
    assert f"- pipeline_ver: `{PIPELINE_VERSION}:" in markdown.read_text(encoding="utf-8")
    assert "- embed model: `Qwen/Qwen3-Embedding-0.6B`" in markdown.read_text(encoding="utf-8")
    assert len(list(Path("r").glob("*-set.json"))) == 1
    assert f"report: {Path('r') / markdown.name}" in result.stdout
    assert {c.mode for c in cli_env.calls} == {"bm25", "hybrid"}


def test_rag_eval_refuses_a_dataset_that_does_not_fit_the_index(cli_env: FakeSearcher) -> None:
    with Path("set.jsonl").open("a") as f:
        for gone in (query("q3", "src/gone.py"), query("q4", "src/broken.py")):
            f.write(json.dumps(gone.model_dump(mode="json")) + "\n")
    result = runner.invoke(cli.app, ["eval", "--dataset", "set.jsonl"])
    assert result.exit_code == 1
    assert (
        "the dataset does not fit the index (2): q3: src/gone.py is not in the index; "
        "q4: src/broken.py is not in the index"  # a document that failed to load has no chunks
    ) in result.output.replace("\n", "")
    assert cli_env.calls == []


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["--modes", "fuzzy"], "unknown mode 'fuzzy'"),
        (["--k", "51"], "equal to 50"),
    ],
)
def test_rag_eval_bad_arguments(cli_env: FakeSearcher, argv: list[str], message: str) -> None:
    result = runner.invoke(cli.app, ["eval", "--dataset", "set.jsonl", *argv])
    assert result.exit_code == 2 and message in result.output
    assert cli_env.calls == []


def test_rag_eval_bad_dataset(cli_env: FakeSearcher) -> None:
    Path("set.jsonl").write_text("{oops\n")
    result = runner.invoke(cli.app, ["eval", "--dataset", "set.jsonl"])
    assert result.exit_code == 2 and "set.jsonl:1: not JSON" in result.output


def test_rag_eval_stops_on_a_degraded_answer(cli_env: FakeSearcher) -> None:
    cli_env.degraded[("dense", Q1.query)] = ["embedder_unavailable"]
    result = runner.invoke(cli.app, ["eval", "--dataset", "set.jsonl", "--out", "r"])
    assert result.exit_code == 1
    assert "error: dense: q1: embedder_unavailable" in result.output
    assert not Path("r").exists()
