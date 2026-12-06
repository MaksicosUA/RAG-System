"""Command-line entry point: ``rag`` (TS§12).

Commands import their modules lazily, so `rag --help` stays fast and needs no service.
Invalid options fail in option parsing (exit 2).
"""

import asyncio
import logging
from contextlib import AbstractAsyncContextManager
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, NoReturn

import typer

if TYPE_CHECKING:
    from rag.core.api import SearchRequest, SearchResponse
    from rag.core.config import Settings, SourceConfig
    from rag.eval.dataset import EvalQuery
    from rag.eval.runner import EvalMode, EvalRun
    from rag.ingest.manifest import Manifest
    from rag.ingest.pipeline import Ingester, IngestOptions, IngestReport, Plan, Planner
    from rag.ingest.watch import Watcher
    from rag.mcp_server.wiring import Services

app = typer.Typer(
    help="Local hybrid-search RAG for LLM agents.",
    no_args_is_help=True,
    add_completion=False,
)


class Mode(StrEnum):
    """Retrieval mode (TS§3.1 SearchMode)."""

    hybrid = "hybrid"
    dense = "dense"
    bm25 = "bm25"


@app.command()
def ingest(
    source: Annotated[list[str] | None, typer.Option(help="Source id (repeatable).")] = None,
    path: Annotated[Path | None, typer.Option(help="Only this path inside a source.")] = None,
    full: Annotated[bool, typer.Option(help="Reprocess all documents.")] = False,
    rebuild: Annotated[bool, typer.Option(help="Index into a new collection.")] = False,
    dry_run: Annotated[bool, typer.Option(help="Only show the diff.")] = False,
) -> None:
    """Index configured sources (incremental by default)."""
    if full and rebuild:
        raise typer.BadParameter("--full and --rebuild are mutually exclusive")
    from rag.core.errors import RagError
    from rag.ingest.pipeline import IngestOptions, Planner

    settings, sources = _config()
    options = IngestOptions(
        sources=tuple(source or ()),
        path=path.resolve() if path is not None else None,
        full=full,
        rebuild=rebuild,
        dry_run=dry_run,
    )
    with _manifest(settings, read_only=dry_run) as manifest:
        planner = Planner(sources, manifest)
        try:
            planner.scopes(options)
        except ValueError as exc:
            raise typer.BadParameter(str(exc)) from None
        if dry_run:
            _echo_plan(planner.plan(options), options)
            return
        try:
            report = asyncio.run(_ingest(settings, planner, options))
        except RagError as exc:
            _fail(exc)
    _echo_report(report)
    raise typer.Exit(code=report.exit_code)


def _ingester(settings: "Settings", planner: "Planner") -> AbstractAsyncContextManager["Ingester"]:
    """The real ingester (tests swap this for one over fakes)."""
    from rag.mcp_server.wiring import open_ingester

    return open_ingester(settings, planner)


async def _ingest(
    settings: "Settings", planner: "Planner", options: "IngestOptions"
) -> "IngestReport":
    context: AbstractAsyncContextManager[Ingester] = _ingester(settings, planner)
    async with context as ingester:
        return await ingester.run(options)


def _echo_plan(plan: "Plan", options: "IngestOptions") -> None:
    mode = "rebuild" if options.rebuild else "full" if options.full else "incremental"
    typer.echo(
        f"dry run ({mode}): new {len(plan.new)}, changed {len(plan.changed)}, "
        f"deleted {len(plan.deleted) + len(plan.dropped)}, unchanged {plan.unchanged}, "
        f"skipped {plan.skipped}"
    )
    for label, items in (("new", plan.new), ("changed", plan.changed), ("deleted", plan.deleted)):
        for item in items:
            typer.echo(f"  {label:<8} {item.source_id}/{item.path}")
    for row in plan.dropped:
        typer.echo(f"  deleted  {row.source_id}/{row.path} (source not in sources.yaml)")


def _echo_report(report: "IngestReport") -> None:
    from rag.ingest.pipeline import summary

    typer.echo(f"ingest {report.status}: {summary(report.stats)}")
    typer.echo(f"collection {report.collection}, index_version {report.index_version}")
    for error in report.errors:
        typer.echo(f"error: {error.source_id}/{error.path}: {error.error}", err=True)
    if report.error:
        typer.echo(f"stopped: {report.error}", err=True)


@app.command()
def search(
    query: Annotated[str, typer.Argument(help="Search query.")],
    top_k: Annotated[
        int | None, typer.Option(min=1, max=50, help="Default: retrieval.default_top_k.")
    ] = None,
    mode: Annotated[Mode, typer.Option()] = Mode.hybrid,
    no_rerank: Annotated[bool, typer.Option(help="Skip the reranker.")] = False,
    doc_type: Annotated[list[str] | None, typer.Option(help="Repeatable.")] = None,
    source: Annotated[list[str] | None, typer.Option(help="Repeatable.")] = None,
    language: Annotated[list[str] | None, typer.Option(help="Repeatable.")] = None,
    path_prefix: Annotated[str | None, typer.Option()] = None,
    json: Annotated[bool, typer.Option(help="Print SearchResponse as JSON.")] = False,
    no_cache: Annotated[bool, typer.Option(help="Bypass the cache.")] = False,
) -> None:
    """Search the index and print the same text as the MCP `search` tool (TS§11.2)."""
    from pydantic import ValidationError

    from rag.core.api import SearchFilters, SearchRequest
    from rag.core.errors import RagError
    from rag.mcp_server.text import format_response

    settings = _settings()
    try:
        request = SearchRequest(
            query=query,
            top_k=top_k or settings.retrieval.default_top_k,
            filters=SearchFilters.model_validate(
                {
                    "doc_type": doc_type,
                    "source_id": source,
                    "language": language,
                    "path_prefix": path_prefix,
                }
            ),
            mode=mode.value,
            rerank=not no_rerank,
            max_chars=settings.retrieval.default_max_chars,
        )
    except ValidationError as exc:
        problems = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())
        raise typer.BadParameter(problems) from None
    try:
        response = asyncio.run(_search(settings, request, use_cache=not no_cache))
    except (RagError, ValueError) as exc:
        _fail(exc)
    text = format_response(response, request.filters)
    typer.echo(response.model_dump_json(indent=2) if json else text)


def _searcher(settings: "Settings") -> AbstractAsyncContextManager["Services"]:
    """The real search services (tests swap this for one over fakes)."""
    from rag.mcp_server.wiring import open_services

    return open_services(settings, [])


async def _search(
    settings: "Settings", request: "SearchRequest", *, use_cache: bool
) -> "SearchResponse":
    async with _searcher(settings) as services:
        return await services.retriever.search(request, use_cache=use_cache)


@app.command()
def status() -> None:
    """Show sources, documents, errors, index version and service health."""
    settings, sources = _config()
    db = settings.data_dir / "state.db"
    if db.is_file():
        with _manifest(settings, read_only=True) as manifest:
            _echo_index(manifest, sources)
    else:
        typer.echo("index: none yet (run `rag ingest`)")
    typer.echo("services:")
    for name, where, state in asyncio.run(_services(settings)):
        typer.echo(f"  {name:<7} {where:<22} {state}")


def _echo_index(manifest: "Manifest", sources: "list[SourceConfig]") -> None:
    from rag.ingest.manifest import AVGDL_DRIFT
    from rag.ingest.pipeline import IngestStats, summary

    typer.echo(
        f"index: collection {manifest.meta('collection') or '-'}, "
        f"index_version {manifest.index_version()}"
    )
    job = manifest.last_job()
    if job is not None:
        line = f"last run: {job.started_at} {job.status}"
        known = {k: v for k, v in job.stats.items() if k in IngestStats.__dataclass_fields__}
        if known:
            line += f": {summary(IngestStats(**known))}"
        typer.echo(line + (f"; {job.error}" if job.error else ""))
    avgdl = manifest.avgdl()
    if avgdl is not None:
        stored, actual = avgdl
        drift = abs(actual - stored) / stored
        typer.echo(f"bm25 avgdl: stored {stored:.2f}, actual {actual:.2f}, drift {drift:.1%}")
        if drift > AVGDL_DRIFT:
            typer.echo(f"  drift over {AVGDL_DRIFT:.0%}: run `rag ingest --full`")
    rows = manifest.documents()
    counts: dict[str, dict[str, int]] = {}
    for row in rows:
        per = counts.setdefault(row.source_id, {})
        per[row.status] = per.get(row.status, 0) + 1
    configured = {s.id for s in sources}
    typer.echo("sources:")
    for source in sources:
        typer.echo(f"  {source.id:<20} {_counts(counts.get(source.id, {}))}  {source.path}")
    for source_id in sorted(counts.keys() - configured):
        typer.echo(
            f"  {source_id:<20} {_counts(counts[source_id])}  not in sources.yaml: "
            "`rag ingest --rebuild` drops it"
        )
    errors = [r for r in rows if r.status == "error"]
    warnings = [r for r in rows if r.status == "ok" and r.error]
    for title, found in (("errors", errors), ("warnings", warnings)):
        if found:
            typer.echo(f"{title} ({len(found)}):")
            for row in found:
                typer.echo(f"  {row.source_id}/{row.path}: {row.error}")


def _counts(per_status: dict[str, int]) -> str:
    return ", ".join(f"{status} {n}" for status, n in sorted(per_status.items())) or "no documents"


async def _services(settings: "Settings") -> list[tuple[str, str, str]]:
    from rag.mcp_server.health import services

    return await services(settings)


def _settings() -> "Settings":
    from rag.core.config import load_settings
    from rag.core.errors import RagError

    try:
        settings = load_settings()
    except RagError as exc:
        _fail(exc)
    _configure_logging(settings.log_level)
    return settings


def _config() -> "tuple[Settings, list[SourceConfig]]":
    from rag.core.config import load_settings, load_sources
    from rag.core.errors import RagError

    try:
        settings = load_settings()
        _configure_logging(settings.log_level)
        return settings, load_sources()
    except RagError as exc:
        _fail(exc)


def _manifest(settings: "Settings", *, read_only: bool = False) -> "Manifest":
    """The manifest; `read_only` neither creates, migrates nor locks state.db."""
    import sqlite3

    from rag.core.errors import RagError
    from rag.ingest.manifest import Manifest

    path = settings.data_dir / "state.db"
    try:
        return Manifest.read_only(path) if read_only else Manifest.open(path)
    except (RagError, sqlite3.Error) as exc:
        _fail(exc)


def _fail(exc: Exception) -> NoReturn:
    typer.echo(f"error: {exc}", err=True)
    raise typer.Exit(code=1)


@app.command("eval")
def eval_(
    dataset: Annotated[Path, typer.Option(help="Golden dataset (.jsonl).")],
    modes: Annotated[str, typer.Option()] = "bm25,dense,hybrid,hybrid+rerank",
    k: Annotated[int, typer.Option(min=1, max=50, help="Recall@k; MRR and nDCG are @10.")] = 10,
    out: Annotated[Path, typer.Option()] = Path("eval/reports"),
) -> None:
    """Run retrieval quality and latency evaluation on a golden dataset."""
    from datetime import date

    from rag.cache import pipeline_version
    from rag.core.errors import RagError
    from rag.eval.dataset import DatasetError, fit_to_index, load_dataset
    from rag.eval.report import ReportMeta, results_table, write_reports
    from rag.eval.runner import EvalError, parse_modes

    try:
        queries = load_dataset(dataset)
        chosen = parse_modes(modes)
    except (DatasetError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from None
    settings = _settings()
    if settings.log_level != "DEBUG":  # one INFO line per search would bury the table
        logging.getLogger("rag.retrieval").setLevel(logging.WARNING)
    with _manifest(settings, read_only=True) as manifest:
        ids = {(r.source_id, r.path): r.doc_id for r in manifest.documents() if r.status == "ok"}

        def text(source_id: str, path: str) -> str | None:
            stored = manifest.text(ids[(source_id, path)])
            return stored.text if stored else None

        try:
            queries = fit_to_index(queries, ids, text)
        except DatasetError as exc:
            _fail(exc)
    try:
        run = asyncio.run(_evaluate(settings, queries, chosen, k))
    except (RagError, EvalError) as exc:
        _fail(exc)
    meta = ReportMeta(
        dataset=str(dataset),
        date=date.today().isoformat(),
        pipeline_ver=pipeline_version(settings),
        embed_model=settings.models.embed_model,
        rerank_model=settings.models.rerank_model,
    )
    markdown, data = write_reports(run, meta, out)
    typer.echo("\n".join(results_table(run)))
    typer.echo(f"\nreport: {markdown}\n        {data}")


async def _evaluate(
    settings: "Settings", queries: "list[EvalQuery]", modes: "list[EvalMode]", k: int
) -> "EvalRun":
    from rag.eval.runner import run_eval

    async with _searcher(settings) as services:
        return await run_eval(services.retriever, queries, modes, k=k)


@app.command()
def serve(
    allow_remote: Annotated[bool, typer.Option(help="Allow binding beyond 127.0.0.1.")] = False,
) -> None:
    """Run the MCP server (streamable HTTP, TS§11)."""
    from rag.core.errors import RagError
    from rag.mcp_server.server import serve as run_server

    settings, sources = _config()
    try:
        asyncio.run(run_server(settings, sources, allow_remote=allow_remote))
    except RagError as exc:
        _fail(exc)


@app.command("api-token")
def api_token_command(
    rotate: Annotated[bool, typer.Option(help="Replace the token with a new one.")] = False,
) -> None:
    """Print the REST API token, creating it first (ADR-014); keep it in n8n credentials."""
    import os

    from rag.api.token import ensure_token
    from rag.core.config import api_token_file

    path = api_token_file()
    try:
        token, new = ensure_token(path, rotate=rotate)
    except OSError as exc:
        _fail(exc)
    typer.echo(token)
    note = "new token, " if new else ""
    typer.echo(f"({note}stored in {path}; restart `rag serve` to use a new one)", err=True)
    if os.environ.get("RAG_API_TOKEN"):
        typer.echo("note: RAG_API_TOKEN is set and wins over this file", err=True)


@app.command()
def watch(
    ready_file: Annotated[
        Path | None, typer.Option(help="Write the pid here once polling has begun.")
    ] = None,
) -> None:
    """Keep the index in step with the sources: poll them, ingest what changed (ADR-013)."""
    from rag.ingest.watch import Watcher

    settings, sources = _config()
    watcher = Watcher(
        sources=sources,
        state=settings.data_dir / "state.db",
        ingester=lambda planner: _ingester(settings, planner),
        config=settings.watch,
    )
    try:
        asyncio.run(_watch(watcher, ready_file))
    except (KeyboardInterrupt, asyncio.CancelledError):
        logging.getLogger("rag.ingest.watch").info("watch: stopped")


async def _watch(watcher: "Watcher", ready: Path | None) -> None:
    """Run until SIGTERM or SIGINT; either cancels a running ingest (safe: ADR-008)."""
    import signal

    task = asyncio.current_task()
    assert task is not None
    asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, task.cancel)
    await watcher.run(ready)


@app.command()
def models() -> None:
    """Run the model server (embeddings and reranker on GPU)."""
    from rag.core.config import load_settings
    from rag.core.errors import RagError
    from rag.model_server.serve import serve

    try:
        settings = load_settings()
        _configure_logging(settings.log_level)
        serve(settings)
    except RagError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from None


def _configure_logging(level: str) -> None:
    logging.basicConfig(format="%(asctime)s %(levelname)s %(name)s: %(message)s", level=level)
    if level != "DEBUG":  # one INFO line per HTTP request would drown the summary
        logging.getLogger("httpx").setLevel(logging.WARNING)
