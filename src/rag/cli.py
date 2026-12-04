"""Command-line entry point: ``rag``.

Each command is a stub until its task lands (see docs/memory/BOARD.md). Stubs already declare
the options from TS§12, so valid calls reach the stub (exit 1) and invalid ones fail in option
parsing (exit 2). Each command belongs to the owner of the module it drives.

Commands import their modules lazily, so `rag --help` stays fast and needs no service.
"""

import asyncio
import logging
from collections.abc import AsyncIterator, Awaitable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, NoReturn
from urllib.parse import urlsplit

import typer

if TYPE_CHECKING:
    from rag.core.config import Settings, SourceConfig
    from rag.ingest.manifest import Manifest
    from rag.ingest.pipeline import Ingester, IngestOptions, IngestReport, Plan, Planner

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


def _not_implemented(task: str) -> NoReturn:
    typer.echo(f"not implemented yet (see {task})", err=True)
    raise typer.Exit(code=1)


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


@asynccontextmanager
async def _real_ingester(settings: "Settings", planner: "Planner") -> AsyncIterator["Ingester"]:
    """An `Ingester` over the model server and Qdrant; closes their clients afterwards."""
    from rag.ingest.chunkers import Chunker, Grammars, grammar_dir
    from rag.ingest.pipeline import Ingester
    from rag.ingest.tokens import HfTokenCounter, tokenizer_dir
    from rag.providers import HttpEmbedder
    from rag.sparse.encoder import Bm25Encoder
    from rag.store import QdrantIndex

    tokens = HfTokenCounter.from_cache(
        settings.models.embed_model, tokenizer_dir(settings.data_dir)
    )
    chunker = Chunker(settings.chunking, tokens, Grammars(grammar_dir(settings.data_dir)))
    bm25 = settings.bm25
    embedder = HttpEmbedder(settings.models)
    index = QdrantIndex(settings.qdrant, settings.models.embed_dim)
    try:
        yield Ingester(
            planner=planner,
            index=index,
            embedder=embedder,
            chunker=chunker,
            encoder=lambda avgdl: Bm25Encoder(avgdl=avgdl, k1=bm25.k1, b=bm25.b),
            lock_path=settings.data_dir / "run" / "ingest.lock",
            collection_prefix=settings.qdrant.collection_prefix,
            embed_batch_size=settings.models.embed_batch_size,
        )
    finally:
        await embedder.aclose()
        await index.aclose()


# Tests swap this for one over fakes.
_ingester = _real_ingester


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
    top_k: Annotated[int, typer.Option(min=1, max=50)] = 8,
    mode: Annotated[Mode, typer.Option()] = Mode.hybrid,
    no_rerank: Annotated[bool, typer.Option(help="Skip the reranker.")] = False,
    doc_type: Annotated[list[str] | None, typer.Option(help="Repeatable.")] = None,
    source: Annotated[list[str] | None, typer.Option(help="Repeatable.")] = None,
    language: Annotated[list[str] | None, typer.Option(help="Repeatable.")] = None,
    path_prefix: Annotated[str | None, typer.Option()] = None,
    json: Annotated[bool, typer.Option(help="Print SearchResponse as JSON.")] = False,
    no_cache: Annotated[bool, typer.Option(help="Bypass the cache.")] = False,
) -> None:
    """Search the index and print ranked passages."""
    _not_implemented("T-115")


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
    """Name, host:port and state of qdrant, redis and the model server (TS§12 `rag status`)."""
    models = settings.models
    checks: list[tuple[str, str, Awaitable[str]]] = [
        ("qdrant", settings.qdrant.url, _http_ok(settings.qdrant.url.rstrip("/") + "/readyz")),
        ("redis", settings.redis.url, _redis_ok(settings.redis.url)),
        ("embed", models.embed_url, _http_ok(models.embed_url.rstrip("/") + "/health")),
    ]
    if models.rerank_url.rstrip("/") != models.embed_url.rstrip("/"):
        checks.append(
            ("rerank", models.rerank_url, _http_ok(models.rerank_url.rstrip("/") + "/health"))
        )
    states = await asyncio.gather(*(check for _, _, check in checks))
    return [(name, _host(url), state) for (name, url, _), state in zip(checks, states, strict=True)]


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


_PROBE_S = 1.0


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
    k: Annotated[int, typer.Option(min=1)] = 10,
    out: Annotated[Path, typer.Option()] = Path("eval/reports"),
) -> None:
    """Run retrieval quality and latency evaluation on a golden dataset."""
    _not_implemented("T-201")


@app.command()
def serve(
    allow_remote: Annotated[bool, typer.Option(help="Allow binding beyond 127.0.0.1.")] = False,
) -> None:
    """Run the MCP server (streamable HTTP)."""
    _not_implemented("T-115")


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
