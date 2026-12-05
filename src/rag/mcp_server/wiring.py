"""The real dependencies of search and ingest, built from `Settings`: model server, Qdrant,
Redis, tokenizer, grammars and `state.db`. `rag search`, `rag ingest`, `rag serve` and the
MCP `reindex` tool all start here; tests replace these with fakes."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

from rag.core.config import Settings, SourceConfig
from rag.core.protocols import VectorStore
from rag.ingest.pipeline import Ingester, Planner
from rag.retrieval import ManifestText, ManifestVersion, Retriever


def state_db(settings: Settings) -> Path:
    """The manifest file (TS§5.4)."""
    return settings.data_dir / "state.db"


@dataclass(frozen=True)
class Services:
    """What the MCP tools work with."""

    settings: Settings
    sources: list[SourceConfig]
    retriever: Retriever
    store: VectorStore  # the collection behind the alias


@asynccontextmanager
async def open_services(settings: Settings, sources: list[SourceConfig]) -> AsyncIterator[Services]:
    """A `Retriever` with L1/L2/L3 over Redis and the store it searches; closes every client."""
    from rag.cache import RedisCache
    from rag.ingest.tokens import HfTokenCounter, tokenizer_dir
    from rag.providers import HttpEmbedder, HttpReranker
    from rag.sparse.encoder import Bm25Encoder
    from rag.store import QdrantIndex

    tokens = HfTokenCounter.from_cache(
        settings.models.embed_model, tokenizer_dir(settings.data_dir)
    )
    embedder = HttpEmbedder(settings.models)
    reranker = HttpReranker(settings.models)
    index = QdrantIndex(settings.qdrant, settings.models.embed_dim)
    cache = RedisCache(settings.redis)
    store = index.store()
    retriever = Retriever(
        settings=settings,
        store=store,
        embedder=embedder,
        reranker=reranker,
        # A query term weighs 1.0 whatever avgdl is (TS§6.2): the value is never used.
        bm25=Bm25Encoder(avgdl=1.0, k1=settings.bm25.k1, b=settings.bm25.b),
        tokens=tokens,
        index_version=ManifestVersion(state_db(settings)),
        doc_text=ManifestText(state_db(settings)),
        cache=cache,
    )
    try:
        yield Services(settings, sources, retriever, store)
    finally:
        await embedder.aclose()
        await reranker.aclose()
        await cache.aclose()
        await index.aclose()


@asynccontextmanager
async def open_ingester(settings: Settings, planner: Planner) -> AsyncIterator[Ingester]:
    """An `Ingester` over the model server and Qdrant; closes their clients afterwards.

    Nothing here awaits before the `Ingester` is yielded, so `Ingester.run` inside an
    `async with` still takes the lock and records the job before its first await.
    """
    from rag.ingest.chunkers import Chunker, Grammars, grammar_dir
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
