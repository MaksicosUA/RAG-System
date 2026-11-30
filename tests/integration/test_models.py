"""The real model server (`make up`): Qwen3 embeddings and bge-reranker scores on the GPU."""

import math

import httpx
import pytest

from rag.core.config import load_settings
from rag.providers import HttpEmbedder, HttpReranker

pytestmark = pytest.mark.integration


async def test_health_names_both_models_on_cuda() -> None:
    settings = load_settings()
    async with httpx.AsyncClient() as client:
        health = (await client.get(f"{settings.models.embed_url}/health")).json()
    assert health == {
        "status": "ok",
        "embed_model": settings.models.embed_model,
        "rerank_model": settings.models.rerank_model,
        "device": "cuda",
    }


async def test_hello_is_a_normalized_vector_of_1024_numbers() -> None:
    embedder = HttpEmbedder(load_settings().models)
    try:
        (vector,) = await embedder.embed_documents(["hello"])
        query = await embedder.embed_query("hello")
    finally:
        await embedder.aclose()
    assert len(vector) == 1024 and len(query) == 1024
    assert math.sqrt(sum(x * x for x in vector)) == pytest.approx(1, abs=1e-3)
    assert query != vector  # the query carries the instruction, the document does not


async def test_documents_keep_their_order_across_batches() -> None:
    settings = load_settings()
    embedder = HttpEmbedder(settings.models.model_copy(update={"embed_batch_size": 2}))
    texts = ["def add(a, b): return a + b", "Qdrant is a vector database", "hello", "world", "x"]
    try:
        together = await embedder.embed_documents(texts)
        alone = [(await embedder.embed_documents([t]))[0] for t in texts]
    finally:
        await embedder.aclose()
    for a, b in zip(together, alone, strict=True):
        assert sum(x * y for x, y in zip(a, b, strict=True)) == pytest.approx(1, abs=1e-2)


async def test_the_reranker_puts_the_relevant_passage_first() -> None:
    reranker = HttpReranker(load_settings().models)
    passages = [
        "Bananas are a good source of potassium.",
        "Start Qdrant with `scripts/proc.sh start qdrant`; it listens on port 6333.",
        "The weather in Kyiv is sunny today.",
    ]
    try:
        scores = await reranker.rerank("How do I start the Qdrant vector database?", passages)
    finally:
        await reranker.aclose()
    assert all(0 <= s <= 1 for s in scores)
    assert scores[1] > 0.5 > max(scores[0], scores[2])


async def test_normalize_false_gives_the_raw_vector() -> None:
    # Review of c894195: Qwen3's pipeline ends in Normalize, so the flag must skip it.
    url = load_settings().models.embed_url
    async with httpx.AsyncClient() as client:
        unit = (await client.post(f"{url}/embed", json={"inputs": "hello"})).json()[0]
        raw = await client.post(f"{url}/embed", json={"inputs": "hello", "normalize": False})
    raw_vector = raw.json()[0]
    norm = math.sqrt(sum(x * x for x in raw_vector))
    assert abs(norm - 1) > 0.01  # not normalized
    cosine = sum(a * b for a, b in zip(unit, raw_vector, strict=True)) / norm
    assert cosine == pytest.approx(1, abs=1e-3)  # the same direction
