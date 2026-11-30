"""HTTP clients of the model server (TS§7.2), against `respx` mocks: no network."""

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest
import respx

from rag.core.config import ModelsConfig
from rag.core.errors import ProviderUnavailable
from rag.core.protocols import DenseEmbedder, Reranker
from rag.providers import HttpEmbedder, HttpReranker

URL = "http://models.test:8081"
CONFIG = ModelsConfig(embed_url=URL, rerank_url=URL + "/", embed_dim=3, embed_batch_size=2)


class Sleeps:
    def __init__(self) -> None:
        self.delays: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.delays.append(seconds)


@pytest.fixture
async def client() -> AsyncIterator[httpx.AsyncClient]:
    async with httpx.AsyncClient() as c:
        yield c


@pytest.fixture
def sleeps() -> Sleeps:
    return Sleeps()


def _vector(text: str) -> list[float]:
    return [float(len(text)), 0.0, 1.0]


def _embed_answer(request: httpx.Request) -> httpx.Response:
    body = json.loads(request.content)
    return httpx.Response(200, json=[_vector(t) for t in body["inputs"]])


def _bodies(route: respx.Route) -> list[dict[str, Any]]:
    return [json.loads(call.request.content) for call in route.calls]


def test_the_clients_are_the_protocols() -> None:
    _: DenseEmbedder = HttpEmbedder(CONFIG)
    __: Reranker = HttpReranker(CONFIG)


# --- embeddings ------------------------------------------------------------------------


@respx.mock
async def test_documents_go_in_batches_in_order_without_instruction(
    client: httpx.AsyncClient,
) -> None:
    route = respx.post(f"{URL}/embed").mock(side_effect=_embed_answer)
    texts = ["a", "bb", "ccc", "dddd", "eeeee"]
    vectors = await HttpEmbedder(CONFIG, client=client).embed_documents(texts)
    assert vectors == [_vector(t) for t in texts]
    assert _bodies(route) == [
        {"inputs": ["a", "bb"], "normalize": True, "truncate": True},
        {"inputs": ["ccc", "dddd"], "normalize": True, "truncate": True},
        {"inputs": ["eeeee"], "normalize": True, "truncate": True},
    ]


@respx.mock
async def test_no_texts_means_no_request(client: httpx.AsyncClient) -> None:
    route = respx.post(f"{URL}/embed").mock(side_effect=_embed_answer)
    assert await HttpEmbedder(CONFIG, client=client).embed_documents([]) == []
    assert await HttpReranker(CONFIG, client=client).rerank("q", []) == []
    assert not route.called


@respx.mock
async def test_a_query_carries_the_qwen3_instruction(client: httpx.AsyncClient) -> None:
    route = respx.post(f"{URL}/embed").mock(side_effect=_embed_answer)
    config = CONFIG.model_copy(update={"query_instruction": "Find code"})
    await HttpEmbedder(config, client=client).embed_query("getUserById")
    assert _bodies(route)[0]["inputs"] == ["Instruct: Find code\nQuery:getUserById"]


@respx.mock
async def test_the_timeouts_come_from_the_config(client: httpx.AsyncClient) -> None:
    embed = respx.post(f"{URL}/embed").mock(side_effect=_embed_answer)
    rerank = respx.post(f"{URL}/rerank").mock(
        return_value=httpx.Response(200, json=[{"index": 0, "score": 0.5}])
    )
    await HttpEmbedder(CONFIG, client=client).embed_query("q")
    await HttpReranker(CONFIG, client=client).rerank("q", ["p"])
    embed_timeout = embed.calls[0].request.extensions["timeout"]
    rerank_timeout = rerank.calls[0].request.extensions["timeout"]
    assert embed_timeout["connect"] == 2 and embed_timeout["read"] == 30
    assert rerank_timeout["connect"] == 2 and rerank_timeout["read"] == 10


@pytest.mark.parametrize(
    "answer",
    [
        {"error": "x"},  # not a list
        [[1.0, 0.0, 1.0]],  # one vector for two texts
        [[1.0, 0.0], [1.0, 0.0]],  # wrong dimension
        [[1.0, 0.0, "x"], [1.0, 0.0, 1.0]],
        b"[[1.0, 0.0, Infinity], [1.0, 0.0, 1.0]]",  # json.loads reads Infinity
        [[True, False, True], [1.0, 0.0, 1.0]],  # JSON true is not a number
    ],
)
@respx.mock
async def test_a_malformed_embed_answer_is_unavailable(
    client: httpx.AsyncClient, answer: object
) -> None:
    response = (
        httpx.Response(200, content=answer)
        if isinstance(answer, bytes)
        else httpx.Response(200, json=answer)
    )
    respx.post(f"{URL}/embed").mock(return_value=response)
    with pytest.raises(ProviderUnavailable, match="malformed answer"):
        await HttpEmbedder(CONFIG, client=client).embed_documents(["a", "b"])


# --- rerank ----------------------------------------------------------------------------


@respx.mock
async def test_rerank_scores_come_back_in_the_input_order(client: httpx.AsyncClient) -> None:
    answer = [{"index": 2, "score": 0.9}, {"index": 0, "score": 0.5}, {"index": 1, "score": 0.1}]
    route = respx.post(f"{URL}/rerank").mock(return_value=httpx.Response(200, json=answer))
    scores = await HttpReranker(CONFIG, client=client).rerank("q", ["a", "b", "c"])
    assert scores == [0.5, 0.1, 0.9]
    assert _bodies(route) == [
        {"query": "q", "texts": ["a", "b", "c"], "raw_scores": False, "truncate": True}
    ]


@pytest.mark.parametrize(
    "answer",
    [
        [{"index": 0, "score": 0.5}],  # a passage without a score
        [{"index": 0, "score": 0.5}, {"index": 0, "score": 0.4}],  # repeated
        [  # repeated, with every index present: the count alone would not see it
            {"index": 0, "score": 0.5},
            {"index": 1, "score": 0.4},
            {"index": 0, "score": 0.1},
        ],
        [{"index": 0, "score": 0.5}, {"index": 2, "score": 0.4}],  # out of range
        [{"index": 0, "score": 0.5}, {"index": 1, "score": 3.0}],  # a raw logit
        [{"index": 0, "score": 0.5}, {"index": 1}],
        [{"index": "0", "score": 0.5}, {"index": 1, "score": 0.4}],
        [{"index": False, "score": 0.5}, {"index": 1, "score": 0.4}],  # false is no index 0
        [{"index": 0, "score": True}, {"index": 1, "score": 0.4}],  # true is no score 1.0
        {"error": "x"},
    ],
)
@respx.mock
async def test_a_malformed_rerank_answer_is_unavailable(
    client: httpx.AsyncClient, answer: object
) -> None:
    respx.post(f"{URL}/rerank").mock(return_value=httpx.Response(200, json=answer))
    with pytest.raises(ProviderUnavailable, match="malformed answer"):
        await HttpReranker(CONFIG, client=client).rerank("q", ["a", "b"])


# --- retries ---------------------------------------------------------------------------


@respx.mock
async def test_connection_errors_and_5xx_are_retried_with_backoff(
    client: httpx.AsyncClient, sleeps: Sleeps
) -> None:
    effects: list[Any] = [httpx.ConnectError("refused"), httpx.Response(503), _embed_answer]
    route = respx.post(f"{URL}/embed").mock(side_effect=effects)
    vectors = await HttpEmbedder(CONFIG, client=client, sleep=sleeps).embed_documents(["ab"])
    assert vectors == [_vector("ab")]
    assert route.call_count == 3
    assert sleeps.delays == pytest.approx([0.2, 0.6])  # 0.2 * 3**i


@respx.mock
async def test_after_the_retries_it_is_unavailable(
    client: httpx.AsyncClient, sleeps: Sleeps
) -> None:
    route = respx.post(f"{URL}/rerank").mock(
        return_value=httpx.Response(500, json={"error": "boom", "error_type": "Backend"})
    )
    reranker = HttpReranker(CONFIG, client=client, sleep=sleeps)
    with pytest.raises(ProviderUnavailable, match=r"HTTP 500: boom \(after 3 attempts\)"):
        await reranker.rerank("q", ["a"])
    assert route.call_count == 3  # 1 + retries (2)
    no_retries = HttpReranker(CONFIG.model_copy(update={"retries": 0}), client=client)
    with pytest.raises(ProviderUnavailable, match="after 1 attempts"):
        await no_retries.rerank("q", ["a"])


@pytest.mark.parametrize(
    ("failure", "message"),
    [
        (httpx.Response(413, json={"error": "too many", "error_type": "Validation"}), "413"),
        (httpx.Response(422, json={"error": "bad", "error_type": "Validation"}), "422"),
        (httpx.ReadTimeout("slow"), "timed out"),
        (httpx.Response(200, content=b"<html>"), "not JSON"),
    ],
)
@respx.mock
async def test_other_failures_are_not_retried(
    client: httpx.AsyncClient, sleeps: Sleeps, failure: object, message: str
) -> None:
    effects: list[Any] = [failure]
    route = respx.post(f"{URL}/embed").mock(side_effect=effects)
    with pytest.raises(ProviderUnavailable, match=message):
        await HttpEmbedder(CONFIG, client=client, sleep=sleeps).embed_query("q")
    assert route.call_count == 1 and sleeps.delays == []


@respx.mock
async def test_an_unreachable_server_is_unavailable(sleeps: Sleeps) -> None:
    respx.post(f"{URL}/embed").mock(side_effect=httpx.ConnectError("refused"))
    embedder = HttpEmbedder(CONFIG, sleep=sleeps)  # its own client
    with pytest.raises(ProviderUnavailable, match="cannot connect"):
        await embedder.embed_query("q")
    await embedder.aclose()


async def test_only_an_own_client_is_closed(client: httpx.AsyncClient) -> None:
    given = HttpEmbedder(CONFIG, client=client)
    await given.aclose()
    assert not client.is_closed
    own = HttpReranker(CONFIG)
    await own.aclose()
    assert own._endpoint._client.is_closed  # pyright: ignore[reportPrivateUsage]
