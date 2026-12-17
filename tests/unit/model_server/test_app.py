"""The model server's HTTP contract (TS§7.1) with fake models: no torch, no GPU.

Needs the `models` dependency group (fastapi); skipped without it.
"""
# pyright: reportMissingImports=false

import asyncio
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from typing import Any, Protocol

import pytest

pytest.importorskip("fastapi")

import httpx
from fastapi import FastAPI
from fastapi.testclient import TestClient

from rag.model_server.app import Models, create_app, sigmoid


class FakeEmbed:
    """Vectors [len(text), 1.0]; a text is its words plus 2 special tokens long."""

    max_length = 8

    def __init__(self, delay: float = 0) -> None:
        self.calls: list[tuple[list[str], bool]] = []
        self.delay = delay
        self.active = self.most_active = 0
        self._guard = threading.Lock()

    def length(self, text: str) -> int:
        return len(text.split()) + 2

    def embed(self, texts: Sequence[str], normalize: bool) -> list[list[float]]:
        with self._guard:
            self.active += 1
            self.most_active = max(self.most_active, self.active)
        time.sleep(self.delay)
        with self._guard:
            self.active -= 1
        self.calls.append((list(texts), normalize))
        return [[float(len(t)), 1.0] for t in texts]


class FakeRerank:
    """Logit = (query words found in the text) - 1; a pair is its words plus 3 tokens long."""

    max_length = 10

    def length(self, query: str, text: str) -> int:
        return len(query.split()) + len(text.split()) + 3

    def logits(self, query: str, texts: Sequence[str]) -> list[float]:
        return [float(sum(w in t.split() for w in query.split())) - 1 for t in texts]


def _app(load: Callable[[], Models], **limits: int) -> FastAPI:
    return create_app(
        load,
        embed_model="embed/m",
        rerank_model="rerank/m",
        max_batch_inputs=limits.get("batch", 4),
        max_rerank_texts=limits.get("texts", 3),
    )


def _wait_ready(client: TestClient) -> None:
    for _ in range(200):
        if client.get("/health").status_code == 200:
            return
        time.sleep(0.01)
    raise AssertionError("the server never became ready")


@pytest.fixture
def embed() -> FakeEmbed:
    return FakeEmbed()


@pytest.fixture
def client(embed: FakeEmbed) -> Iterator[TestClient]:
    with TestClient(_app(lambda: Models(embed, FakeRerank(), "cuda"))) as c:
        _wait_ready(c)
        yield c


class _Answer(Protocol):
    """A response of either test client (TestClient uses its own httpx fork)."""

    @property
    def status_code(self) -> int: ...
    @property
    def text(self) -> str: ...
    def json(self) -> Any: ...


def _tei_error(response: _Answer, status: int, error_type: str) -> str:
    assert response.status_code == status, response.text
    body = response.json()
    assert set(body) == {"error", "error_type"} and body["error_type"] == error_type
    return body["error"]


# --- /health and loading ---------------------------------------------------------------


def test_health_names_the_models_and_the_device(client: TestClient) -> None:
    assert client.get("/health").json() == {
        "status": "ok",
        "embed_model": "embed/m",
        "rerank_model": "rerank/m",
        "device": "cuda",
    }


def test_without_a_reranker_rerank_is_503_and_health_says_null(embed: FakeEmbed) -> None:
    """Rerank switched off (ADR-018): no reranker is loaded, embedding still works."""
    app = create_app(
        lambda: Models(embed, None, "cpu"),
        embed_model="embed/m",
        rerank_model=None,
        max_batch_inputs=4,
        max_rerank_texts=3,
    )
    with TestClient(app) as client:
        _wait_ready(client)
        assert client.get("/health").json() == {
            "status": "ok",
            "embed_model": "embed/m",
            "rerank_model": None,
            "device": "cpu",
        }
        answer = client.post("/rerank", json={"query": "a", "texts": ["a b"]})
        assert _tei_error(answer, 503, "Backend") == "rerank disabled"
        assert client.post("/embed", json={"inputs": "a b"}).json() == [[3.0, 1.0]]


def test_everything_is_503_while_the_models_load() -> None:
    go = threading.Event()

    def load() -> Models:
        go.wait(5)
        return Models(FakeEmbed(), FakeRerank(), "cpu")

    with TestClient(_app(load)) as client:
        for response in (
            client.get("/health"),
            client.post("/embed", json={"inputs": "a"}),
            client.post("/rerank", json={"query": "a", "texts": ["a"]}),
        ):
            assert "loading" in _tei_error(response, 503, "Backend")
        go.set()
        _wait_ready(client)
        assert client.get("/health").json()["device"] == "cpu"


def test_a_failed_load_stays_503_with_the_reason() -> None:
    def load() -> Models:
        raise RuntimeError("CUDA out of memory")

    with TestClient(_app(load)) as client:
        time.sleep(0.05)
        message = _tei_error(client.get("/health"), 503, "Backend")
        assert "loading the models failed" in message and "CUDA out of memory" in message


# --- /embed ----------------------------------------------------------------------------


def test_embed_takes_one_string_or_a_list_and_keeps_the_order(
    client: TestClient, embed: FakeEmbed
) -> None:
    assert client.post("/embed", json={"inputs": "abc"}).json() == [[3.0, 1.0]]
    answer = client.post("/embed", json={"inputs": ["a", "abcd", "ab"], "normalize": False})
    assert answer.json() == [[1.0, 1.0], [4.0, 1.0], [2.0, 1.0]]
    assert embed.calls == [(["abc"], True), (["a", "abcd", "ab"], False)]  # normalize: True


def test_embed_ignores_unknown_tei_fields(client: TestClient) -> None:
    response = client.post("/embed", json={"inputs": "a", "prompt_name": None, "dimensions": 8})
    assert response.status_code == 200


def test_embed_limits(client: TestClient) -> None:
    assert "over the limit of 4" in _tei_error(
        client.post("/embed", json={"inputs": ["a"] * 5}), 413, "Validation"
    )
    assert client.post("/embed", json={"inputs": ["a"] * 4}).status_code == 200
    long = "w " * 7  # 7 words + 2 = 9 tokens > 8
    message = _tei_error(
        client.post("/embed", json={"inputs": ["a", long], "truncate": False}), 413, "Validation"
    )
    assert "9 tokens" in message
    assert client.post("/embed", json={"inputs": [long]}).status_code == 200  # truncated
    assert client.post("/embed", json={"inputs": ["w " * 6], "truncate": False}).status_code == 200


@pytest.mark.parametrize(
    "body",
    [{"inputs": []}, {"inputs": 5}, {"inputs": [1, 2]}, {}, {"inputs": "a", "normalize": "x"}],
    ids=["empty", "number", "numbers", "missing", "bad flag"],
)
def test_embed_validation_errors_are_422_in_tei_format(
    client: TestClient, body: dict[str, Any]
) -> None:
    assert _tei_error(client.post("/embed", json=body), 422, "Validation")


def test_a_broken_body_is_422(client: TestClient) -> None:
    response = client.post(
        "/embed", content=b"{not json", headers={"content-type": "application/json"}
    )
    assert _tei_error(response, 422, "Validation")


def test_a_model_failure_is_500_backend() -> None:
    class Broken(FakeEmbed):
        def embed(self, texts: Sequence[str], normalize: bool) -> list[list[float]]:
            raise RuntimeError("device-side assert")

    with TestClient(_app(lambda: Models(Broken(), FakeRerank(), "cuda"))) as client:
        _wait_ready(client)
        message = _tei_error(client.post("/embed", json={"inputs": "a"}), 500, "Backend")
        assert "device-side assert" in message


# --- /rerank ---------------------------------------------------------------------------


def test_rerank_sorts_by_score_and_keeps_the_input_index(client: TestClient) -> None:
    texts = ["nothing here", "fuse dense and sparse", "dense only"]
    answer = client.post("/rerank", json={"query": "fuse dense", "texts": texts}).json()
    # logits: -1, 1, 0 -> sigmoid; sorted by score, highest first
    assert [item["index"] for item in answer] == [1, 2, 0]
    assert [item["score"] for item in answer] == pytest.approx(
        [sigmoid(1), sigmoid(0), sigmoid(-1)]
    )
    assert all(isinstance(item["index"], int) for item in answer)


def test_rerank_raw_scores_are_the_logits(client: TestClient) -> None:
    body = {"query": "a", "texts": ["b", "a"], "raw_scores": True}
    assert client.post("/rerank", json=body).json() == [
        {"index": 1, "score": 0.0},
        {"index": 0, "score": -1.0},
    ]


def test_equal_scores_keep_the_input_order(client: TestClient) -> None:
    body = {"query": "x", "texts": ["a", "b", "c"]}
    assert [i["index"] for i in client.post("/rerank", json=body).json()] == [0, 1, 2]


def test_rerank_limits(client: TestClient) -> None:
    assert "over the limit of 3" in _tei_error(
        client.post("/rerank", json={"query": "a", "texts": ["a"] * 4}), 413, "Validation"
    )
    pair_too_long = {"query": "a b", "texts": ["w " * 6], "truncate": False}  # 2 + 6 + 3 = 11
    assert "11 tokens" in _tei_error(client.post("/rerank", json=pair_too_long), 413, "Validation")
    assert client.post("/rerank", json={**pair_too_long, "truncate": True}).status_code == 200
    assert _tei_error(client.post("/rerank", json={"query": "a", "texts": []}), 422, "Validation")
    assert _tei_error(client.post("/rerank", json={"texts": ["a"]}), 422, "Validation")


def test_sigmoid_never_overflows() -> None:
    assert sigmoid(0) == 0.5
    assert sigmoid(1000) == 1.0 and sigmoid(-1000) == 0.0
    assert sigmoid(-30) == pytest.approx(9.357622968839299e-14)


# --- GPU calls are serialized, the event loop stays free -------------------------------


async def test_model_calls_are_serialized_and_health_stays_responsive() -> None:
    embed = FakeEmbed(delay=0.1)
    app = _app(lambda: Models(embed, FakeRerank(), "cuda"))
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://m") as client:
            for _ in range(100):
                if (await client.get("/health")).status_code == 200:
                    break
                await asyncio.sleep(0.01)
            calls = [client.post("/embed", json={"inputs": f"text {i}"}) for i in range(4)]
            started = time.perf_counter()
            pending = asyncio.gather(*calls)
            await asyncio.sleep(0.02)
            health = await client.get("/health")
            health_took = time.perf_counter() - started
            answers = await pending
    assert all(a.status_code == 200 for a in answers)
    assert embed.most_active == 1  # one model call at a time
    assert health.status_code == 200 and health_took < 0.2  # not stuck behind 4 x 0.1 s


def test_the_app_imports_without_torch() -> None:
    # torch belongs to backend.py only, which `rag models` imports when it starts.
    code = "import sys, rag.model_server.app; sys.exit(1 if 'torch' in sys.modules else 0)"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr or "torch was imported"


# --- review of 96fa937: cancelled requests, tokenizer failures -------------------------


class _GatedEmbed(FakeEmbed):
    """A model call that signals `entered` and then waits for `release`."""

    def __init__(self) -> None:
        super().__init__()
        self.entered, self.release = threading.Event(), threading.Event()

    def embed(self, texts: Sequence[str], normalize: bool) -> list[list[float]]:
        with self._guard:
            self.active += 1
            self.most_active = max(self.most_active, self.active)
        self.entered.set()
        self.release.wait(5)
        with self._guard:
            self.active -= 1
        return [[1.0, 1.0] for _ in texts]


class _GatedRerank(FakeRerank):
    def __init__(self) -> None:
        self.entered, self.release = threading.Event(), threading.Event()
        self.active = self.most_active = 0
        self._guard = threading.Lock()

    def logits(self, query: str, texts: Sequence[str]) -> list[float]:
        with self._guard:
            self.active += 1
            self.most_active = max(self.most_active, self.active)
        self.entered.set()
        self.release.wait(5)
        with self._guard:
            self.active -= 1
        return [0.0 for _ in texts]


@pytest.mark.parametrize(
    ("path", "body"),
    [("/embed", {"inputs": "a"}), ("/rerank", {"query": "q", "texts": ["a"]})],
    ids=["embed", "rerank"],
)
async def test_a_cancelled_request_keeps_the_model_busy_until_its_call_ends(
    path: str, body: dict[str, Any]
) -> None:
    embed, rerank = _GatedEmbed(), _GatedRerank()
    gate = embed if path == "/embed" else rerank
    app = _app(lambda: Models(embed, rerank, "cuda"))
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://m") as client:
            for _ in range(100):
                if (await client.get("/health")).status_code == 200:
                    break
                await asyncio.sleep(0.01)
            first = asyncio.create_task(client.post(path, json=body))
            assert await asyncio.to_thread(gate.entered.wait, 5)
            first.cancel()  # the client went away; the model call goes on in its thread
            with pytest.raises(asyncio.CancelledError):
                await first
            gate.entered.clear()
            second = asyncio.create_task(client.post(path, json=body))
            await asyncio.sleep(0.2)
            assert not gate.entered.is_set(), "the next call entered the busy model"
            assert (await client.get("/health")).status_code == 200  # the loop is free
            gate.release.set()
            answer = await second
    assert answer.status_code == 200
    assert gate.entered.is_set() and gate.most_active == 1


@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("/embed", {"inputs": ["a"], "truncate": False}),
        ("/rerank", {"query": "q", "texts": ["a"], "truncate": False}),
    ],
    ids=["embed", "rerank"],
)
def test_a_tokenizer_failure_is_500_backend_in_tei_format(path: str, body: dict[str, Any]) -> None:
    class BrokenEmbed(FakeEmbed):
        def length(self, text: str) -> int:
            raise RuntimeError("tokenizer exploded")

    class BrokenRerank(FakeRerank):
        def length(self, query: str, text: str) -> int:
            raise RuntimeError("tokenizer exploded")

    with TestClient(_app(lambda: Models(BrokenEmbed(), BrokenRerank(), "cuda"))) as client:
        _wait_ready(client)
        response = client.post(path, json=body)
        assert "tokenizer exploded" in _tei_error(response, 500, "Backend")
        assert response.headers["content-type"] == "application/json"
