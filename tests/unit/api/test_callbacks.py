"""Callbacks of operations (ADR-015): the address check, the signature, sending and retries."""

import hashlib
import hmac
import json
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest

from rag.api.callbacks import MAX_URL, PAUSES_S, Courier, check_url, signature
from rag.api.db import ApiDb, Operation, OperationStatus, db_time
from rag.api.writes import WriteRefused

SECRET = "callback-secret-0123456789"
ALLOW = ["127.0.0.1", "localhost"]
URL = "http://127.0.0.1:5678/webhook/rag"
START = datetime(2026, 12, 12, 10, 0, 0, tzinfo=UTC)


# --- the address -------------------------------------------------------------------------


@pytest.mark.parametrize(
    "url",
    [
        URL,
        "https://localhost/webhook/rag?run=1",
        "http://LOCALHOST:5678/x",
        "http://127.0.0.1/x#part",
    ],
)
def test_an_address_on_an_allowed_host_is_taken(url: str) -> None:
    assert check_url(url, ALLOW, SECRET) == url


@pytest.mark.parametrize(
    ("url", "why"),
    [
        ("http://example.com/hook", "host 'example.com' is not in api.callbacks.allow"),
        ("http://127.0.0.2/hook", "host '127.0.0.2' is not in api.callbacks.allow"),
        ("http://localhost.example.com/hook", "is not in api.callbacks.allow"),
        ("ftp://localhost/hook", "only http and https"),
        ("file:///etc/passwd", "only http and https"),
        ("localhost:5678/hook", "only http and https"),
        ("http:///hook", "no host"),
        ("http://user:pw@localhost/hook", "no user or password"),
        ("http://localhost:port/hook", "not a valid URL"),
        ("http://[::1/hook", "not a valid URL"),
        ("http://localhost/a b", "spaces or control characters"),
        ("http://localhost/\nx", "spaces or control characters"),
        ("http://localhost/" + "a" * MAX_URL, f"longer than {MAX_URL} characters"),
    ],
)
def test_any_other_address_is_refused(url: str, why: str) -> None:
    with pytest.raises(WriteRefused) as refused:
        check_url(url, ALLOW, SECRET)
    assert (refused.value.status, refused.value.code) == (422, "invalid_callback")
    assert why in refused.value.message


@pytest.mark.parametrize("secret", [None, ""])
def test_no_secret_means_no_callbacks(secret: str | None) -> None:
    with pytest.raises(WriteRefused, match="RAG_API_CALLBACK_SECRET"):
        check_url(URL, ALLOW, secret)


def test_the_longest_address_is_taken() -> None:
    url = "http://localhost/" + "a" * (MAX_URL - len("http://localhost/"))
    assert len(url) == MAX_URL
    assert check_url(url, ALLOW, SECRET) == url


def test_the_signature_is_hmac_sha256_of_timestamp_dot_body() -> None:
    body = b'{"event": "operation.finished"}'
    expected = hmac.new(SECRET.encode(), b"1797000000." + body, hashlib.sha256).hexdigest()
    assert signature(SECRET, "1797000000", body) == "sha256=" + expected
    assert signature(SECRET, "1797000001", body) != signature(SECRET, "1797000000", body)


# --- sending -----------------------------------------------------------------------------


class Clock:
    def __init__(self) -> None:
        self.at = START

    def __call__(self) -> datetime:
        return self.at

    def text(self) -> str:
        return db_time(self.at)


class Hook:
    """The receiving end: answers with `answers` in turn (a status, or an exception)."""

    def __init__(self, *answers: int | Exception) -> None:
        self.answers = list(answers)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        answer = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        if isinstance(answer, Exception):
            raise answer
        return httpx.Response(answer, headers={"location": "http://localhost/elsewhere"})


@pytest.fixture
def db(tmp_path: Path) -> Iterator[ApiDb]:
    clock = Clock()
    database = ApiDb.open(tmp_path / "api.db", now=clock.text)
    yield database
    database.close()


def describe(op: Operation) -> dict[str, Any]:
    return {"operation_id": op.op_id, "status": op.status, "callback": {"stale": True}}


def courier(
    db: ApiDb,
    hook: Hook,
    clock: Clock,
    *,
    secret: str | None = SECRET,
    allow: list[str] | None = None,
) -> Courier:
    return Courier(
        db,
        ALLOW if allow is None else allow,
        secret,
        describe,
        transport=httpx.MockTransport(hook),
        now=clock,
    )


def finished(db: ApiDb, status: OperationStatus = "done", url: str = URL) -> Operation:
    op = db.add_operation("write", status=status, source_id="articles", path="x.md")
    db.add_callback(op.op_id, url)
    return op


async def test_a_finished_operation_is_sent_signed(db: ApiDb) -> None:
    op = finished(db)
    hook = Hook(200)
    assert await courier(db, hook, Clock()).deliver_due() == 1
    [request] = hook.requests
    assert (request.method, str(request.url)) == ("POST", URL)
    body = request.content
    assert json.loads(body) == {
        "event": "operation.finished",
        "attempt": 1,
        "operation_id": op.op_id,
        "status": "done",
    }  # the stale `callback` field of the description is left out
    timestamp = request.headers["x-rag-timestamp"]
    assert timestamp.isdigit()
    assert request.headers["x-rag-signature"] == signature(SECRET, timestamp, body)
    assert request.headers["x-rag-event"] == "operation.finished"
    assert request.headers["x-rag-operation-id"] == op.op_id
    assert request.headers["content-type"] == "application/json"
    sent = db.callback_of(op.op_id)
    assert sent is not None
    assert (sent.status, sent.attempts, sent.next_at, sent.last_error) == (
        "delivered",
        1,
        None,
        None,
    )
    assert await courier(db, hook, Clock()).deliver_due() == 0  # never sent twice
    assert len(hook.requests) == 1


@pytest.mark.parametrize("status", ["done", "failed", "expired", "cancelled"])
async def test_every_finished_status_is_sent(db: ApiDb, status: OperationStatus) -> None:
    finished(db, status)
    hook = Hook(204)
    assert await courier(db, hook, Clock()).deliver_due() == 1
    assert json.loads(hook.requests[0].content)["status"] == status


@pytest.mark.parametrize("status", ["written", "indexing", "awaiting_confirmation"])
async def test_an_unfinished_operation_is_not_sent(db: ApiDb, status: OperationStatus) -> None:
    op = finished(db, status)
    hook = Hook(200)
    assert await courier(db, hook, Clock()).deliver_due() == 0
    assert hook.requests == []
    db.set_status(op.op_id, "done")
    assert await courier(db, hook, Clock()).deliver_due() == 1


@pytest.mark.parametrize(
    "answer",
    [500, 503, 408, 429, httpx.ConnectError("refused"), httpx.ReadTimeout("slow")],
)
async def test_a_failure_worth_retrying_waits_for_the_pause(
    db: ApiDb, answer: int | Exception
) -> None:
    op = finished(db)
    clock = Clock()
    hook = Hook(answer)
    assert await courier(db, hook, clock).deliver_due() == 1
    waiting = db.callback_of(op.op_id)
    assert waiting is not None
    assert (waiting.status, waiting.attempts) == ("pending", 1)
    assert waiting.next_at == db_time(START + timedelta(seconds=PAUSES_S[0]))
    assert waiting.last_error is not None
    clock.at = START + timedelta(seconds=PAUSES_S[0] - 1)
    assert await courier(db, hook, clock).deliver_due() == 0  # not yet
    clock.at = START + timedelta(seconds=PAUSES_S[0])
    assert await courier(db, hook, clock).deliver_due() == 1
    assert len(hook.requests) == 2
    assert json.loads(hook.requests[1].content)["attempt"] == 2


async def test_four_attempts_then_it_is_given_up_and_audited(db: ApiDb) -> None:
    op = finished(db)
    clock = Clock()
    hook = Hook(500)
    pauses = [0.0, *PAUSES_S]
    for attempt, pause in enumerate(pauses, start=1):
        clock.at += timedelta(seconds=pause)
        assert await courier(db, hook, clock).deliver_due() == 1
        held = db.callback_of(op.op_id)
        assert held is not None and held.attempts == attempt
    assert len(hook.requests) == 4
    given_up = db.callback_of(op.op_id)
    assert given_up is not None
    assert (given_up.status, given_up.next_at, given_up.last_error) == ("failed", None, "HTTP 500")
    clock.at += timedelta(days=1)
    assert await courier(db, hook, clock).deliver_due() == 0
    [entry] = [e for e in db.audit_entries() if e.method == "CALLBACK"]
    assert (entry.path, entry.status, entry.op_id, entry.client) == (
        f"/api/operations/{op.op_id}",
        500,
        op.op_id,
        "rag serve",
    )
    assert entry.detail == "callback to 127.0.0.1 given up after 4 attempts: HTTP 500"
    operation = db.operation(op.op_id)
    assert operation is not None and operation.status == "done"  # the operation keeps it


@pytest.mark.parametrize("code", [400, 401, 404, 410, 301, 302, 307])
async def test_another_answer_gives_up_at_once(db: ApiDb, code: int) -> None:
    op = finished(db)
    hook = Hook(code)
    assert await courier(db, hook, Clock()).deliver_due() == 1
    assert len(hook.requests) == 1  # a redirect is not followed
    held = db.callback_of(op.op_id)
    assert held is not None
    assert (held.status, held.attempts, held.last_error) == ("failed", 1, f"HTTP {code}")
    [entry] = [e for e in db.audit_entries() if e.method == "CALLBACK"]
    assert entry.status == code


async def test_without_the_secret_nothing_is_sent(db: ApiDb) -> None:
    op = finished(db)  # asked while rag serve had the secret; restarted without it
    hook = Hook(200)
    assert await courier(db, hook, Clock(), secret=None).deliver_due() == 1
    assert hook.requests == []
    held = db.callback_of(op.op_id)
    assert held is not None
    assert held.status == "failed"
    assert held.last_error is not None and "RAG_API_CALLBACK_SECRET" in held.last_error
    [entry] = [e for e in db.audit_entries() if e.method == "CALLBACK"]
    assert entry.status == 0  # no answer


async def test_a_host_taken_off_the_list_is_not_sent_to(db: ApiDb) -> None:
    op = finished(db)
    hook = Hook(200)
    assert await courier(db, hook, Clock(), allow=["n8n.local"]).deliver_due() == 1
    assert hook.requests == []
    held = db.callback_of(op.op_id)
    assert held is not None
    assert held.status == "failed"
    assert held.last_error == "host '127.0.0.1' is not in api.callbacks.allow"


async def test_one_bad_receiver_does_not_hold_up_the_others(db: ApiDb) -> None:
    ok = finished(db, url="http://127.0.0.1:5678/ok")
    bad = finished(db, url="http://localhost:5678/bad")

    def hook(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/bad":
            raise httpx.ConnectError("refused")
        return httpx.Response(200)

    sender = Courier(db, ALLOW, SECRET, describe, transport=httpx.MockTransport(hook), now=Clock())
    assert await sender.deliver_due() == 2
    got_ok, got_bad = db.callback_of(ok.op_id), db.callback_of(bad.op_id)
    assert got_ok is not None and got_ok.status == "delivered"
    assert got_bad is not None and (got_bad.status, got_bad.attempts) == ("pending", 1)
    assert got_bad.last_error == "ConnectError: refused"


async def test_a_broken_description_is_tried_again_next_round(db: ApiDb) -> None:
    op = finished(db)
    calls: list[str] = []

    def broken(operation: Operation) -> dict[str, Any]:
        calls.append(operation.op_id)
        raise RuntimeError("bug")

    hook = Hook(200)
    sender = Courier(db, ALLOW, SECRET, broken, transport=httpx.MockTransport(hook), now=Clock())
    assert await sender.deliver_due() == 1  # logged, not raised
    held = db.callback_of(op.op_id)
    assert held is not None and (held.status, held.attempts) == ("pending", 0)
    assert calls == [op.op_id]
