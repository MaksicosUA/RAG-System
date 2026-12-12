"""Callbacks of operations (ADR-015, TS§11.5): the result of an operation POSTed to the
`callback_url` it was asked with, once the operation finishes.

A route checks the address (`check_url`) before it changes anything and records it next to the
operation (`ApiDb.add_callback`). `Courier.deliver_due`, called by `housekeeping` every round,
sends what is due: the operation as `GET /api/operations/{id}` shows it, with `event` and
`attempt`, signed with HMAC-SHA256 over `<timestamp>.<body>` by `RAG_API_CALLBACK_SECRET`.

One attempt and up to three more after `PAUSES_S`. A `2xx` answer is a delivery. No answer, a
timeout, `408`, `429` and `5xx` are tried again; any other answer (a redirect too: none is
followed) gives up at once. A callback given up goes to the audit log; the operation keeps its
status. Callbacks live in `api.db`, so `rag serve` sends after a restart what it had not sent.
"""

import asyncio
import hashlib
import hmac
import json
import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any
from urllib.parse import urlsplit

import httpx

from rag.api.context import PREFIX
from rag.api.db import ApiDb, Callback, Operation, db_time
from rag.api.writes import WriteRefused

log = logging.getLogger(__name__)

SECRET_ENV = "RAG_API_CALLBACK_SECRET"
MAX_URL = 2048
TIMEOUT_S = 10.0
PAUSES_S = (5.0, 30.0, 120.0)  # before the second, third and fourth attempt
EVENT = "operation.finished"
SENDING_AT_ONCE = 8
_RETRIED = frozenset({408, 429})

Describe = Callable[[Operation], dict[str, Any]]


def check_url(url: str, allow: Sequence[str], secret: str | None) -> str:
    """`url` if an operation may send its result there; otherwise `WriteRefused` 422
    `invalid_callback` saying why."""
    problem = _problem(url, allow, secret)
    if problem is not None:
        raise WriteRefused(422, "invalid_callback", f"callback_url: {problem}")
    return url


def signature(secret: str, timestamp: str, body: bytes) -> str:
    """The `X-RAG-Signature` of a callback: `sha256=` and the hex HMAC-SHA256 of
    `<timestamp>.<body>` with the secret."""
    mac = hmac.new(secret.encode(), timestamp.encode() + b"." + body, hashlib.sha256)
    return "sha256=" + mac.hexdigest()


@dataclass(frozen=True, slots=True)
class _Outcome:
    error: str | None  # None: delivered
    retried: bool = False  # worth another attempt
    status: int = 0  # the HTTP answer; 0: none


class Courier:
    """Sends the callbacks that are due (module docstring)."""

    def __init__(
        self,
        db: ApiDb,
        allow: Sequence[str],
        secret: str | None,
        describe: Describe,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._db = db
        self._allow = allow
        self._secret = secret
        self._describe = describe
        self._transport = transport
        self._now = now

    async def deliver_due(self) -> int:
        """Send every callback whose operation has finished and whose attempt is due; how
        many were tried. A failure of one does not stop the others."""
        due = await asyncio.to_thread(self._db.due_callbacks, db_time(self._now()))
        if not due:
            return 0
        gate = asyncio.Semaphore(SENDING_AT_ONCE)

        async def one(callback: Callback) -> None:
            async with gate:
                try:
                    await self._deliver(client, callback)
                except Exception as exc:  # api.db or a bug: the next round tries again
                    log.warning("api: callback of %s failed: %s", callback.op_id, exc)

        async with httpx.AsyncClient(
            transport=self._transport, timeout=TIMEOUT_S, follow_redirects=False, trust_env=False
        ) as client:
            await asyncio.gather(*(one(c) for c in due))
        return len(due)

    async def _deliver(self, client: httpx.AsyncClient, callback: Callback) -> None:
        attempt = callback.attempts + 1
        op = await asyncio.to_thread(self._db.operation, callback.op_id)
        problem = _problem(callback.url, self._allow, self._secret)
        if op is None:
            outcome = _Outcome("the operation is gone")
        elif problem is not None:  # rag serve restarted without the secret, or allow changed
            outcome = _Outcome(problem)
        else:
            outcome = await self._post(client, callback, op, attempt)
        next_at = None
        if outcome.error is not None and outcome.retried and attempt <= len(PAUSES_S):
            next_at = db_time(self._now() + timedelta(seconds=PAUSES_S[attempt - 1]))
        await asyncio.to_thread(
            self._db.record_attempt, callback.op_id, error=outcome.error, next_at=next_at
        )
        host = urlsplit(callback.url).hostname
        if outcome.error is None:
            log.info("api: callback of %s delivered to %s", callback.op_id, host)
        elif next_at is None:
            detail = f"callback to {host} given up after {attempt} attempts: {outcome.error}"
            log.warning("api: %s: %s", callback.op_id, detail)
            await asyncio.to_thread(
                self._db.audit,
                method="CALLBACK",
                path=f"{PREFIX}/operations/{callback.op_id}",
                status=outcome.status,
                client="rag serve",
                op_id=callback.op_id,
                detail=detail,
            )

    async def _post(
        self, client: httpx.AsyncClient, callback: Callback, op: Operation, attempt: int
    ) -> _Outcome:
        assert self._secret is not None
        info = await asyncio.to_thread(self._describe, op)
        info.pop("callback", None)  # the state before this attempt would only mislead
        body = json.dumps({"event": EVENT, "attempt": attempt, **info}).encode()
        timestamp = str(int(time.time()))
        headers = {
            "content-type": "application/json",
            "user-agent": "rag-serve",
            "x-rag-event": EVENT,
            "x-rag-operation-id": op.op_id,
            "x-rag-timestamp": timestamp,
            "x-rag-signature": signature(self._secret, timestamp, body),
        }
        try:
            response = await client.post(callback.url, content=body, headers=headers)
        except httpx.HTTPError as exc:
            reason = f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
            return _Outcome(reason, retried=True)
        if response.is_success:
            return _Outcome(None, status=response.status_code)
        code = response.status_code
        return _Outcome(f"HTTP {code}", code in _RETRIED or code >= 500, code)


def _problem(url: str, allow: Sequence[str], secret: str | None) -> str | None:
    """Why an operation may not send its result to `url`, or None."""
    if not secret:
        return f"callbacks are off: rag serve has no {SECRET_ENV}"
    if len(url) > MAX_URL:
        return f"longer than {MAX_URL} characters"
    if any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in url):
        return "contains spaces or control characters"
    try:
        parts = urlsplit(url)
        host = parts.hostname
        _ = parts.port  # a port that is not a number raises
    except ValueError:
        return "not a valid URL"
    if parts.scheme not in ("http", "https"):
        return "only http and https"
    if parts.username is not None or parts.password is not None:
        return "no user or password in the address"
    if not host:
        return "no host"
    if host not in allow:
        return f"host {host!r} is not in api.callbacks.allow"
    return None
