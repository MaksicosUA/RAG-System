"""scripts/proc.sh against an isolated instance: own data dir and free ports, so the services
started by `make up` are never touched."""

import os
import signal
import socket
import subprocess
import time
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest

from rag.mcp_server.server import SHUTDOWN_GRACE_S

pytestmark = pytest.mark.integration

PROC = Path(__file__).parents[2] / "scripts" / "proc.sh"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _listening(port: int) -> bool:
    out = subprocess.run(
        ["ss", "-ltnH", f"sport = :{port}"], capture_output=True, text=True, check=True
    ).stdout
    return bool(out.strip())


def _wait_free(port: int, seconds: float = 10) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if not _listening(port):
            return True
        time.sleep(0.2)
    return False


class Proc:
    """Runs proc.sh with an isolated data dir and ports."""

    def __init__(self, data: Path) -> None:
        self.data = data
        self.http, self.grpc, self.redis = _free_port(), _free_port(), _free_port()
        self.models, self.mcp = _free_port(), _free_port()
        self.env = {
            **os.environ,
            "RAG_PROC_DATA": str(data),
            "RAG_QDRANT_HTTP_PORT": str(self.http),
            "RAG_QDRANT_GRPC_PORT": str(self.grpc),
            "RAG_REDIS_PORT": str(self.redis),
            "RAG_MODELS_PORT": str(self.models),
            "RAG_MCP_PORT": str(self.mcp),
            # `all` here means Qdrant and Redis: the model and MCP servers and the watcher have
            # their own tests.
            "RAG_PROC_SKIP": "models mcp watch",
        }

    def run(self, action: str, target: str, **env: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [str(PROC), action, target],
            env={**self.env, **env},
            capture_output=True,
            text=True,
            timeout=120,
        )

    def popen(self, action: str, target: str) -> subprocess.Popen[str]:
        return subprocess.Popen(
            [str(PROC), action, target],
            env=self.env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )

    def pid(self, svc: str) -> int:
        return int((self.data / "run" / f"{svc}.pid").read_text().split()[0])

    def status(self, svc: str) -> list[str]:
        return self.run("status", svc).stdout.splitlines()[1].split()


@pytest.fixture
def proc(tmp_path: Path) -> Iterator[Proc]:
    p = Proc(tmp_path / "data")
    yield p
    p.run("stop", "all")


@pytest.fixture
def blocker() -> Iterator[socket.socket]:
    """A foreign process-like listener; bind it to a port with `blocker.bind(...)`."""
    s = socket.socket()
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    yield s
    s.close()


def test_start_status_stop_cycle(proc: Proc) -> None:
    started = proc.run("start", "all")
    assert started.returncode == 0, started.stderr
    # Columns: SERVICE STATE PID PORTS HEALTH
    assert proc.status("qdrant") == [
        "qdrant", "running", str(proc.pid("qdrant")), f"{proc.http},{proc.grpc}", "healthy"
    ]  # fmt: skip
    assert proc.status("redis") == [
        "redis", "running", str(proc.pid("redis")), str(proc.redis), "healthy"
    ]  # fmt: skip

    again = proc.run("start", "all")
    assert again.returncode == 0
    assert "already running" in again.stdout

    stopped = proc.run("stop", "all")
    assert stopped.returncode == 0
    for port in (proc.http, proc.grpc, proc.redis):
        assert _wait_free(port), port


@pytest.mark.parametrize("which", ["http", "grpc"])
def test_qdrant_refuses_to_start_when_a_port_is_busy(
    proc: Proc, blocker: socket.socket, which: str
) -> None:
    busy = proc.http if which == "http" else proc.grpc
    blocker.bind(("127.0.0.1", busy))
    blocker.listen()

    result = proc.run("start", "qdrant")

    assert result.returncode == 1
    assert str(busy) in result.stderr
    assert proc.status("qdrant")[1] == "stopped"
    other = proc.grpc if which == "http" else proc.http
    assert not _listening(other), "qdrant must not have been launched"


def test_redis_refuses_to_start_when_its_port_is_busy(proc: Proc, blocker: socket.socket) -> None:
    blocker.bind(("127.0.0.1", proc.redis))
    blocker.listen()
    result = proc.run("start", "redis")
    assert result.returncode == 1
    assert str(proc.redis) in result.stderr


@pytest.fixture
def slow_redis(tmp_path: Path) -> dict[str, str]:
    """PATH with a redis-server that waits 2 s before exec'ing the real one."""
    bindir = tmp_path / "slowbin"
    bindir.mkdir()
    wrapper = bindir / "redis-server"
    wrapper.write_text('#!/usr/bin/env bash\nsleep 2\nexec /usr/bin/redis-server "$@"\n')
    wrapper.chmod(0o755)
    return {"PATH": f"{bindir}:{os.environ['PATH']}"}


def test_slow_start_keeps_pid_file_and_can_be_stopped(
    proc: Proc, slow_redis: dict[str, str]
) -> None:
    result = proc.run("start", "redis", **slow_redis)
    assert result.returncode == 0, result.stderr
    assert proc.status("redis")[-1] == "healthy"
    assert proc.run("stop", "redis").returncode == 0
    assert _wait_free(proc.redis)


def test_slow_start_past_timeout_leaves_no_orphan(proc: Proc, slow_redis: dict[str, str]) -> None:
    result = proc.run("start", "redis", RAG_PROC_HEALTH_TIMEOUT="1", **slow_redis)
    assert result.returncode == 1
    time.sleep(3)  # the wrapper would have exec'ed Redis by now if it were still alive
    assert not _listening(proc.redis)
    assert not (proc.data / "run" / "redis.pid").exists()


def test_reused_pid_is_never_taken_for_ours(proc: Proc) -> None:
    assert proc.run("start", "redis").returncode == 0
    pidfile = proc.data / "run" / "redis.pid"
    _, started = pidfile.read_text().split()
    stranger = subprocess.Popen(["sleep", "60"])
    try:
        # The kernel reused our pid number for another process: same start time is impossible,
        # so pretend the stranger has our pid with our recorded start time.
        pidfile.write_text(f"{stranger.pid} {started}\n")
        assert proc.status("redis")[1] == "stopped"
        assert proc.run("stop", "redis").returncode == 0
        assert stranger.poll() is None, "stop must not signal a foreign process"
    finally:
        stranger.kill()
        stranger.wait()
        # Our real Redis lost its pid file in this test: stop it by port owner.
        subprocess.run(
            ["redis-cli", "-p", str(proc.redis), "shutdown", "nosave"], capture_output=True
        )


def test_frozen_service_is_unhealthy_and_start_fails(proc: Proc) -> None:
    assert proc.run("start", "redis").returncode == 0
    pid = proc.pid("redis")
    os.kill(pid, signal.SIGSTOP)
    try:
        t0 = time.monotonic()
        assert proc.status("redis")[-1] == "unhealthy"
        assert time.monotonic() - t0 < 10, "probes must be bounded"
        result = proc.run("start", "redis", RAG_PROC_HEALTH_TIMEOUT="2")
        assert result.returncode == 1
        assert "not healthy" in result.stderr
        assert "Ready to accept connections" in result.stderr, "TS§13.1: show the log tail"
    finally:
        os.kill(pid, signal.SIGCONT)
    assert proc.run("start", "redis").returncode == 0


def test_stop_kills_a_process_that_ignores_sigterm(proc: Proc) -> None:
    assert proc.run("start", "redis").returncode == 0
    os.kill(proc.pid("redis"), signal.SIGSTOP)  # SIGTERM stays pending; only SIGKILL works
    result = proc.run("stop", "redis")
    assert result.returncode == 0
    assert "killed" in result.stdout
    assert _wait_free(proc.redis)


def test_concurrent_starts_launch_one_instance(proc: Proc) -> None:
    runs = [proc.popen("start", "redis") for _ in range(2)]
    outputs = [r.communicate(timeout=120)[0] for r in runs]
    assert [r.returncode for r in runs] == [0, 0], outputs
    assert sum("started" in o for o in outputs) == 1
    assert sum("already running" in o for o in outputs) == 1
    owners = subprocess.run(
        ["ss", "-ltnpH", f"sport = :{proc.redis}"], capture_output=True, text=True
    ).stdout
    assert f"pid={proc.pid('redis')}," in owners


def test_the_model_server_starts_healthy_and_stops(proc: Proc) -> None:
    # A second, isolated instance on a free port (needs `uv sync --group models` and
    # `make models-fetch`); `start` waits for /health, up to 180 s.
    started = proc.run("start", "models")
    assert started.returncode == 0, started.stdout + started.stderr
    assert proc.status("models") == [
        "models", "running", str(proc.pid("models")), str(proc.models), "healthy"
    ]  # fmt: skip
    stopped = proc.run("stop", "models")
    assert stopped.returncode == 0
    assert _wait_free(proc.models, seconds=30)


def test_the_mcp_server_starts_healthy_and_stops(proc: Proc) -> None:
    # A second MCP server on a free port; it reaches the model server, Qdrant and Redis lazily,
    # so it starts without them.
    started = proc.run("start", "mcp")
    assert started.returncode == 0, started.stdout + started.stderr
    assert proc.status("mcp") == ["mcp", "running", str(proc.pid("mcp")), str(proc.mcp), "healthy"]
    stopped = proc.run("stop", "mcp")
    assert stopped.returncode == 0
    assert _wait_free(proc.mcp, seconds=30)


def test_the_mcp_server_stops_while_a_client_listens(proc: Proc) -> None:
    """A client keeps a `subscriptions/listen` stream (MCP 2026-07-28) open while connected;
    a stop must not wait for it until `proc.sh` kills the server."""
    assert proc.run("start", "mcp").returncode == 0
    version = "2026-07-28"
    listen = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "subscriptions/listen",
        "params": {
            "_meta": {
                "io.modelcontextprotocol/protocolVersion": version,
                "io.modelcontextprotocol/clientCapabilities": {},
            },
            "notifications": {"toolsListChanged": True},
        },
    }
    headers = {
        "accept": "application/json, text/event-stream",
        "mcp-protocol-version": version,
        "mcp-method": "subscriptions/listen",
    }
    url = f"http://127.0.0.1:{proc.mcp}/mcp"
    with (
        httpx.Client(timeout=30) as client,
        client.stream("POST", url, json=listen, headers=headers) as stream,
    ):
        assert stream.headers["content-type"].startswith("text/event-stream")
        started = time.monotonic()
        stopped = proc.run("stop", "mcp")
        took = time.monotonic() - started
        assert stopped.returncode == 0
        assert "killed" not in stopped.stdout + stopped.stderr, stopped.stdout + stopped.stderr
        assert took < SHUTDOWN_GRACE_S
        assert b"notifications/subscriptions/acknowledged" in stream.read()  # a complete response
    assert _wait_free(proc.mcp)


def _watch_env(proc: Proc, tmp: Path, sources: str) -> dict[str, str]:
    """An isolated `rag watch`: its own state.db, and services that are not running, so
    nothing real can be written even by mistake."""
    (tmp / "rag.yaml").write_text(
        f"data_dir: {tmp / 'rag-data'}\n"
        f"qdrant:\n  url: http://127.0.0.1:{proc.http}\n  alias: test_watch\n"
        f"models:\n  embed_url: http://127.0.0.1:{proc.models}\n"
    )
    (tmp / "sources.yaml").write_text(sources)
    return {"RAG_CONFIG": str(tmp / "rag.yaml"), "RAG_SOURCES": str(tmp / "sources.yaml")}


def test_the_watcher_starts_healthy_and_stops(proc: Proc, tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    env = _watch_env(
        proc, tmp_path, f"sources:\n  - id: empty\n    kind: files\n    path: {empty}\n"
    )
    started = proc.run("start", "watch", **env)
    assert started.returncode == 0, started.stdout + started.stderr
    pid = proc.pid("watch")
    assert started.stdout.strip() == f"watch: started (pid {pid})"
    assert proc.status("watch") == ["watch", "running", str(pid), "-", "healthy"]
    ready = proc.data / "run" / "watch.ready"
    assert ready.read_text() == f"{pid}\n"
    stopped = proc.run("stop", "watch")
    assert stopped.returncode == 0
    assert "killed" not in stopped.stdout + stopped.stderr, stopped.stdout
    assert not ready.exists()
    log = (proc.data / "run" / "watch.log").read_text()
    assert "watch: polling empty every 5 s" in log and "watch: stopped" in log, log
    assert proc.status("watch") == ["watch", "stopped", "-", "-", "-"]


def test_a_watcher_with_a_broken_config_fails_to_start(proc: Proc, tmp_path: Path) -> None:
    env = _watch_env(proc, tmp_path, "sources: [")
    result = proc.run("start", "watch", RAG_PROC_HEALTH_TIMEOUT="20", **env)
    assert result.returncode == 1
    assert "watch: failed to become healthy" in result.stderr
    assert "sources.yaml" in result.stderr  # the tail of the log names the problem
    assert not (proc.data / "run" / "watch.pid").exists()


def test_skipped_services_are_left_out_of_all(proc: Proc) -> None:
    result = proc.run("status", "all", RAG_PROC_SKIP="models redis")
    services = [line.split()[0] for line in result.stdout.splitlines()[1:]]
    assert services == ["qdrant", "mcp", "watch"]
