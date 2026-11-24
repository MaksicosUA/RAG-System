"""Checks against the services started by `make up` (TS§13.1)."""

import httpx
import pytest
import redis

pytestmark = pytest.mark.integration


def test_qdrant_is_ready_on_localhost() -> None:
    response = httpx.get("http://127.0.0.1:6333/readyz", timeout=2)
    assert response.status_code == 200


def test_qdrant_version_matches_pinned_client() -> None:
    # TS§1: the server is not newer than the client's major.minor (qdrant-client 1.20).
    version = httpx.get("http://127.0.0.1:6333/", timeout=2).json()["version"]
    assert version.startswith("1.20.")


def test_redis_is_our_own_instance() -> None:
    client = redis.Redis(host="127.0.0.1", port=6380, socket_timeout=1)
    assert client.ping()
    config = client.config_get("maxmemory*")
    assert config["maxmemory"] == str(512 * 1024 * 1024)
    assert config["maxmemory-policy"] == "allkeys-lru"
    assert client.config_get("save")["save"] == ""
