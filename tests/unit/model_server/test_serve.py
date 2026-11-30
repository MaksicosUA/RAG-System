"""`rag models` refuses to start without what it needs, and never downloads (TS§7.1)."""

import sys
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

import rag.model_server.serve as serve_module
from rag.cli import app
from rag.core.config import load_settings
from rag.core.errors import ConfigError


@pytest.fixture(autouse=True)
def _hub_env(monkeypatch: pytest.MonkeyPatch) -> None:
    # serve() sets these for the whole process: register them so they are restored after.
    for name in ("HF_HUB_CACHE", "HF_HUB_OFFLINE", "HF_HUB_DISABLE_TELEMETRY"):
        monkeypatch.setenv(name, "restored-after-the-test")


def test_missing_weights_name_the_command_that_fetches_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RAG__DATA_DIR", str(tmp_path))
    result = CliRunner().invoke(app, ["models"])
    assert result.exit_code == 1
    assert "make models-fetch" in result.output
    assert "Qwen/Qwen3-Embedding-0.6B" in result.output and "bge-reranker-v2-m3" in result.output
    assert not any(tmp_path.rglob("*.safetensors"))  # nothing was downloaded


def test_without_the_models_group_it_says_how_to_install_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RAG__DATA_DIR", str(tmp_path))
    monkeypatch.setattr(serve_module, "missing_models", lambda names, cache: [])
    monkeypatch.setitem(sys.modules, "uvicorn", None)  # `import uvicorn` raises ImportError
    with pytest.raises(ConfigError, match=r"uv sync --group models"):
        serve_module.serve(load_settings())


def test_it_serves_on_the_configured_address_from_the_local_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    uvicorn = pytest.importorskip("uvicorn")
    pytest.importorskip("fastapi")
    seen: dict[str, Any] = {}
    monkeypatch.setenv("RAG__DATA_DIR", str(tmp_path))
    monkeypatch.setenv("RAG__MODEL_SERVER__PORT", "8099")
    monkeypatch.setattr(serve_module, "missing_models", lambda names, cache: [])
    monkeypatch.setattr(uvicorn, "run", lambda app, **kwargs: seen.update(kwargs, app=app))
    serve_module.serve(load_settings())
    assert (seen["host"], seen["port"]) == ("127.0.0.1", 8099)
    assert serve_module.os.environ["HF_HUB_CACHE"] == str(tmp_path / "models")
    assert serve_module.os.environ["HF_HUB_OFFLINE"] == "1"
