"""`rag models` refuses to start without what it needs, and never downloads (TS§7.1)."""

import importlib.util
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
    if importlib.util.find_spec("torch") is None:  # found, not imported: importing takes seconds
        pytest.skip("needs the `models` group")
    seen: dict[str, Any] = {}
    monkeypatch.setenv("RAG__DATA_DIR", str(tmp_path))
    monkeypatch.setenv("RAG__MODEL_SERVER__PORT", "8099")
    monkeypatch.setattr(serve_module, "missing_models", lambda names, cache: [])
    monkeypatch.setattr(uvicorn, "run", lambda app, **kwargs: seen.update(kwargs, app=app))
    serve_module.serve(load_settings())
    assert (seen["host"], seen["port"]) == ("127.0.0.1", 8099)
    assert serve_module.os.environ["HF_HUB_CACHE"] == str(tmp_path / "models")
    assert serve_module.os.environ["HF_HUB_OFFLINE"] == "1"


def test_with_rerank_off_only_the_embedding_weights_are_required(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ADR-018: a machine without a GPU needs no reranker weights."""
    monkeypatch.setenv("RAG__DATA_DIR", str(tmp_path))
    monkeypatch.setenv("RAG__RETRIEVAL__RERANK_ENABLED", "false")
    result = CliRunner().invoke(app, ["models"])
    assert result.exit_code == 1
    assert "Qwen/Qwen3-Embedding-0.6B" in result.output
    assert "bge-reranker-v2-m3" not in result.output


def test_with_rerank_off_the_server_loads_no_reranker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    uvicorn = pytest.importorskip("uvicorn")
    if importlib.util.find_spec("torch") is None:
        pytest.skip("needs the `models` group")
    import rag.model_server.app as app_module
    import rag.model_server.backend as backend_module

    seen: dict[str, Any] = {}
    monkeypatch.setenv("RAG__DATA_DIR", str(tmp_path))
    monkeypatch.setenv("RAG__RETRIEVAL__RERANK_ENABLED", "false")
    monkeypatch.setattr(
        serve_module, "missing_models", lambda names, cache: seen.update(names=names)
    )
    monkeypatch.setattr(uvicorn, "run", lambda app, **kwargs: None)
    real_create = app_module.create_app

    def create_app(load: Any, **kwargs: Any) -> Any:
        seen.update(kwargs, load=load)
        return real_create(load, **kwargs)

    monkeypatch.setattr(app_module, "create_app", create_app)
    monkeypatch.setattr(
        backend_module, "load_models", lambda server, models, *, rerank: seen.update(rerank=rerank)
    )
    serve_module.serve(load_settings())
    assert seen["names"] == ["Qwen/Qwen3-Embedding-0.6B"]
    assert seen["rerank_model"] is None
    seen["load"]()
    assert seen["rerank"] is False


# --- review of 96fa937: a snapshot folder is not a complete download ---------------------


def _snapshot(cache: Path, model: str, files: dict[str, str]) -> Path:
    """A Hugging Face cache entry: refs/main and a snapshot with these files."""
    repo = cache / ("models--" + model.replace("/", "--"))
    (repo / "refs").mkdir(parents=True)
    (repo / "refs" / "main").write_text("abc123")
    snapshot = repo / "snapshots" / "abc123"
    snapshot.mkdir(parents=True)
    for name, content in files.items():
        (snapshot / name).write_text(content)
    return snapshot


INDEX = '{"weight_map": {"a.weight": "model-1.safetensors", "b.weight": "model-2.safetensors"}}'


@pytest.mark.parametrize(
    ("files", "complete"),
    [
        ({"tokenizer.json": "{}"}, False),  # an interrupted download
        ({"config.json": "{}", "tokenizer.json": "{}"}, False),
        ({"model.safetensors": "w"}, False),  # no config
        ({"config.json": "{}", "model.safetensors": "w"}, True),
        ({"config.json": "{}", "model.safetensors.index.json": INDEX,
          "model-1.safetensors": "w"}, False),  # a shard is missing
        ({"config.json": "{}", "model.safetensors.index.json": INDEX,
          "model-1.safetensors": "w", "model-2.safetensors": "w"}, True),
        ({"config.json": "{}", "model.safetensors.index.json": "not json"}, False),
        # review of aca437b: a broken index is a missing download, never an error
        ({"config.json": "{}", "model.safetensors.index.json": '{"weight_map": {}}'}, False),
        ({"config.json": "{}", "model.safetensors.index.json": '{"weight_map": {"l": 1}}'},
         False),
        ({"config.json": "{}", "model.safetensors.index.json": '{"weight_map": {"l": ""}}'},
         False),
        ({"config.json": "{}", "model.safetensors.index.json": '{"weight_map": ["a"]}'}, False),
        ({"config.json": "{}", "model.safetensors.index.json": "[]"}, False),
        ({"config.json": "{}", "model.safetensors.index.json":
          '{"weight_map": {"l": "../config.json"}}'}, False),
    ],
)  # fmt: skip
def test_only_complete_snapshots_count(
    tmp_path: Path, files: dict[str, str], complete: bool
) -> None:
    _snapshot(tmp_path, "org/model", files)
    assert serve_module.missing_models(["org/model"], tmp_path) == (
        [] if complete else ["org/model"]
    )


def test_an_interrupted_download_names_the_fetch_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = load_settings()
    for model in (settings.models.embed_model, settings.models.rerank_model):
        _snapshot(tmp_path / "models", model, {"tokenizer.json": "{}"})
    monkeypatch.setenv("RAG__DATA_DIR", str(tmp_path))
    result = CliRunner().invoke(app, ["models"])
    assert result.exit_code == 1 and "make models-fetch" in result.output


def test_a_shard_must_be_a_file_of_the_snapshot_itself(tmp_path: Path) -> None:
    index = '{"weight_map": {"layer": "../model.safetensors"}}'
    snapshot = _snapshot(
        tmp_path, "org/model", {"config.json": "{}", "model.safetensors.index.json": index}
    )
    (snapshot.parent / "model.safetensors").write_text("w")  # exists, but outside
    assert serve_module.missing_models(["org/model"], tmp_path) == ["org/model"]


# --- review of 441bf27: a shard value of any JSON type is a missing download -----------

WEIGHT_MAPS = [
    '{"weight_map": {"l": ["model.safetensors"]}}',  # a list
    '{"weight_map": {"l": {"a": 1}}}',  # an object
    '{"weight_map": {"l": null}}',
    '{"weight_map": {"l": true}}',
    '{"weight_map": {"l": "model\\u0000.safetensors"}}',  # NUL
    '{"weight_map": {"l": "' + "x" * 300 + '.safetensors"}}',  # too long for the file system
    '{"weight_map": "model.safetensors"}',
    '"weight_map"',
    "null",
]


@pytest.mark.parametrize("index", WEIGHT_MAPS)
def test_any_broken_index_is_a_missing_model(tmp_path: Path, index: str) -> None:
    _snapshot(tmp_path, "org/model", {"config.json": "{}", "model.safetensors.index.json": index})
    assert serve_module.missing_models(["org/model"], tmp_path) == ["org/model"]


def test_an_unreadable_index_is_a_missing_model(tmp_path: Path) -> None:
    snapshot = _snapshot(tmp_path, "org/model", {"config.json": "{}"})
    (snapshot / "model.safetensors.index.json").write_bytes(b'{"weight_map": {"l": "\xff"}}')
    assert serve_module.missing_models(["org/model"], tmp_path) == ["org/model"]  # not UTF-8
    locked = snapshot / "model.safetensors.index.json"
    locked.write_text('{"weight_map": {"l": "model.safetensors"}}')
    locked.chmod(0)
    try:
        assert serve_module.missing_models(["org/model"], tmp_path) == ["org/model"]
    finally:
        locked.chmod(0o644)


@pytest.mark.parametrize("value", ['["a"]', '{"a": 1}'], ids=["list", "object"])
def test_a_nested_shard_value_still_names_the_fetch_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    settings = load_settings()
    index = '{"weight_map": {"l": ' + value + "}}"
    for model in (settings.models.embed_model, settings.models.rerank_model):
        files = {"config.json": "{}", "model.safetensors.index.json": index}
        _snapshot(tmp_path / "models", model, files)
    monkeypatch.setenv("RAG__DATA_DIR", str(tmp_path))
    result = CliRunner().invoke(app, ["models"])
    assert result.exit_code == 1 and "make models-fetch" in result.output
    assert result.exception is None or isinstance(result.exception, SystemExit)
