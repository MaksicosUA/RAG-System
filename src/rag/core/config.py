"""Configuration: `config/rag.yaml`, `config/sources.yaml` and environment overrides (TS§2).

Precedence: `RAG__<SECTION>__<KEY>` environment variables > rag.yaml > defaults below.
`RAG_CONFIG` / `RAG_SOURCES` point to other files. Secrets never live in yaml: the MCP token
comes only from `RAG_MCP_TOKEN`.
"""

import os
import re
from pathlib import Path
from typing import Any, Literal, cast

import yaml
from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError, model_validator
from pydantic_settings import (
    BaseSettings,
    InitSettingsSource,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)
from pydantic_settings.exceptions import SettingsError

from rag.core.errors import ConfigError

# src/rag/core/config.py → the checkout (main or a worktree) this code runs from.
CHECKOUT = Path(__file__).resolve().parents[3]

SOURCE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]*$")


def project_root(checkout: Path = CHECKOUT) -> Path:
    """The main checkout. Worktrees share its data/ (ADR-001 п. 8), like scripts/proc.sh."""
    dotgit = checkout / ".git"
    if dotgit.is_file():  # a worktree: "gitdir: <main>/.git/worktrees/<name>"
        text = dotgit.read_text().strip()
        if text.startswith("gitdir:"):
            gitdir = (checkout / text.removeprefix("gitdir:").strip()).resolve()
            commondir = gitdir / "commondir"
            if commondir.is_file():
                return (gitdir / commondir.read_text().strip()).resolve().parent
    return checkout


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid")


class TimeoutsConfig(_Section):
    connect: float = 2
    embed: float = 30
    rerank: float = 10


class ModelsConfig(_Section):
    embed_url: str = "http://127.0.0.1:8081"
    rerank_url: str = "http://127.0.0.1:8081"
    embed_model: str = "Qwen/Qwen3-Embedding-0.6B"
    embed_dim: int = Field(default=1024, gt=0)
    rerank_model: str = "BAAI/bge-reranker-v2-m3"
    query_instruction: str = (
        "Given a search query about a codebase or technical documentation, "
        "retrieve relevant code or text passages"
    )
    embed_batch_size: int = Field(default=32, gt=0)
    timeout_s: TimeoutsConfig = Field(default_factory=TimeoutsConfig)
    retries: int = Field(default=2, ge=0)


class ModelServerConfig(_Section):
    host: str = "127.0.0.1"
    port: int = 8081
    device: str = "cuda"
    dtype: str = "float16"
    embed_max_seq_length: int = 1280
    rerank_max_length: int = 512
    max_batch_inputs: int = 64
    max_rerank_texts: int = 128


class HnswConfig(_Section):
    m: int = 16
    ef_construct: int = 128


class QdrantConfig(_Section):
    url: str = "http://127.0.0.1:6333"
    alias: str = "kb"
    collection_prefix: str = "kb_v"
    hnsw: HnswConfig = Field(default_factory=HnswConfig)
    search_ef: int = 128
    upsert_batch: int = Field(default=256, gt=0)


class RedisTtlConfig(_Section):
    embed: int = 2_592_000
    results: int = 86_400
    rerank: int = 604_800


class RedisConfig(_Section):
    url: str = "redis://127.0.0.1:6380/0"
    socket_timeout_s: float = 0.2
    retry_after_s: float = 30
    ttl_s: RedisTtlConfig = Field(default_factory=RedisTtlConfig)


class ChunkingConfig(_Section):
    code_target_tokens: int = 400
    code_max_tokens: int = 1000
    code_window_lines: int = 60
    code_window_overlap: int = 10
    prose_target_tokens: int = 500
    prose_max_tokens: int = 1000
    prose_overlap_ratio: float = Field(default=0.15, ge=0, lt=1)
    memory_max_tokens: int = 800


class Bm25Config(_Section):
    k1: float = 1.2
    b: float = Field(default=0.75, ge=0, le=1)


class RetrievalConfig(_Section):
    prefetch_limit: int = Field(default=50, gt=0)
    rerank_top_n: int = Field(default=40, gt=0)
    rerank_passage_tokens: int = Field(default=512, gt=0)
    min_rerank_score: float = Field(default=0.0, ge=0, le=1)
    max_chunks_per_doc: int = Field(default=3, gt=0)
    merge_adjacent: bool = True
    default_top_k: int = Field(default=8, ge=1, le=50)
    default_max_chars: int = Field(default=12000, ge=500, le=50000)


class McpConfig(_Section):
    host: str = "127.0.0.1"
    port: int = 8765
    path: str = "/mcp"
    allow_reindex: bool = False


class Settings(BaseSettings):
    """All of rag.yaml (TS§2.1). Build it with `load_settings()`, not directly."""

    model_config = SettingsConfigDict(
        env_prefix="RAG__", env_nested_delimiter="__", extra="forbid", frozen=True
    )

    data_dir: Path = Path("data")
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    models: ModelsConfig = Field(default_factory=ModelsConfig)
    model_server: ModelServerConfig = Field(default_factory=ModelServerConfig)
    qdrant: QdrantConfig = Field(default_factory=QdrantConfig)
    redis: RedisConfig = Field(default_factory=RedisConfig)
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    bm25: Bm25Config = Field(default_factory=Bm25Config)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    mcp: McpConfig = Field(default_factory=McpConfig)


SourceKind = Literal["repo", "files", "memory"]


class SourceConfig(BaseModel):
    """One entry of sources.yaml (TS§2.2)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    kind: SourceKind
    path: Path
    include: list[str] = Field(default_factory=lambda: ["**/*"])
    exclude: list[str] = Field(default_factory=list[str])
    respect_gitignore: bool
    max_file_bytes: int = Field(default=2_000_000, gt=0)

    @model_validator(mode="before")
    @classmethod
    def _gitignore_default(cls, data: Any) -> Any:
        fields = cast(dict[str, Any], data) if isinstance(data, dict) else None
        if fields is not None and fields.get("respect_gitignore") is None:
            return {**fields, "respect_gitignore": fields.get("kind") == "repo"}
        return cast(Any, data)

    @model_validator(mode="after")
    def _check(self) -> "SourceConfig":
        if not SOURCE_ID_RE.fullmatch(self.id):
            raise ValueError(f"id {self.id!r} must match {SOURCE_ID_RE.pattern}")
        if not self.path.is_absolute():
            raise ValueError(f"path {str(self.path)!r} must be absolute")
        if not self.path.is_dir():
            raise ValueError(f"path {str(self.path)!r} does not exist or is not a directory")
        return self


class SourcesFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sources: list[SourceConfig] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique_ids(self) -> "SourcesFile":
        seen: set[str] = set()
        for source in self.sources:
            if source.id in seen:
                raise ValueError(f"duplicate source id {source.id!r}")
            seen.add(source.id)
        return self


def _read_yaml(path: Path) -> dict[str, Any]:
    try:
        data: object = yaml.safe_load(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ConfigError(f"{path}: file not found") from None
    except IsADirectoryError:
        raise ConfigError(f"{path}: is a directory, expected a YAML file") from None
    except OSError as exc:
        raise ConfigError(f"{path}: cannot read: {exc.strerror or exc}") from None
    except UnicodeDecodeError as exc:
        raise ConfigError(f"{path}: not valid UTF-8 at byte {exc.start}") from None
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path}: invalid YAML: {exc}") from None
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: top level must be a mapping")
    return cast(dict[str, Any], data)


def _describe(path: Path, exc: ValidationError) -> str:
    problems: list[str] = []
    for err in exc.errors():
        loc = "".join(f"[{p}]" if isinstance(p, int) else f".{p}" for p in err["loc"]).lstrip(".")
        problems.append(f"{loc or '<root>'}: {err['msg']}")
    return f"{path}: " + "; ".join(problems)


def _config_path(explicit: Path | None, env: str, default: str) -> Path:
    if explicit is not None:
        return explicit
    from_env = os.environ.get(env)
    return Path(from_env) if from_env else CHECKOUT / "config" / default


def load_settings(path: Path | None = None) -> Settings:
    """Read rag.yaml (or `RAG_CONFIG`), apply `RAG__…` overrides, resolve data_dir."""
    path = _config_path(path, "RAG_CONFIG", "rag.yaml")
    data = _read_yaml(path)

    class _FromYaml(Settings):
        @classmethod
        def settings_customise_sources(
            cls,
            settings_cls: type[BaseSettings],
            init_settings: PydanticBaseSettingsSource,
            env_settings: PydanticBaseSettingsSource,
            dotenv_settings: PydanticBaseSettingsSource,
            file_secret_settings: PydanticBaseSettingsSource,
        ) -> tuple[PydanticBaseSettingsSource, ...]:
            return (env_settings, InitSettingsSource(settings_cls, init_kwargs=data))

    try:
        settings: Settings = _FromYaml()
    except ValidationError as exc:
        raise ConfigError(_describe(path, exc)) from None
    except SettingsError as exc:  # e.g. RAG__RETRIEVAL=x: a section given a non-JSON value
        raise ConfigError(f"environment: {exc}") from None
    if not settings.data_dir.is_absolute():
        settings = settings.model_copy(update={"data_dir": project_root() / settings.data_dir})
    return settings


def load_sources(path: Path | None = None) -> list[SourceConfig]:
    """Read and validate sources.yaml (or `RAG_SOURCES`) (TS§2.2)."""
    path = _config_path(path, "RAG_SOURCES", "sources.yaml")
    try:
        return SourcesFile.model_validate(_read_yaml(path)).sources
    except ValidationError as exc:
        raise ConfigError(_describe(path, exc)) from None


def mcp_token() -> SecretStr | None:
    """Bearer token for the MCP server, from `RAG_MCP_TOKEN` only (TS§11.3)."""
    token = os.environ.get("RAG_MCP_TOKEN")
    return SecretStr(token) if token else None
