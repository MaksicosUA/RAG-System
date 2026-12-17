"""Configuration: `config/rag.yaml`, `config/sources.yaml` and environment overrides (TS§2).

Precedence: `RAG__<SECTION>__<KEY>` environment variables > rag.yaml > defaults below.
`RAG_CONFIG` / `RAG_SOURCES` point to other files. Secrets never live in yaml: the MCP token
comes only from `RAG_MCP_TOKEN`.
"""

import os
import re
from pathlib import Path
from typing import Annotated, Any, Literal, cast

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    StringConstraints,
    ValidationError,
    model_validator,
)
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
_YAML_BOOL = "tag:yaml.org,2002:bool"
_YAML_TIMESTAMP = "tag:yaml.org,2002:timestamp"
ENV_PREFIX = "RAG__"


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


Port = Annotated[int, Field(ge=1, le=65535)]
Positive = Annotated[int, Field(gt=0)]
Seconds = Annotated[float, Field(gt=0)]
# The smallest chunk limit (ADR-004): half of it for the header, the rest holds any one
# character (up to 4 tokens: one per UTF-8 byte in a byte-level tokenizer).
MIN_CHUNK_TOKENS = 8
ChunkLimit = Annotated[int, Field(ge=MIN_CHUNK_TOKENS)]


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid")


class TimeoutsConfig(_Section):
    """HTTP timeouts of the model-server clients, in seconds."""

    connect: Seconds = 2
    embed: Seconds = 30
    rerank: Seconds = 10


class ModelsConfig(_Section):
    """Where the embedding and rerank models are served and how clients call them (TS§7.2)."""

    embed_url: str = "http://127.0.0.1:8081"
    rerank_url: str = "http://127.0.0.1:8081"
    embed_model: str = "Qwen/Qwen3-Embedding-0.6B"
    embed_dim: Positive = 1024
    rerank_model: str = "BAAI/bge-reranker-v2-m3"
    query_instruction: str = (
        "Given a search query about a codebase or technical documentation, "
        "retrieve relevant code or text passages"
    )
    embed_batch_size: Positive = 32
    timeout_s: TimeoutsConfig = Field(default_factory=TimeoutsConfig)
    retries: int = Field(default=2, ge=0)


class ModelServerConfig(_Section):
    """The local model server started by `rag models` (TS§7.1)."""

    host: str = "127.0.0.1"
    port: Port = 8081
    device: str = "cuda"
    dtype: str = "float16"
    embed_max_seq_length: Positive = 1280
    rerank_max_length: Positive = 512
    max_batch_inputs: Positive = 64
    max_rerank_texts: Positive = 128


class HnswConfig(_Section):
    """HNSW index parameters of the dense vectors."""

    m: Positive = 16
    ef_construct: Positive = 128


class QdrantConfig(_Section):
    """Qdrant connection, collection naming and batching (TS§8)."""

    url: str = "http://127.0.0.1:6333"
    alias: str = "kb"
    collection_prefix: str = "kb_v"
    hnsw: HnswConfig = Field(default_factory=HnswConfig)
    search_ef: Positive = 128
    upsert_batch: Positive = 256


class RedisTtlConfig(_Section):
    """Time to live of each cache level, in seconds (TS§10)."""

    embed: Positive = 2_592_000
    results: Positive = 86_400
    rerank: Positive = 604_800


class RedisConfig(_Section):
    """Redis connection and failure handling of the cache (TS§10)."""

    url: str = "redis://127.0.0.1:6380/0"
    socket_timeout_s: Seconds = 0.2
    retry_after_s: Seconds = 30
    ttl_s: RedisTtlConfig = Field(default_factory=RedisTtlConfig)


class ChunkingConfig(_Section):
    """Chunk sizes in tokens and the line window for code without a grammar (TS§5.3)."""

    code_target_tokens: Positive = 400
    code_max_tokens: ChunkLimit = 1000
    code_window_lines: Positive = 60
    code_window_overlap: int = Field(default=10, ge=0)
    prose_target_tokens: Positive = 500
    prose_max_tokens: ChunkLimit = 1000
    prose_overlap_ratio: float = Field(default=0.15, ge=0, lt=1)
    memory_max_tokens: ChunkLimit = 800

    @model_validator(mode="after")
    def _consistent(self) -> "ChunkingConfig":
        if self.code_window_overlap >= self.code_window_lines:
            # The window would never advance: step = lines - overlap <= 0.
            raise ValueError(
                f"code_window_overlap ({self.code_window_overlap}) must be smaller than "
                f"code_window_lines ({self.code_window_lines})"
            )
        if self.code_target_tokens > self.code_max_tokens:
            raise ValueError("code_target_tokens must not exceed code_max_tokens")
        if self.prose_target_tokens > self.prose_max_tokens:
            raise ValueError("prose_target_tokens must not exceed prose_max_tokens")
        return self


class Bm25Config(_Section):
    """BM25 term-frequency saturation (k1) and length normalization (b) (TS§6.2)."""

    k1: float = Field(default=1.2, ge=0)
    b: float = Field(default=0.75, ge=0, le=1)


class RetrievalConfig(_Section):
    """Candidate counts, rerank and post-processing of the search pipeline (TS§9)."""

    prefetch_limit: Positive = 50
    # false: no rerank stage and no reranker in `rag models` (a machine without a GPU, ADR-018).
    rerank_enabled: bool = True
    rerank_top_n: Positive = 30  # ADR-012
    rerank_passage_tokens: Positive = 256  # ADR-012
    # Share of the reranker in the final score; the rest is the store score / its maximum
    # among the reranked candidates (ADR-011). 1 = the reranker alone.
    rerank_weight: float = Field(default=0.5, ge=0, le=1)
    min_rerank_score: float = Field(default=0.0, ge=0, le=1)
    max_chunks_per_doc: Positive = 3
    merge_adjacent: bool = True
    default_top_k: int = Field(default=8, ge=1, le=50)
    default_max_chars: int = Field(default=12000, ge=500, le=50000)


class McpConfig(_Section):
    """The MCP server started by `rag serve` (TS§11)."""

    host: str = "127.0.0.1"
    port: Port = 8765
    path: str = "/mcp"
    allow_reindex: bool = False


Host = Annotated[str, StringConstraints(strip_whitespace=True, to_lower=True, min_length=1)]


class CallbacksConfig(_Section):
    """Where an operation may send its result (`callback_url`, ADR-015): host names or
    addresses, compared without case. A `callback_url` to any other host is refused."""

    allow: list[Host] = Field(default_factory=lambda: ["127.0.0.1", "localhost"])


class ApiConfig(_Section):
    """The REST API of documents next to MCP, on the same port (ADR-014, TS§11.5).

    `archive_days`: how long a replaced or deleted version stays in `data/archive/`.
    `max_wait_s`: the longest a request with `?wait=` is held for its operation to finish.
    `callbacks`: where operations may send their results (ADR-015)."""

    enabled: bool = False
    archive_days: Positive = 90
    max_wait_s: Seconds = 60
    callbacks: CallbacksConfig = Field(default_factory=CallbacksConfig)


class WatchConfig(_Section):
    """`rag watch`: how often the sources are polled and how long changes must stay quiet
    before an incremental ingest starts (ADR-013)."""

    interval_s: Seconds = 5
    quiet_s: Seconds = 2


class Settings(BaseSettings):
    """All of rag.yaml (TS§2.1). Build it with `load_settings()`, not directly."""

    model_config = SettingsConfigDict(
        env_prefix=ENV_PREFIX, env_nested_delimiter="__", extra="forbid", frozen=True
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
    watch: WatchConfig = Field(default_factory=WatchConfig)
    api: ApiConfig = Field(default_factory=ApiConfig)


SourceKind = Literal["repo", "files", "memory"]
DeletePolicy = Literal["allow", "confirm", "never"]


class SourceApi(BaseModel):
    """What the REST API may do with a source (ADR-014): write files (only `kind: files`) and
    delete them at once, after a confirmation, or never."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    write: bool = False
    delete: DeletePolicy = "confirm"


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
    api: SourceApi = Field(default_factory=SourceApi)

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
        if self.api.write and self.kind != "files":
            raise ValueError(f"api.write is only for kind: files, not {self.kind}")
        return self


class SourcesFile(BaseModel):
    """The whole sources.yaml: at least one source, unique ids."""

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


class _ConfigLoader(yaml.SafeLoader):
    """SafeLoader without YAML 1.1 surprises.

    Plain PyYAML turns `on:` into the key True and `2026-02-30` into a date, and its constructors
    fail with arbitrary exceptions on explicit tags (`!!bool maybe` → KeyError, `!!timestamp
    yesterday` → AttributeError). Here only true/false are booleans, nothing becomes a date, and
    every construction problem is a YAMLError. Nothing in our schema is a date or a yes/no word.
    """


def _construct_bool(loader: yaml.SafeLoader, node: yaml.Node) -> bool:
    value = loader.construct_scalar(cast(yaml.ScalarNode, node))
    if _TRUE_FALSE.fullmatch(value):
        return value.lower() == "true"
    raise yaml.constructor.ConstructorError(
        None, None, f"{value!r} is not a boolean (use true or false)", node.start_mark
    )


_TRUE_FALSE = re.compile(r"true|True|TRUE|false|False|FALSE")
_ConfigLoader.yaml_implicit_resolvers = {
    first: [(tag, rx) for tag, rx in resolvers if tag not in (_YAML_BOOL, _YAML_TIMESTAMP)]
    for first, resolvers in yaml.SafeLoader.yaml_implicit_resolvers.items()
}
for _first in "tTfF":
    _ConfigLoader.yaml_implicit_resolvers.setdefault(_first, []).append(
        (_YAML_BOOL, re.compile(f"^(?:{_TRUE_FALSE.pattern})$"))
    )
# No timestamp constructor at all: an explicit !!timestamp is an unknown tag (ConstructorError).
_ConfigLoader.yaml_constructors = {
    tag: ctor for tag, ctor in yaml.SafeLoader.yaml_constructors.items() if tag != _YAML_TIMESTAMP
}
_ConfigLoader.yaml_constructors[_YAML_BOOL] = _construct_bool


def _check_keys(
    path: Path, node: object, where: str = "", ancestors: frozenset[int] = frozenset()
) -> None:
    """Every mapping key must be a string, and no alias may contain itself (`a: &x [*x]`)."""
    if not isinstance(node, dict | list):
        return
    ident = id(cast(object, node))
    if ident in ancestors:
        raise ConfigError(f"{path}: {where or '<root>'}: recursive alias")
    inner = ancestors | {ident}
    if isinstance(node, dict):
        for key, value in cast(dict[object, object], node).items():
            if not isinstance(key, str):
                raise ConfigError(
                    f"{path}: {where or '<root>'}: key {key!r} must be a string (quote it)"
                )
            _check_keys(path, value, f"{where}.{key}" if where else key, inner)
    else:
        for i, item in enumerate(cast(list[object], node)):
            _check_keys(path, item, f"{where}[{i}]", inner)


def _read_yaml(path: Path) -> dict[str, Any]:
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise ConfigError(f"{path}: file not found") from None
    except IsADirectoryError:
        raise ConfigError(f"{path}: is a directory, expected a YAML file") from None
    except OSError as exc:
        raise ConfigError(f"{path}: cannot read: {exc.strerror or exc}") from None
    except UnicodeDecodeError as exc:
        raise ConfigError(f"{path}: not valid UTF-8 at byte {exc.start}") from None
    try:
        data: object = yaml.load(text, Loader=_ConfigLoader)
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path}: invalid YAML: {exc}") from None
    except Exception as exc:
        # Only YAML parsing runs here: any other failure of a PyYAML constructor is still a bad
        # config file, never a crash of the caller.
        raise ConfigError(f"{path}: invalid YAML value ({type(exc).__name__}: {exc})") from None
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: top level must be a mapping")
    mapping = cast(dict[str, Any], data)
    _check_keys(path, mapping)
    return mapping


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


def _check_env_names() -> None:
    """Reject `RAG__…` variables that name no setting.

    pydantic-settings ignores them, so a typo such as RAG__RETRIEVLA__RERANK_TOP_N would
    silently keep the default.
    """
    unknown: list[str] = []
    for name in os.environ:
        if not name.upper().startswith(ENV_PREFIX):
            continue
        parts = name[len(ENV_PREFIX) :].lower().split("__")
        model: type[BaseModel] = Settings
        for i, part in enumerate(parts):
            field = model.model_fields.get(part)
            if field is None:
                unknown.append(name)
                break
            annotation = field.annotation
            if i < len(parts) - 1:
                if isinstance(annotation, type) and issubclass(annotation, BaseModel):
                    model = annotation
                else:  # nesting below a plain value
                    unknown.append(name)
                    break
    if unknown:
        raise ConfigError(f"environment: no such setting for {', '.join(sorted(unknown))}")


def load_settings(path: Path | None = None) -> Settings:
    """Read rag.yaml (or `RAG_CONFIG`), apply `RAG__…` overrides, resolve data_dir."""
    _check_env_names()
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


MIN_API_TOKEN_CHARS = 16


def api_token_file() -> Path:
    """Where `rag api-token` keeps the REST API token: `RAG_API_TOKEN_FILE`, else
    `~/.config/rag/api_token` (outside the shared project directory)."""
    return Path(os.environ.get("RAG_API_TOKEN_FILE") or "~/.config/rag/api_token").expanduser()


def api_token() -> SecretStr | None:
    """Bearer token for the REST API (ADR-014): `RAG_API_TOKEN`, else the token file.

    None if neither is set. A token file others can read, or a token shorter than
    16 characters, is a `ConfigError`.
    """
    token = os.environ.get("RAG_API_TOKEN")
    where = "RAG_API_TOKEN"
    if not token:
        path = api_token_file()
        try:
            mode = path.stat().st_mode
            token = path.read_text(encoding="utf-8").strip()
        except FileNotFoundError:
            return None
        except (OSError, UnicodeDecodeError) as exc:
            raise ConfigError(f"cannot read the API token file {path}: {exc}") from None
        if mode & 0o077:
            raise ConfigError(
                f"the API token file {path} can be read by others; run `chmod 600 {path}`"
            )
        where = str(path)
        if not token:
            return None
    if len(token) < MIN_API_TOKEN_CHARS:
        raise ConfigError(
            f"the API token in {where} is shorter than {MIN_API_TOKEN_CHARS} characters; "
            "run `rag api-token --rotate`"
        )
    return SecretStr(token)
