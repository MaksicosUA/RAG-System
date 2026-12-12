import contextlib
import os
import re
from pathlib import Path

import pytest
import yaml

from rag.core.config import (
    CHECKOUT,
    Settings,
    api_token,
    load_settings,
    load_sources,
    mcp_token,
    project_root,
)
from rag.core.errors import ConfigError


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in list(os.environ):
        if key.startswith("RAG"):
            monkeypatch.delenv(key)


def _write(path: Path, data: object) -> Path:
    path.write_text(yaml.safe_dump(data))
    return path


# --- rag.yaml ---------------------------------------------------------------------------


def test_repo_rag_yaml_equals_the_ts_defaults() -> None:
    # config/rag.yaml is TS§2.1 verbatim, so it must not differ from the code defaults.
    loaded = load_settings(CHECKOUT / "config" / "rag.yaml")
    assert loaded.model_dump(exclude={"data_dir"}) == Settings().model_dump(exclude={"data_dir"})


def test_some_ts_defaults() -> None:
    s = Settings()
    assert s.models.embed_dim == 1024
    assert s.models.timeout_s.embed == 30
    assert s.qdrant.alias == "kb"
    assert s.redis.url == "redis://127.0.0.1:6380/0"
    assert s.redis.ttl_s.rerank == 604_800
    assert s.retrieval.rerank_top_n == 30
    assert s.chunking.prose_overlap_ratio == 0.15
    assert s.mcp.allow_reindex is False
    assert (s.watch.interval_s, s.watch.quiet_s) == (5, 2)
    assert s.api.enabled is False
    assert s.api.callbacks.allow == ["127.0.0.1", "localhost"]


def test_empty_yaml_gives_defaults(tmp_path: Path) -> None:
    path = tmp_path / "rag.yaml"
    path.write_text("")
    assert load_settings(path).retrieval.rerank_top_n == 30


def test_yaml_overrides_defaults_and_keeps_the_rest_of_a_section(tmp_path: Path) -> None:
    s = load_settings(_write(tmp_path / "rag.yaml", {"retrieval": {"rerank_top_n": 20}}))
    assert s.retrieval.rerank_top_n == 20
    assert s.retrieval.prefetch_limit == 50


def test_env_overrides_yaml(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = _write(tmp_path / "rag.yaml", {"retrieval": {"rerank_top_n": 20, "prefetch_limit": 30}})
    monkeypatch.setenv("RAG__RETRIEVAL__RERANK_TOP_N", "10")
    monkeypatch.setenv("RAG__MODELS__TIMEOUT_S__EMBED", "5")
    monkeypatch.setenv("RAG__LOG_LEVEL", "DEBUG")
    s = load_settings(path)
    assert s.retrieval.rerank_top_n == 10
    assert s.retrieval.prefetch_limit == 30  # from yaml, untouched by env
    assert s.models.timeout_s.embed == 5
    assert s.log_level == "DEBUG"


def test_rag_config_env_points_to_another_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _write(tmp_path / "other.yaml", {"qdrant": {"alias": "test"}})
    monkeypatch.setenv("RAG_CONFIG", str(path))
    assert load_settings().qdrant.alias == "test"


@pytest.mark.parametrize(
    ("data", "field"),
    [
        ({"retrieval": {"rerank_topn": 5}}, "retrieval.rerank_topn"),
        ({"retrieval": {"rerank_top_n": "many"}}, "retrieval.rerank_top_n"),
        ({"retrieval": {"rerank_weight": 1.5}}, "retrieval.rerank_weight"),
        ({"retrieval": {"rerank_weight": -0.1}}, "retrieval.rerank_weight"),
        ({"bm25": {"b": 2}}, "bm25.b"),
        ({"log_level": "LOUD"}, "log_level"),
        ({"unknown": 1}, "unknown"),
    ],
)
def test_invalid_settings_name_the_field(tmp_path: Path, data: object, field: str) -> None:
    with pytest.raises(ConfigError, match=field.replace(".", r"\.")):
        load_settings(_write(tmp_path / "rag.yaml", data))


def test_invalid_env_value_names_the_field(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG__RETRIEVAL__RERANK_TOP_N", "-1")
    with pytest.raises(ConfigError, match=r"retrieval\.rerank_top_n"):
        load_settings(_write(tmp_path / "rag.yaml", {}))


@pytest.mark.parametrize(
    "name",
    [
        "RAG__RETRIEVLA__RERANK_TOP_N",  # typo in the section
        "RAG__RETRIEVAL__RERANK_TOPN",  # typo in the key
        "RAG__LOG_LEVEL__X",  # nesting below a plain value
        "RAG__MODELS__TIMEOUT_S__EMBEDD",  # typo two levels down
        "rag__retrievla__rerank_top_n",  # pydantic-settings matches case-insensitively, so do we
        "RAG__",
    ],
)
def test_unknown_env_setting_is_rejected_not_ignored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    monkeypatch.setenv(name, "19")
    with pytest.raises(ConfigError, match=re.escape(name)):
        load_settings(_write(tmp_path / "rag.yaml", {}))


def test_known_env_names_including_whole_sections_are_accepted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RAG__RETRIEVAL", '{"rerank_top_n": 5}')
    monkeypatch.setenv("RAG__MODELS__TIMEOUT_S__EMBED", "7")
    monkeypatch.setenv("RAG_CONFIG_UNRELATED", "x")  # single underscore: not a setting override
    s = load_settings(_write(tmp_path / "rag.yaml", {}))
    assert (s.retrieval.rerank_top_n, s.models.timeout_s.embed) == (5, 7)


@pytest.mark.parametrize(
    ("chunking", "message"),
    [
        ({"code_window_lines": 60, "code_window_overlap": 60}, "must be smaller than"),
        ({"code_window_lines": 60, "code_window_overlap": 61}, "must be smaller than"),
        ({"code_target_tokens": 1001}, "code_target_tokens must not exceed"),
        ({"prose_target_tokens": 1001}, "prose_target_tokens must not exceed"),
        ({"code_window_lines": 0}, r"chunking\.code_window_lines"),
        ({"code_window_overlap": -1}, r"chunking\.code_window_overlap"),
        ({"memory_max_tokens": 0}, r"chunking\.memory_max_tokens"),
        # ADR-004: a limit below 8 cannot hold the header and one character
        ({"code_target_tokens": 1, "code_max_tokens": 7}, r"chunking\.code_max_tokens"),
        ({"prose_target_tokens": 1, "prose_max_tokens": 7}, r"chunking\.prose_max_tokens"),
        ({"memory_max_tokens": 7}, r"chunking\.memory_max_tokens"),
    ],
)
def test_inconsistent_chunking_is_rejected(
    tmp_path: Path, chunking: dict[str, int], message: str
) -> None:
    with pytest.raises(ConfigError, match=message):
        load_settings(_write(tmp_path / "rag.yaml", {"chunking": chunking}))


def test_the_smallest_chunk_limits_are_fine(tmp_path: Path) -> None:
    limits = {"code_max_tokens": 8, "prose_max_tokens": 8, "memory_max_tokens": 8}
    chunking = {"code_target_tokens": 1, "prose_target_tokens": 1, **limits}
    loaded = load_settings(_write(tmp_path / "rag.yaml", {"chunking": chunking})).chunking
    assert (loaded.code_max_tokens, loaded.prose_max_tokens, loaded.memory_max_tokens) == (8, 8, 8)


def test_window_with_overlap_one_below_size_is_fine(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "rag.yaml", {"chunking": {"code_window_lines": 60, "code_window_overlap": 59}}
    )
    assert load_settings(path).chunking.code_window_overlap == 59


@pytest.mark.parametrize(
    ("data", "field"),
    [
        ({"mcp": {"port": 0}}, "mcp.port"),
        ({"model_server": {"port": 70000}}, "model_server.port"),
        ({"models": {"timeout_s": {"rerank": 0}}}, "models.timeout_s.rerank"),
        ({"redis": {"ttl_s": {"results": 0}}}, "redis.ttl_s.results"),
        ({"qdrant": {"upsert_batch": 0}}, "qdrant.upsert_batch"),
        ({"watch": {"interval_s": 0}}, "watch.interval_s"),
        ({"watch": {"quiet_s": -1}}, "watch.quiet_s"),
    ],
)
def test_sizes_ports_and_timeouts_are_bounded(tmp_path: Path, data: object, field: str) -> None:
    with pytest.raises(ConfigError, match=re.escape(field)):
        load_settings(_write(tmp_path / "rag.yaml", data))


def test_missing_or_broken_file(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_settings(tmp_path / "nope.yaml")
    bad = tmp_path / "bad.yaml"
    bad.write_text("retrieval: [unclosed")
    with pytest.raises(ConfigError, match="invalid YAML"):
        load_settings(bad)
    bad.write_text("- a list")
    with pytest.raises(ConfigError, match="mapping"):
        load_settings(bad)


def test_every_file_problem_is_a_config_error(tmp_path: Path) -> None:
    directory = tmp_path / "rag.yaml"
    directory.mkdir()
    with pytest.raises(ConfigError, match="is a directory"):
        load_settings(directory)
    with pytest.raises(ConfigError, match="is a directory"):
        load_sources(directory)

    latin1 = tmp_path / "latin1.yaml"
    latin1.write_bytes(b"log_level: \xff\xfe\n")
    with pytest.raises(ConfigError, match="not valid UTF-8"):
        load_settings(latin1)

    unreadable = _write(tmp_path / "locked.yaml", {})
    unreadable.chmod(0)
    try:
        if os.access(unreadable, os.R_OK):  # running as root: permissions do not apply
            pytest.skip("cannot make a file unreadable for this user")
        with pytest.raises(ConfigError, match="cannot read"):
            load_settings(unreadable)
    finally:
        unreadable.chmod(0o600)


@pytest.mark.parametrize("value", ["x", "[1, 2]", "{not json"])
def test_unparsable_section_in_env_is_a_config_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv("RAG__RETRIEVAL", value)
    with pytest.raises(ConfigError):
        load_settings(_write(tmp_path / "rag.yaml", {}))


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("on: true\n", r"on: Extra inputs"),  # YAML 1.1 would make this the key True
        ("yes: 1\n", r"yes: Extra inputs"),
        ("42: true\n", r"key 42 must be a string"),
        ("~: 1\n", r"key None must be a string"),
        ("retrieval:\n  1.5: 2\n", r"retrieval: key 1\.5 must be a string"),
        ("retrieval:\n  on: 1\n", r"retrieval\.on: Extra inputs"),
        ("log_level: 2026-02-30\n", r"log_level: Input should be"),  # impossible date
        ("log_level: 2026-02-28\n", r"log_level: Input should be"),  # real date: still a string
        ("log_level: !!timestamp 2026-02-30\n", r"could not determine a constructor"),  # no dates
    ],
)
def test_yaml_quirks_become_config_errors(tmp_path: Path, text: str, message: str) -> None:
    path = tmp_path / "rag.yaml"
    path.write_text(text)
    with pytest.raises(ConfigError, match=message):
        load_settings(path)


TAGS = [f"!!{t}" for t in (
    "bool", "int", "float", "str", "null", "timestamp", "binary", "set", "omap", "pairs", "seq",
    "map", "merge", "value", "python/name:os.system", "python/object:builtins.object",
)] + ["!custom", "!"]  # fmt: skip
VALUES = ["maybe", "yesterday", "2026-02-30", "''", "'%%%'", "[1]", "{a: 1}", "-1e999", "0x", "~"]


@pytest.mark.parametrize("tag", TAGS)
def test_any_explicit_tag_is_either_loaded_or_a_config_error(tmp_path: Path, tag: str) -> None:
    # Never a raw KeyError / AttributeError / ValueError / RecursionError from PyYAML.
    settings, sources = tmp_path / "rag.yaml", tmp_path / "sources.yaml"
    root = tmp_path / "root"
    root.mkdir()
    for value in VALUES:
        for text in (f"log_level: {tag} {value}\n", f"mcp:\n  allow_reindex: {tag} {value}\n",
                     f"{tag} {value}: 1\n"):  # fmt: skip
            settings.write_text(text)
            with contextlib.suppress(ConfigError):  # anything else fails the test
                load_settings(settings)
        sources.write_text(
            f"sources:\n  - id: x\n    kind: repo\n    path: {root}\n"
            f"    respect_gitignore: {tag} {value}\n"
        )
        with contextlib.suppress(ConfigError):
            load_sources(sources)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("mcp:\n  allow_reindex: !!bool maybe\n", "'maybe' is not a boolean"),
        ("log_level: !!timestamp yesterday\n", "could not determine a constructor"),
        ("log_level: !!timestamp 2026-02-28\n", "could not determine a constructor"),
        ("log_level: !!int abc\n", "invalid YAML value"),
        ("a: &x [*x]\n", r"a\[0\]: recursive alias"),
        ("a: &x {b: *x}\n", r"a\.b: recursive alias"),
    ],
)
def test_explicit_tags_and_recursive_aliases(tmp_path: Path, text: str, message: str) -> None:
    path = tmp_path / "rag.yaml"
    path.write_text(text)
    with pytest.raises(ConfigError, match=message):
        load_settings(path)


def test_strict_bool_tag_and_shared_aliases_still_work(tmp_path: Path) -> None:
    path = tmp_path / "rag.yaml"
    path.write_text("mcp:\n  allow_reindex: !!bool True\n")
    assert load_settings(path).mcp.allow_reindex is True
    # An anchor reused by an alias (not inside itself) is fine: the second source reuses the
    # first one's include list.
    root = tmp_path / "root"
    root.mkdir()
    sources = tmp_path / "sources.yaml"
    sources.write_text(
        "sources:\n"
        f"  - {{id: a, kind: repo, path: {root}, include: &inc ['**/*.md', '**/*.py']}}\n"
        f"  - {{id: b, kind: files, path: {root}, include: *inc}}\n"
    )
    a, b = load_sources(sources)
    assert a.include == b.include == ["**/*.md", "**/*.py"]


def test_only_true_and_false_are_yaml_booleans(tmp_path: Path) -> None:
    path = tmp_path / "rag.yaml"
    path.write_text("mcp:\n  allow_reindex: true\nretrieval:\n  merge_adjacent: false\n")
    s = load_settings(path)
    assert (s.mcp.allow_reindex, s.retrieval.merge_adjacent) == (True, False)
    # "off" now reaches pydantic as a string, which still reads it as False.
    path.write_text("retrieval:\n  merge_adjacent: off\n")
    assert load_settings(path).retrieval.merge_adjacent is False


def test_date_like_source_path_is_a_config_error(tmp_path: Path) -> None:
    path = tmp_path / "sources.yaml"
    path.write_text("sources:\n  - id: x\n    kind: repo\n    path: 2026-02-30\n")
    with pytest.raises(ConfigError, match=r"sources\[0\].*'2026-02-30' must be absolute"):
        load_sources(path)
    path.write_text("sources:\n  - id: x\n    kind: repo\n    path: /tmp\n    42: 1\n")
    with pytest.raises(ConfigError, match=r"sources\[0\]: key 42 must be a string"):
        load_sources(path)


def test_relative_data_dir_resolves_to_the_main_checkout(tmp_path: Path) -> None:
    s = load_settings(_write(tmp_path / "rag.yaml", {"data_dir": "data"}))
    assert s.data_dir == project_root() / "data"
    absolute = tmp_path / "elsewhere"
    assert (
        load_settings(_write(tmp_path / "rag.yaml", {"data_dir": str(absolute)})).data_dir
        == absolute
    )


def test_project_root_of_a_worktree_is_the_main_checkout(tmp_path: Path) -> None:
    main = tmp_path / "main"
    gitdir = main / ".git" / "worktrees" / "w1"
    gitdir.mkdir(parents=True)
    (gitdir / "commondir").write_text("../..\n")
    worktree = main / ".worktrees" / "w1"
    worktree.mkdir(parents=True)
    (worktree / ".git").write_text(f"gitdir: {gitdir}\n")
    assert project_root(worktree) == main.resolve()
    assert project_root(main) == main
    plain = tmp_path / "not-a-repo"
    plain.mkdir()
    assert project_root(plain) == plain


def test_mcp_token_only_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    assert mcp_token() is None
    monkeypatch.setenv("RAG_MCP_TOKEN", "s3cret")
    token = mcp_token()
    assert token is not None
    assert token.get_secret_value() == "s3cret"
    assert "s3cret" not in repr(token)


# --- sources.yaml -----------------------------------------------------------------------


def _source(tmp_path: Path, **over: object) -> dict[str, object]:
    root = tmp_path / "src-root"
    root.mkdir(exist_ok=True)
    return {"id": "rag-system", "kind": "repo", "path": str(root), **over}


def test_valid_sources_and_kind_dependent_defaults(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "sources.yaml",
        {"sources": [_source(tmp_path), _source(tmp_path, id="docs", kind="files"),
                     _source(tmp_path, id="mem", kind="memory", respect_gitignore=True)]},
    )  # fmt: skip
    repo, files, mem = load_sources(path)
    assert (repo.respect_gitignore, files.respect_gitignore, mem.respect_gitignore) == (
        True, False, True
    )  # fmt: skip
    assert repo.include == ["**/*"]
    assert repo.exclude == []
    assert repo.max_file_bytes == 2_000_000
    assert (repo.api.write, repo.api.delete) == (False, "confirm")  # ADR-014


def test_only_files_sources_can_be_written_through_the_api(tmp_path: Path) -> None:
    ok = {"sources": [_source(tmp_path, id="docs", kind="files", api={"write": True})]}
    (docs,) = load_sources(_write(tmp_path / "ok.yaml", ok))
    assert (docs.api.write, docs.api.delete) == (True, "confirm")
    for kind in ("repo", "memory"):
        bad = {"sources": [_source(tmp_path, kind=kind, api={"write": True})]}
        with pytest.raises(ConfigError, match=f"api.write is only for kind: files, not {kind}"):
            load_sources(_write(tmp_path / f"{kind}.yaml", bad))


def test_rag_sources_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = _write(tmp_path / "s.yaml", {"sources": [_source(tmp_path, id="only")]})
    monkeypatch.setenv("RAG_SOURCES", str(path))
    assert [s.id for s in load_sources()] == ["only"]


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"id": "Bad_Id"}, r"sources\[0\].*id 'Bad_Id' must match"),
        ({"id": "-x"}, r"must match"),
        ({"path": "relative/dir"}, r"sources\[0\].*must be absolute"),
        ({"path": "/definitely/not/here"}, r"sources\[0\].*does not exist"),
        ({"kind": "web"}, r"sources\[0\]\.kind"),
        ({"max_file_bytes": 0}, r"sources\[0\]\.max_file_bytes"),
        ({"includes": ["*"]}, r"sources\[0\]\.includes"),
        ({"api": {"delete": "sometimes"}}, r"sources\[0\]\.api\.delete"),
        ({"api": {"read": True}}, r"sources\[0\]\.api\.read"),
    ],
)
def test_each_source_error_names_the_field(
    tmp_path: Path, override: dict[str, object], message: str
) -> None:
    path = _write(tmp_path / "sources.yaml", {"sources": [_source(tmp_path, **override)]})
    with pytest.raises(ConfigError, match=message):
        load_sources(path)


def test_duplicate_source_ids(tmp_path: Path) -> None:
    path = _write(tmp_path / "sources.yaml", {"sources": [_source(tmp_path), _source(tmp_path)]})
    with pytest.raises(ConfigError, match="duplicate source id 'rag-system'"):
        load_sources(path)


def test_empty_sources(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="sources"):
        load_sources(_write(tmp_path / "sources.yaml", {"sources": []}))


def test_repo_sources_yaml() -> None:
    path = CHECKOUT / "config" / "sources.yaml"
    raw = yaml.safe_load(path.read_text())["sources"]
    if not all(Path(s["path"]).is_dir() for s in raw):
        pytest.skip("source paths of this machine are not present")
    sources = {s.id: s for s in load_sources(path)}
    assert set(sources) == {"rag-system", "agent-memory"}
    assert sources["rag-system"].kind == "repo"
    assert ".worktrees/**" in sources["rag-system"].exclude
    assert sources["agent-memory"].kind == "memory"


# --- the REST API token (ADR-014) ---------------------------------------------------------


@pytest.fixture
def token_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "rag" / "api_token"
    monkeypatch.setenv("RAG_API_TOKEN_FILE", str(path))
    return path


def test_no_api_token_anywhere_is_none(token_file: Path) -> None:
    assert api_token() is None
    token_file.parent.mkdir()
    token_file.write_text("\n")
    token_file.chmod(0o600)
    assert api_token() is None


def test_the_api_token_comes_from_the_environment_first(
    token_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    token_file.parent.mkdir()
    token_file.write_text("from-the-file-0123456789\n")
    token_file.chmod(0o600)
    token = api_token()
    assert token is not None and token.get_secret_value() == "from-the-file-0123456789"
    monkeypatch.setenv("RAG_API_TOKEN", "from-the-environment-0123")
    token = api_token()
    assert token is not None and token.get_secret_value() == "from-the-environment-0123"
    assert "from-the" not in repr(token)  # never shown in logs or tracebacks


def test_a_token_file_others_can_read_is_refused(token_file: Path) -> None:
    token_file.parent.mkdir()
    token_file.write_text("from-the-file-0123456789\n")
    token_file.chmod(0o640)
    with pytest.raises(ConfigError, match=r"can be read by others; run `chmod 600"):
        api_token()


def test_a_short_api_token_is_refused(token_file: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_API_TOKEN", "short")
    with pytest.raises(ConfigError, match="RAG_API_TOKEN is shorter than 16 characters"):
        api_token()


def test_an_unreadable_token_file_is_a_config_error(token_file: Path) -> None:
    token_file.mkdir(parents=True)  # a directory where the file should be
    with pytest.raises(ConfigError, match="cannot read the API token file"):
        api_token()


def test_callback_hosts_are_compared_without_case(tmp_path: Path) -> None:
    path = tmp_path / "rag.yaml"
    path.write_text("api:\n  callbacks:\n    allow: [' N8N.local ', '::1']\n")
    assert load_settings(path).api.callbacks.allow == ["n8n.local", "::1"]


def test_an_empty_callback_host_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "rag.yaml"
    path.write_text("api:\n  callbacks:\n    allow: ['localhost', ' ']\n")
    with pytest.raises(ConfigError, match=r"api\.callbacks\.allow"):
        load_settings(path)
