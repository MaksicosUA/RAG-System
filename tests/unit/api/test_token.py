"""The API token file and `rag api-token` (ADR-014)."""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from rag.api.token import ensure_token
from rag.cli import app


def test_a_token_is_created_once_and_kept(tmp_path: Path) -> None:
    path = tmp_path / "conf" / "rag" / "api_token"
    token, new = ensure_token(path)
    assert new and len(token) >= 40
    assert path.read_text() == token + "\n"
    assert path.stat().st_mode & 0o777 == 0o600
    assert path.parent.stat().st_mode & 0o777 == 0o700
    assert ensure_token(path) == (token, False)


def test_rotate_replaces_it(tmp_path: Path) -> None:
    path = tmp_path / "api_token"
    first, _ = ensure_token(path)
    second, new = ensure_token(path, rotate=True)
    assert new and second != first and path.read_text().strip() == second
    assert [p.name for p in tmp_path.iterdir()] == ["api_token"]  # no temporary file left


def test_a_file_made_by_hand_is_kept_but_made_private(tmp_path: Path) -> None:
    path = tmp_path / "api_token"
    path.write_text("my-own-token-0123456789\n")
    path.chmod(0o644)
    assert ensure_token(path) == ("my-own-token-0123456789", False)
    assert path.stat().st_mode & 0o777 == 0o600


def test_an_empty_file_gets_a_token(tmp_path: Path) -> None:
    path = tmp_path / "api_token"
    path.write_text("\n")
    token, new = ensure_token(path)
    assert new and path.read_text().strip() == token


def test_the_command_prints_the_token(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "api_token"
    monkeypatch.setenv("RAG_API_TOKEN_FILE", str(path))
    monkeypatch.delenv("RAG_API_TOKEN", raising=False)
    first = CliRunner().invoke(app, ["api-token"])
    assert first.exit_code == 0, first.output
    token = path.read_text().strip()
    assert first.stdout.strip() == token
    assert f"new token, stored in {path}" in first.stderr
    again = CliRunner().invoke(app, ["api-token"])
    assert again.stdout.strip() == token and "new token" not in again.stderr
    rotated = CliRunner().invoke(app, ["api-token", "--rotate"])
    assert rotated.stdout.strip() != token


def test_the_command_warns_that_the_variable_wins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RAG_API_TOKEN_FILE", str(tmp_path / "api_token"))
    monkeypatch.setenv("RAG_API_TOKEN", "from-the-environment-0123")
    result = CliRunner().invoke(app, ["api-token"])
    assert "RAG_API_TOKEN is set and wins" in result.stderr
