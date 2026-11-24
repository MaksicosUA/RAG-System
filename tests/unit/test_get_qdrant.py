"""scripts/get-qdrant.sh version check, without network: a fake `qdrant` in a temp tools dir
and a `curl` stub that fails instead of downloading."""

import os
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[2] / "scripts" / "get-qdrant.sh"
PINNED = "1.20.2"


def _run(tmp_path: Path, installed: str | None) -> subprocess.CompletedProcess[str]:
    tools = tmp_path / "tools"
    tools.mkdir()
    if installed is not None:
        fake = tools / "qdrant"
        fake.write_text(f'#!/usr/bin/env bash\necho "qdrant {installed}"\n')
        fake.chmod(0o755)
    stubs = tmp_path / "bin"
    stubs.mkdir()
    curl = stubs / "curl"
    curl.write_text('#!/usr/bin/env bash\necho "curl stub: no network in tests" >&2\nexit 22\n')
    curl.chmod(0o755)
    env = {**os.environ, "RAG_TOOLS_DIR": str(tools), "PATH": f"{stubs}:{os.environ['PATH']}"}
    return subprocess.run([str(SCRIPT)], env=env, capture_output=True, text=True, timeout=30)


def test_pinned_version_is_accepted(tmp_path: Path) -> None:
    result = _run(tmp_path, PINNED)
    assert result.returncode == 0
    assert "already installed" in result.stdout


@pytest.mark.parametrize("other", ["1.20.20", "1.20.21", "1.20", "11.20.2", "1.20.2-rc1"])
def test_other_versions_trigger_reinstall(tmp_path: Path, other: str) -> None:
    result = _run(tmp_path, other)
    assert "already installed" not in result.stdout
    assert "downloading" in result.stdout
    assert result.returncode != 0  # the curl stub fails the download


def test_missing_binary_triggers_install(tmp_path: Path) -> None:
    result = _run(tmp_path, None)
    assert "downloading" in result.stdout
    assert result.returncode != 0
