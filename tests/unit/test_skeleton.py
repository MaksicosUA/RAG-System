import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from rag.cli import app

COMMANDS = ["ingest", "search", "status", "eval", "serve", "models"]

runner = CliRunner()


def test_import_does_not_pull_torch() -> None:
    # A fresh interpreter, so modules imported by other tests do not leak in.
    code = "import sys, rag, rag.cli; sys.exit(1 if 'torch' in sys.modules else 0)"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr or "torch was imported"


def test_help_lists_all_commands() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for command in COMMANDS:
        assert command in result.output


def _makefile_rag_calls() -> list[list[str]]:
    """Return the argv of every `rag …` invocation in the Makefile."""
    makefile = Path(__file__).parents[2] / "Makefile"
    calls = []
    for line in makefile.read_text().splitlines():
        match = re.search(r"\brun rag (.+)$", line)
        if match:
            calls.append(shlex.split(match.group(1)))
    return calls


MAKEFILE_CALLS = _makefile_rag_calls()


def test_makefile_calls_cover_eval_with_arguments() -> None:
    assert ["eval", "--dataset", "eval/datasets/rag_system.jsonl"] in MAKEFILE_CALLS


@pytest.mark.parametrize("command", COMMANDS)
def test_stub_commands_fail_loudly(command: str) -> None:
    result = runner.invoke(app, [command])
    assert result.exit_code == 1
    assert "not implemented" in result.output


@pytest.mark.parametrize("argv", MAKEFILE_CALLS, ids=" ".join)
def test_makefile_calls_reach_the_stub(argv: list[str]) -> None:
    # Option parsing must not reject the arguments the Makefile passes (exit code 2).
    result = runner.invoke(app, argv)
    assert result.exit_code == 1, result.output
    assert "not implemented" in result.output
