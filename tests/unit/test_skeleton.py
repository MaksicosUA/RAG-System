import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from rag.cli import app

COMMANDS = ["ingest", "search", "status", "eval", "serve", "models"]
IMPLEMENTED = {"models"}  # T-111; the others are still stubs

runner = CliRunner()


def test_import_does_not_pull_torch() -> None:
    # A fresh interpreter, so modules imported by other tests do not leak in.
    code = (
        "import sys, rag, rag.cli, rag.providers, rag.model_server.serve; "
        "sys.exit(1 if 'torch' in sys.modules else 0)"
    )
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


MAKEFILE_CALLS = [argv for argv in _makefile_rag_calls() if argv[0] not in IMPLEMENTED]


def test_makefile_calls_cover_eval_with_arguments() -> None:
    assert ["eval", "--dataset", "eval/datasets/rag_system.jsonl"] in MAKEFILE_CALLS


# Valid calls per TS§12: they must pass option parsing and reach the stub (exit 1).
VALID_CALLS = [
    ["ingest"],
    ["ingest", "--source", "a", "--source", "b", "--path", "src", "--full", "--dry-run"],
    ["ingest", "--rebuild"],
    ["search", "q"],
    [
        "search", "getUserById", "--top-k", "5", "--mode", "bm25", "--no-rerank",
        "--doc-type", "code", "--doc-type", "pdf", "--source", "a", "--language", "python",
        "--path-prefix", "src/rag", "--json", "--no-cache",
    ],
    ["status"],
    ["eval", "--dataset", "d.jsonl"],
    ["eval", "--dataset", "d.jsonl", "--modes", "bm25,hybrid", "--k", "5", "--out", "r"],
    ["serve"],
    ["serve", "--allow-remote"],
]  # fmt: skip

# Invalid calls: option parsing must reject them (exit 2) before the stub runs.
INVALID_CALLS = [
    ["ingest", "--sorce", "a"],
    ["ingest", "--full", "--rebuild"],
    ["search"],
    ["search", "q", "--mode", "fuzzy"],
    ["search", "q", "--top-k", "0"],
    ["status", "--verbose"],
    ["eval"],
    ["eval", "--datset", "d.jsonl"],
    ["eval", "--dataset", "d.jsonl", "--k", "zero"],
    ["serve", "--port", "1"],
    ["models", "extra"],
]


@pytest.mark.parametrize("argv", VALID_CALLS + MAKEFILE_CALLS, ids=" ".join)
def test_valid_calls_reach_the_stub(argv: list[str]) -> None:
    result = runner.invoke(app, argv)
    assert result.exit_code == 1, result.output
    assert "not implemented" in result.output


@pytest.mark.parametrize("argv", INVALID_CALLS, ids=" ".join)
def test_invalid_calls_fail_with_usage_error(argv: list[str]) -> None:
    result = runner.invoke(app, argv)
    assert result.exit_code == 2, result.output
    assert "not implemented" not in result.output


def test_every_stub_command_has_a_valid_call() -> None:
    assert {argv[0] for argv in VALID_CALLS} == set(COMMANDS) - IMPLEMENTED
