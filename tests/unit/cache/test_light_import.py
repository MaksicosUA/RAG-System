"""`rag.cache` is imported by the MCP server, which must not load torch (TS§1, T-115)."""

import subprocess
import sys

PROBE = """
import sys
import rag.cache
models = ("torch", "transformers", "sentence_transformers")
heavy = [m for m in sys.modules if m.split(".")[0] in models]
sys.exit(f"loaded: {heavy}" if heavy else 0)
"""


def test_the_cache_does_not_load_model_libraries() -> None:
    result = subprocess.run([sys.executable, "-c", PROBE], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
