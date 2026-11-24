"""`rag.core` must stay light: no torch or model libraries (TS§1, AGENTS.md)."""

import subprocess
import sys
import textwrap

CORE_MODULES = ["api", "config", "errors", "fakes", "ids", "protocols", "types"]
HEAVY = ["torch", "transformers", "sentence_transformers"]

# Records every attempt to import a heavy package, even one guarded by try/except ImportError,
# so the check is meaningful on machines where torch is not installed at all.
PROBE = textwrap.dedent(
    f"""
    import sys
    attempts = []

    class Watch:
        def find_spec(self, name, path=None, target=None):
            if name.split(".")[0] in {HEAVY!r}:
                attempts.append(name)
            return None

    sys.meta_path.insert(0, Watch())
    for module in {CORE_MODULES!r}:
        __import__("rag.core." + module)
    loaded = [m for m in sys.modules if m.split(".")[0] in {HEAVY!r}]
    if attempts or loaded:
        print("attempted:", attempts, "loaded:", loaded)
        sys.exit(1)
    """
)


def test_core_never_imports_model_libraries() -> None:
    result = subprocess.run([sys.executable, "-c", PROBE], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


def test_the_probe_catches_a_heavy_import() -> None:
    # Guard against a probe that silently passes: an attempted `import torch` must be caught.
    probe = PROBE.replace(
        "for module in", "try:\n    import torch\nexcept ImportError:\n    pass\nfor module in"
    )
    result = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True)
    assert result.returncode == 1
    assert "torch" in result.stdout
