"""Code chunking (TS§5.3). Fixtures `make_doc`, `grammars`, `check_chunks`: conftest.py."""

import itertools
import logging
from collections.abc import Callable
from pathlib import Path

import pytest

from rag.core.config import MIN_CHUNK_TOKENS, ChunkingConfig
from rag.core.errors import ConfigError
from rag.core.fakes import WhitespaceTokenCounter
from rag.core.protocols import TokenCounter
from rag.core.types import Document
from rag.ingest.chunkers import TREE_SITTER_LANGUAGES, Chunker, Grammars
from rag.ingest.loaders.code import language_of

MakeDoc = Callable[..., Document]
CheckChunks = Callable[..., None]
CODE = Path(__file__).parents[2] / "fixtures" / "code"
TOKENS = WhitespaceTokenCounter()
# No merging and a limit below every class, so classes are cut into their methods.
SPLIT = ChunkingConfig(code_target_tokens=1, code_max_tokens=22)


def _chunk(make_doc: MakeDoc, grammars: Grammars | None, path: Path, config: ChunkingConfig):
    doc = make_doc(path.read_text(), "code", language=language_of(path), path=f"src/{path.name}")
    return doc, Chunker(config, TOKENS, grammars).chunk(doc)


def test_every_grammar_of_ts_5_3_has_a_fixture() -> None:
    languages = {language_of(p) for p in CODE.iterdir()}
    assert languages == set(TREE_SITTER_LANGUAGES)


# (fixture, symbol, first line, last line, how the chunk starts)
BOUNDARIES = [
    ("sample.py", "Greeter", 8, 8, "class Greeter:"),
    ("sample.py", "Greeter.greet", 14, 15, "    def greet(self)"),
    ("sample.py", "Greeter.shout", 17, 20, "    # Louder than greet."),  # comment + decorator
    ("sample.py", "main", 23, 24, "def main()"),
    ("sample.js", "Greeter.greet", 11, 13, "  greet() {"),
    ("sample.js", "Greeter.shout", 15, 18, "  /** Louder than greet. */"),
    ("sample.js", "double", 25, 25, "const double = (x) =>"),
    ("sample.ts", "Greeter.greet", 11, 13, "  greet(): string {"),
    ("sample.ts", "Greeter.shout", 15, 18, "  /** Louder than greet. */"),
    ("sample.ts", "Named", 4, 6, "export interface Named {"),
    ("sample.tsx", "Greeter.greet", 7, 9, "  greet(): string {"),
    ("sample.tsx", "Greeter.render", 11, 13, "  render() {"),
    ("sample.go", "Greeter.Greet", 14, 17, "// Greet returns the greeting."),  # receiver type
    ("sample.go", "Greeter.Shout", 19, 21, "func (g Greeter) Shout()"),
    ("sample.go", "Greeter", 9, 12, "// Greeter says hello to one person."),
    ("sample.rs", "Greeter.new", 10, 12, "    pub fn new("),
    ("sample.rs", "Greeter.greet", 14, 16, "    pub fn greet("),
    ("sample.rs", "main", 25, 27, "fn main()"),
    ("sample.java", "Greeter.greet", 13, 15, "    public String greet()"),
    ("sample.java", "Greeter.shout", 17, 20, "    /** Louder than greet. */"),
    ("sample.java", "Greeter.Greeter", 9, 11, "    public Greeter(String name)"),
    ("sample.c", "greeter_init", 9, 11, "static void greeter_init("),
    ("sample.c", "greeter_greet", 13, 15, "int greeter_greet("),
    ("sample.c", "greeter", 5, 7, "struct greeter {"),
    ("sample.c", None, 3, 3, "#include <string.h>"),  # the include before ends at column 0
    ("sample.cpp", "Greeter.greet", 10, 12, "  std::string greet() const {"),  # in a namespace
    ("sample.cpp", "Greeter.shout", 20, 22, "std::string Greeter::shout("),  # out of the class
    ("sample.cpp", "main", 26, 28, "int main()"),
    ("sample.sh", "greet", 7, 10, "greet() {"),
    ("sample.sh", "shout", 12, 14, "function shout {"),
]


@pytest.mark.parametrize(("name", "symbol", "first", "last", "begins"), BOUNDARIES)
def test_boundaries_and_symbol(
    make_doc: MakeDoc,
    grammars: Grammars,
    name: str,
    symbol: str | None,
    first: int,
    last: int,
    begins: str,
) -> None:
    _, chunks = _chunk(make_doc, grammars, CODE / name, SPLIT)
    found = [c for c in chunks if c.start_line == first]
    assert len(found) == 1, [(c.symbol, c.start_line, c.end_line) for c in chunks]
    chunk = found[0]
    assert (chunk.symbol, chunk.end_line) == (symbol, last)
    assert chunk.text.startswith(begins)
    if symbol is not None:
        assert chunk.embed_text.startswith(f"File: src/{name}\nSymbol: {symbol}\n\n")


CONFIGS = [
    SPLIT,
    ChunkingConfig(code_target_tokens=40, code_max_tokens=60),
    ChunkingConfig(),  # the defaults: most fixtures become one chunk
    ChunkingConfig(code_target_tokens=3, code_max_tokens=9),  # rows are cut into parts
]


@pytest.mark.parametrize("config", CONFIGS, ids=["split", "medium", "default", "tiny"])
@pytest.mark.parametrize("path", sorted(CODE.iterdir()), ids=lambda p: p.name)
def test_tree_sitter_invariants_on_every_fixture(
    make_doc: MakeDoc,
    grammars: Grammars,
    check_chunks: CheckChunks,
    path: Path,
    config: ChunkingConfig,
) -> None:
    doc, chunks = _chunk(make_doc, grammars, path, config)
    check_chunks(doc, chunks, config.code_max_tokens, once=True)
    assert chunks
    assert chunks == Chunker(config, TOKENS, grammars).chunk(doc)  # deterministic


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        # imports and constants merge; the class (37 tokens) is over the target but within
        # the limit, so it stays one unit; `main` would push the class over the target.
        ("sample.py", [(1, 5, None), (8, 20, "Greeter"), (23, 24, "main")]),
        # `main` and `double` merge: the first definition names the chunk, (+1) the rest.
        ("sample.js", [(1, 4, None), (6, 19, "Greeter"), (21, 25, "main (+1)")]),
    ],
)
def test_neighbours_merge_while_within_the_target(
    make_doc: MakeDoc, grammars: Grammars, name: str, expected: list[tuple[int, int, str | None]]
) -> None:
    config = ChunkingConfig(code_target_tokens=30, code_max_tokens=60)
    _, chunks = _chunk(make_doc, grammars, CODE / name, config)
    assert [(c.start_line, c.end_line, c.symbol) for c in chunks] == expected


def test_a_chunk_inside_a_split_definition_gets_its_name(
    make_doc: MakeDoc, grammars: Grammars
) -> None:
    _, chunks = _chunk(make_doc, grammars, CODE / "sample.py", SPLIT)
    docstring = next(c for c in chunks if c.start_line == 9)
    assert docstring.text.strip() == '"""Says hello to one person."""'
    assert docstring.symbol == "Greeter"


def test_a_long_definition_without_children_is_cut_by_rows(
    make_doc: MakeDoc, grammars: Grammars, check_chunks: CheckChunks
) -> None:
    body = "\n".join(f"    x{i} = {i} + {i} + {i}" for i in range(40))
    text = f"def build():\n{body}\n    return x0\n"
    doc = make_doc(text, "code", language="python", path="a.py")
    config = ChunkingConfig(code_target_tokens=20, code_max_tokens=40)
    chunks = Chunker(config, TOKENS, grammars).chunk(doc)
    check_chunks(doc, chunks, config.code_max_tokens, once=True)
    assert len(chunks) > 1
    assert {c.symbol for c in chunks} == {"build"}


def test_a_minified_row_is_cut_into_parts(
    make_doc: MakeDoc, grammars: Grammars, check_chunks: CheckChunks
) -> None:
    row = "var data = [" + ", ".join(str(i) for i in range(500)) + "];"
    doc = make_doc(f"// data\n{row}\n", "code", language="javascript", path="d.js")
    config = ChunkingConfig(code_target_tokens=50, code_max_tokens=100)
    chunks = Chunker(config, TOKENS, grammars).chunk(doc)
    check_chunks(doc, chunks, config.code_max_tokens, once=True)
    parts = [c for c in chunks if c.start_line == c.end_line == 2]
    assert len(parts) > 1
    assert all(c.text in row for c in parts)


@pytest.mark.parametrize(
    ("name", "text"),
    [
        ("config.yaml", "".join(f"key{i}: value {i}\n" for i in range(150))),
        ("Makefile", "".join(f"t{i}:\n\techo {i}\n" for i in range(80))),
        ("App.kt", "".join(f"fun f{i}() = {i}\n" for i in range(130))),
    ],
)
def test_other_languages_and_configs_use_the_line_window(
    make_doc: MakeDoc, grammars: Grammars, check_chunks: CheckChunks, name: str, text: str
) -> None:
    config = ChunkingConfig()
    doc = make_doc(text, "code", language=language_of(Path(name)), path=name)
    chunks = Chunker(config, TOKENS, grammars).chunk(doc)
    check_chunks(doc, chunks, config.code_max_tokens)
    first, second = chunks[0], chunks[1]
    assert first.end_line - first.start_line + 1 == config.code_window_lines
    assert second.start_line == first.end_line - config.code_window_overlap + 1
    assert all(c.symbol is None for c in chunks)
    assert chunks[-1].end_line == len(text.rstrip("\n").split("\n"))


def test_the_window_shrinks_to_fit_the_limit(make_doc: MakeDoc, check_chunks: CheckChunks) -> None:
    text = "".join(f"line {i} has six words here\n" for i in range(100))
    doc = make_doc(text, "code", language="toml", path="a.toml")
    config = ChunkingConfig(
        code_target_tokens=50, code_max_tokens=100, code_window_lines=60, code_window_overlap=10
    )
    chunks = Chunker(config, TOKENS).chunk(doc)
    check_chunks(doc, chunks, config.code_max_tokens)
    assert all(c.end_line - c.start_line + 1 < 60 for c in chunks)


def test_without_a_grammar_code_falls_back_to_the_window(
    make_doc: MakeDoc, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # An empty cache: the grammar is missing, nothing is downloaded, a warning is logged.
    text = "".join(f"def f{i}():\n    return {i}\n\n" for i in range(40))
    doc = make_doc(text, "code", language="python", path="a.py")
    with caplog.at_level(logging.WARNING):
        chunks = Chunker(ChunkingConfig(), TOKENS, Grammars(tmp_path / "none")).chunk(doc)
    assert "make tools" in caplog.text
    assert chunks[0].end_line - chunks[0].start_line + 1 <= ChunkingConfig().code_window_lines
    assert all(c.symbol is None for c in chunks)


def test_empty_and_blank_documents_have_no_chunks(make_doc: MakeDoc, grammars: Grammars) -> None:
    chunker = Chunker(ChunkingConfig(), TOKENS, grammars)
    for text in ("", "\n\n   \n"):
        for language in ("python", "yaml"):
            assert chunker.chunk(make_doc(text, "code", language=language, path="a")) == []


def test_a_split_class_header_names_the_chunk_it_merges_into(
    make_doc: MakeDoc, grammars: Grammars
) -> None:
    # The class is cut (over 25 tokens); its header row merges with the module preamble and
    # is the first definition there (18 tokens with the header "File: sample.py / Symbol:
    # Greeter"), the docstring merges with __init__ (first definition, 18 as well).
    config = ChunkingConfig(code_target_tokens=18, code_max_tokens=25)
    _, chunks = _chunk(make_doc, grammars, CODE / "sample.py", config)
    assert [(c.start_line, c.end_line, c.symbol) for c in chunks][:2] == [
        (1, 8, "Greeter"),
        (9, 12, "Greeter.__init__"),
    ]


def test_a_comment_after_a_blank_row_is_not_attached(make_doc: MakeDoc, grammars: Grammars) -> None:
    # Rust doc comments end on the next row (the node includes the newline).
    text = "/// note\n\nfn a() {\n    let x = 1;\n}\n\n/// b doc\nfn b() {}\n"
    doc = make_doc(text, "code", language="rust", path="a.rs")
    chunks = Chunker(ChunkingConfig(code_target_tokens=1), TOKENS, grammars).chunk(doc)
    assert [(c.start_line, c.end_line, c.symbol) for c in chunks] == [
        (1, 1, None),
        (3, 5, "a"),
        (7, 8, "b"),  # right above: attached
    ]


@pytest.mark.parametrize(
    ("language", "text", "expected"),
    [
        (
            "c",
            "#ifndef G_H\n#define G_H\n\nint f(void) {\n  return 1;\n}\n\n"
            "int g(void) {\n  return 2;\n}\n\n#endif\n",
            [(1, 1, None), (2, 2, None), (4, 6, "f"), (8, 10, "g"), (12, 12, None)],
        ),
        (
            "cpp",
            (CODE / "sample.cpp").read_text(),
            [(1, 2, None), (4, 4, None), (6, 18, "Greeter"), (20, 22, "Greeter.shout"),
             (24, 24, None), (26, 28, "main")],
        ),
    ],
)  # fmt: skip
def test_namespaces_and_include_guards_are_looked_through(
    make_doc: MakeDoc,
    grammars: Grammars,
    language: str,
    text: str,
    expected: list[tuple[int, int, str | None]],
) -> None:
    # No merging and a high limit: every top-level unit is a chunk. The container itself
    # (a namespace, #ifndef) is not a unit, its members are.
    doc = make_doc(text, "code", language=language, path=f"a.{language}")
    chunks = Chunker(ChunkingConfig(code_target_tokens=1), TOKENS, grammars).chunk(doc)
    assert [(c.start_line, c.end_line, c.symbol) for c in chunks] == expected


def test_rows_are_packed_greedily_up_to_the_limit(make_doc: MakeDoc, grammars: Grammars) -> None:
    # A block comment has no children: it is cut by rows, each range as full as the limit.
    body = "\n".join(f" * line {i} of the long comment" for i in range(40))
    doc = make_doc(f"/*\n{body}\n */\nint x;\n", "code", language="c", path="a.c")
    config = ChunkingConfig(code_target_tokens=1, code_max_tokens=40)
    chunks = Chunker(config, TOKENS, grammars).chunk(doc)
    rows = doc.text.split("\n")
    comment = [c for c in chunks if c.end_line <= 42]
    assert len(comment) > 3
    for chunk, nxt in itertools.pairwise(comment):
        # One more row would not have fitted: the chunk is as full as the limit allows.
        grown = chunk.embed_text + "\n" + rows[nxt.start_line - 1]
        assert TOKENS.count(grown) > config.code_max_tokens


class _CharCounter:
    """One token per 3 characters, cuts anywhere: rows without spaces get cut mid-word."""

    def count(self, text: str) -> int:
        return -(-len(text.strip()) // 3)

    def truncate(self, text: str, max_tokens: int) -> str:
        if max_tokens <= 0:
            return ""
        return text if self.count(text) <= max_tokens else text[: 3 * max_tokens].rstrip()


def test_a_row_without_spaces_is_cut_exactly(
    make_doc: MakeDoc, grammars: Grammars, check_chunks: CheckChunks
) -> None:
    row = "".join(chr(ord("a") + i % 26) for i in range(2000))
    doc = make_doc(f"x = 1\n{row}\n", "code", language="yaml", path="a.yaml")
    counter = _CharCounter()
    config = ChunkingConfig(code_target_tokens=20, code_max_tokens=50)
    chunks = Chunker(config, counter, grammars).chunk(doc)
    check_chunks(doc, chunks, config.code_max_tokens, counter)
    parts = [c.text for c in chunks if c.start_line == c.end_line == 2]
    assert "".join(parts) == row


# --- sizes are exact counts; long headers ----------------------------------------------


def test_units_merge_by_the_exact_count_not_the_row_estimate(
    make_doc: MakeDoc, grammars: Grammars, check_chunks: CheckChunks, newline_runs: TokenCounter
) -> None:
    # The blank rows cost 10 by rows and 1 in the joined text: merged, the chunk is exactly 16
    # (9 + header "File: a.py / Symbol: a (+1)" 7), the row estimate 20 + header.
    doc = make_doc("def a():\n    pass" + "\n" * 11 + "def b():\n    pass\n", "code",
                   language="python", path="a.py")  # fmt: skip
    config = ChunkingConfig(code_target_tokens=16, code_max_tokens=40)
    chunks = Chunker(config, newline_runs, grammars).chunk(doc)
    check_chunks(doc, chunks, 40, newline_runs, once=True)
    assert [(c.symbol, c.token_count) for c in chunks] == [("a (+1)", 16)]


def test_a_unit_that_fits_exactly_is_not_cut(
    make_doc: MakeDoc, grammars: Grammars, check_chunks: CheckChunks, newline_runs: TokenCounter
) -> None:
    # 15 exactly (header 6), 21 by the row estimate: over the limit of 18 only by the estimate.
    doc = make_doc("def f():\n    a = 1" + "\n" * 6 + "    return a\n", "code",
                   language="python", path="a.py")  # fmt: skip
    config = ChunkingConfig(code_target_tokens=1, code_max_tokens=18)
    chunks = Chunker(config, newline_runs, grammars).chunk(doc)
    check_chunks(doc, chunks, 18, newline_runs, once=True)
    assert [(c.start_line, c.end_line, c.symbol, c.token_count) for c in chunks] == [
        (1, 8, "f", 15)
    ]


LONG_PATH = (
    "src/platform/observability/connectors/telemetry/trace_context_propagation/"
    "normalize_incoming_request_headers.py"
)


def test_a_long_header_is_shortened_to_half_of_the_limit(
    make_doc: MakeDoc, grammars: Grammars, check_chunks: CheckChunks
) -> None:
    # Review of T-102: a header over the limit made every part of every row over it too.
    counter = _CharCounter()
    text = "def normalize_headers(request):\n    return request.headers\n"
    doc = make_doc(text, "code", language="python", path=LONG_PATH)
    config = ChunkingConfig(code_target_tokens=16, code_max_tokens=60)
    chunks = Chunker(config, counter, grammars).chunk(doc)
    check_chunks(doc, chunks, 60, counter, once=True)
    # Half of the limit is 30 tokens (90 characters): the path keeps only the file name,
    # then the Symbol line still fits; the chunk keeps its full path and symbol.
    (chunk,) = chunks
    assert (
        chunk.embed_text
        == (
            "File: .../normalize_incoming_request_headers.py\nSymbol: normalize_headers\n\n" + text
        ).rstrip()
    )
    assert (chunk.symbol, chunk.token_count) == ("normalize_headers", 45)
    small = Chunker(ChunkingConfig(code_target_tokens=8, code_max_tokens=40), counter, grammars)
    assert {c.embed_text.split("\n\n")[0] for c in small.chunk(doc)} == {
        "File: .../normalize_incoming_request_headers.py"
    }
    # Below the file name itself the header is cut by tokens (half of 20 is 30 characters).
    tiny = Chunker(ChunkingConfig(code_target_tokens=8, code_max_tokens=20), counter, grammars)
    chunks = tiny.chunk(doc)
    check_chunks(doc, chunks, 20, counter, once=True)
    assert {c.embed_text.split("\n\n")[0] for c in chunks} == {"File: .../normalize_incoming_r"}


@pytest.mark.parametrize("limit", [8, 9, 12, 16, 24, 40, 64])
@pytest.mark.parametrize("counter", [TOKENS, _CharCounter()], ids=["words", "chars"])
def test_chunks_stay_within_the_limit_whatever_the_header(
    make_doc: MakeDoc, grammars: Grammars, check_chunks: CheckChunks, limit: int,
    counter: TokenCounter,
) -> None:  # fmt: skip
    code = make_doc((CODE / "sample.py").read_text(), "code", language="python", path=LONG_PATH)
    words = " ".join(f"w{i}" for i in range(30))
    prose = make_doc(
        f"# {words}\n\n## {words}\n\n{words}. {words}\n", path=LONG_PATH.replace(".py", ".md")
    )
    target = max(1, limit // 2)
    config = ChunkingConfig(
        code_target_tokens=target, code_max_tokens=limit, prose_target_tokens=target,
        prose_max_tokens=limit, memory_max_tokens=limit,
    )  # fmt: skip
    for doc in (code, prose):
        chunks = Chunker(config, counter, grammars).chunk(doc)
        check_chunks(doc, chunks, limit, counter, once=doc is code)
        assert all(counter.count(c.embed_text) <= limit for c in chunks)


class _CostlyChars:
    """Five tokens a character: a limit of 8 holds neither a header nor one character."""

    def count(self, text: str) -> int:
        return 5 * len(text)

    def truncate(self, text: str, max_tokens: int) -> str:
        return text[: max(0, max_tokens) // 5]


def test_a_limit_that_cannot_hold_one_character_is_an_error(make_doc: MakeDoc) -> None:
    # Review of T-102: the part was returned over the limit; now it is a clear error.
    config = ChunkingConfig(code_target_tokens=1, code_max_tokens=MIN_CHUNK_TOKENS)
    doc = make_doc("x\n", "code", language="yaml", path="a.yaml")
    with pytest.raises(
        ConfigError, match=r"limit of 8 tokens cannot hold one character of a\.yaml"
    ):
        Chunker(config, _CostlyChars()).chunk(doc)
