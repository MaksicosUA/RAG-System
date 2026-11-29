"""Token counters: the fake, the real one on a tiny local tokenizer, and Qwen3 (integration)."""

import random
from collections.abc import Callable
from pathlib import Path

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers

from rag.core.config import (
    MIN_CHUNK_TOKENS,
    ChunkingConfig,
    SourceConfig,
    load_settings,
    project_root,
)
from rag.core.errors import ConfigError
from rag.core.fakes import WhitespaceTokenCounter
from rag.core.protocols import TokenCounter
from rag.core.types import Document, PageSpan
from rag.ingest.chunkers import Chunker, Grammars
from rag.ingest.loaders import load_source
from rag.ingest.tokens import HfTokenCounter, tokenizer_dir

CheckChunks = Callable[..., None]
FIXTURES = Path(__file__).parents[2] / "fixtures"
SAMPLES = [
    "",
    "   ",
    "one",
    "  def  f(x):\n    return x  ",
    "Привіт, світе! Hybrid search: BM25 + dense.\n\n\tdone",
    "getUserById(user_id) -> dict[str, int]",
]


def _truncate_contract(counter: TokenCounter, text: str) -> None:
    total = counter.count(text)
    assert counter.truncate(text, 0) == "" and counter.truncate(text, -3) == ""
    assert counter.truncate(text, total + 5) == text  # shorter: the whole text
    for limit in range(1, total + 1):
        cut = counter.truncate(text, limit)
        assert text.startswith(cut)
        assert counter.count(cut) <= limit
        assert cut == cut.rstrip()  # no whitespace after the last kept token
    if total:
        assert counter.truncate(text, total).strip() == text.strip()


# --- WhitespaceTokenCounter --------------------------------------------------------------


def test_whitespace_counter_counts_words() -> None:
    counter = WhitespaceTokenCounter()
    assert [counter.count(s) for s in SAMPLES] == [0, 0, 1, 4, 8, 4]
    assert counter.count("a\nb\tc  d") == 4


@pytest.mark.parametrize("text", SAMPLES)
def test_whitespace_counter_truncate_contract(text: str) -> None:
    _truncate_contract(WhitespaceTokenCounter(), text)


def test_whitespace_counter_truncate_keeps_inner_spacing() -> None:
    counter = WhitespaceTokenCounter()
    assert counter.truncate("  a  b\n c ", 2) == "  a  b"


# --- HfTokenCounter on a tiny local tokenizer (no network) --------------------------------


def _tiny() -> HfTokenCounter:
    vocab = {"[UNK]": 0, "def": 1, "f": 2, "(": 3, "x": 4, ")": 5, ":": 6, "return": 7}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
        [pre_tokenizers.Whitespace(), pre_tokenizers.Punctuation()]
    )
    return HfTokenCounter(tokenizer)


def test_hf_counter_counts_and_truncates_by_offsets() -> None:
    counter = _tiny()
    assert counter.count("def f(x):\n  return x") == 8
    assert counter.truncate("def f(x):\n  return x", 3) == "def f("
    assert counter.truncate("def f(x):\n  return x", 6) == "def f(x):"


@pytest.mark.parametrize("text", SAMPLES)
def test_hf_counter_truncate_contract(text: str) -> None:
    _truncate_contract(_tiny(), text)


def test_hf_counter_from_an_empty_cache_is_a_config_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="make tools"):
        HfTokenCounter.from_cache("Qwen/Qwen3-Embedding-0.6B", tmp_path)


# --- the real tokenizer of the embedding model (needs `make tools`) -----------------------


@pytest.fixture(scope="module")
def qwen() -> HfTokenCounter:
    settings = load_settings()
    return HfTokenCounter.from_cache(
        settings.models.embed_model, tokenizer_dir(project_root() / "data")
    )


@pytest.mark.integration
def test_qwen_tokenizer_counts_without_special_tokens(qwen: HfTokenCounter) -> None:
    assert qwen.count("") == 0
    assert qwen.count("hello") == 1
    assert 5 < qwen.count("def getUserById(user_id):\n    return db.get(user_id)") < 30


@pytest.mark.integration
def test_qwen_tokenizer_truncate_contract(qwen: HfTokenCounter) -> None:
    rng = random.Random(7)
    alphabet = ["Привіт", " світ", "getUser", "_id", "(", ")", "\n", "  ", ".", "дані", "🙂", "x"]
    texts = [*SAMPLES, *("".join(rng.choices(alphabet, k=rng.randint(1, 60))) for _ in range(30))]
    for text in texts:
        _truncate_contract(qwen, text)


@pytest.mark.integration
def test_chunks_fit_the_limit_with_the_real_tokenizer(
    qwen: HfTokenCounter, grammars: Grammars, check_chunks: CheckChunks
) -> None:
    docs = []
    for name, kind in (("repo", "repo"), ("docs", "files"), ("memory", "memory")):
        source = {"id": name, "kind": kind, "path": FIXTURES / "corpus" / name}
        docs += load_source(SourceConfig.model_validate(source)).documents
    code = {"id": "code", "kind": "repo", "path": FIXTURES / "code"}
    docs += load_source(SourceConfig.model_validate(code)).documents
    for config in (ChunkingConfig(), ChunkingConfig(
        code_target_tokens=20, code_max_tokens=40, prose_target_tokens=20, prose_max_tokens=40,
        memory_max_tokens=40,
    )):  # fmt: skip
        chunker = Chunker(config, qwen, grammars)
        for doc in docs:
            limit = {"code": config.code_max_tokens, "memory": config.memory_max_tokens}.get(
                doc.doc_type, config.prose_max_tokens
            )
            check_chunks(doc, chunker.chunk(doc), limit, qwen)


@pytest.mark.integration
def test_the_t102_review_examples_with_the_real_tokenizer(
    qwen: HfTokenCounter, grammars: Grammars, check_chunks: CheckChunks,
    make_doc: Callable[..., Document],
) -> None:  # fmt: skip
    config = ChunkingConfig()
    chunker = Chunker(config, qwen, grammars)

    # 1. "## Setup" + "### Linux" are 495 tokens with their header: within the target of 500.
    def section(heading: str, word: str) -> str:
        return heading + "\n\n" + "\n\n".join(" ".join([word] * 23) + "." for _ in range(10))

    doc = make_doc(section("## Setup", "red") + "\n\n" + section("### Linux", "blue") + "\n")
    (chunk,) = chunker.chunk(doc)
    check_chunks(doc, [chunk], config.prose_max_tokens, qwen, once=True)
    assert chunk.token_count == 495

    # 2. The code block with its header is 998 of 1000, with "# A" above it 1001.
    fence = "```\n" + " ".join(["x"] * 985) + "\n```"
    doc = make_doc(f"# A\n\n{fence}\n")
    chunks = chunker.chunk(doc)
    check_chunks(doc, chunks, config.prose_max_tokens, qwen, once=True)
    assert [(c.text, c.token_count) for c in chunks] == [("# A", 11), (fence, 998)]

    # 3. The header alone (30 tokens) is over code_max_tokens=24.
    path = (
        "src/platform/observability/connectors/telemetry/trace_context_propagation/"
        "normalize_incoming_request_headers.py"
    )
    text = "def normalize_headers(request):\n    return request.headers\n"
    doc = make_doc(text, "code", language="python", path=path)
    small = ChunkingConfig(code_target_tokens=16, code_max_tokens=24)
    chunks = Chunker(small, qwen, grammars).chunk(doc)
    check_chunks(doc, chunks, 24, qwen, once=True)
    assert [(c.start_line, c.end_line, c.symbol) for c in chunks] == [(1, 2, "normalize_headers")]


@pytest.mark.integration
def test_the_fence_example_of_the_second_t102_review(
    qwen: HfTokenCounter, check_chunks: CheckChunks, make_doc: Callable[..., Document]
) -> None:
    text = "## Example\n\n```text\nvalue\n    ```\n# literal\nmore\n```\n\n# Next\ntext\n"
    doc = make_doc(text)
    chunks = Chunker(ChunkingConfig(), qwen).chunk(doc)
    check_chunks(doc, chunks, ChunkingConfig().prose_max_tokens, qwen, once=True)
    assert [(c.start_line, c.end_line, c.breadcrumbs) for c in chunks] == [
        (1, 8, ("Example",)),
        (10, 11, ("Next",)),
    ]


# One to four UTF-8 bytes, a joiner, combining marks, a long path: ADR-004 says a limit of
# MIN_CHUNK_TOKENS holds the (shortened) header and any one character.
HARD = [
    "x",
    "#",
    "\u00e9",
    "\u03a9",
    "\u5b57",
    "\U0001fae0",
    "\U0001d518",
    "\u200d",
    "e\u0301",
    "\t(",
]


@pytest.mark.integration
@pytest.mark.parametrize("doc_type", ["code", "markdown", "memory", "pdf"])
def test_the_smallest_limit_holds_any_character(
    qwen: HfTokenCounter, grammars: Grammars, check_chunks: CheckChunks,
    make_doc: Callable[..., Document], doc_type: str,
) -> None:  # fmt: skip
    limit = MIN_CHUNK_TOKENS
    config = ChunkingConfig(
        code_target_tokens=1, code_max_tokens=limit, prose_target_tokens=1,
        prose_max_tokens=limit, memory_max_tokens=limit,
    )  # fmt: skip
    chunker = Chunker(config, qwen, grammars)
    path = "a/" * 30 + "some_rather_long_file_name.py"
    pages = [PageSpan(12, 1, 3)] if doc_type == "pdf" else []
    for char in HARD:
        text = f"# {char}\n\n{char * 3} {char}\n" if doc_type != "code" else f"{char} = {char}\n"
        doc = make_doc(text, doc_type, language="python" if doc_type == "code" else None,
                       path=path, pages=pages)  # fmt: skip
        check_chunks(doc, chunker.chunk(doc), limit, qwen)


@pytest.mark.integration
@pytest.mark.parametrize("marker", ["- ", "1. "])
def test_the_list_fence_example_of_the_third_t102_review(
    qwen: HfTokenCounter, check_chunks: CheckChunks, make_doc: Callable[..., Document],
    marker: str,
) -> None:  # fmt: skip
    pad = " " * len(marker)
    text = f"## Example\n\n{marker}```text\n{pad}# literal\n{pad}value\n{pad}```\n\n# Next\ntext\n"
    doc = make_doc(text)
    chunks = Chunker(ChunkingConfig(), qwen).chunk(doc)
    check_chunks(doc, chunks, ChunkingConfig().prose_max_tokens, qwen, once=True)
    assert [(c.start_line, c.end_line, c.breadcrumbs) for c in chunks] == [
        (1, 6, ("Example",)),
        (8, 9, ("Next",)),
    ]
