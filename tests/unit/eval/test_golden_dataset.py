"""The golden dataset of this repo (`make eval`): size, tags, and paths that exist."""

from collections import Counter
from pathlib import Path

from rag.eval.dataset import load_dataset, section_lines

ROOT = Path(__file__).parents[3]  # this checkout, not the main one
DATASET = ROOT / "eval" / "datasets" / "rag_system.jsonl"
REQUIRED_TAGS = ("exact-identifier", "paraphrase", "docs", "memory", "pdf")
MEMORY = "agent-memory"  # the working memory: local, not in this repo


def test_at_least_40_queries_and_5_of_every_required_tag() -> None:
    queries = load_dataset(DATASET)
    assert len(queries) >= 40
    tags = Counter(tag for q in queries for tag in q.tags)
    assert {tag: tags[tag] for tag in REQUIRED_TAGS if tags[tag] < 5} == {}


def test_repo_documents_and_their_sections_exist() -> None:
    problems: list[str] = []
    for query in load_dataset(DATASET):
        for item in query.relevant:
            if item.source_id == MEMORY:
                continue
            path = ROOT / item.path
            if not path.is_file():
                problems.append(f"{query.id}: {item.path}")
            elif item.section and len(section_lines(path.read_text("utf-8"), item.section)) != 1:
                problems.append(f"{query.id}: {item.path} § {item.section}")
    assert problems == []


def test_memory_items_name_their_source() -> None:
    """Memory paths are relative to the memory source; without it they could match a repo file."""
    for query in load_dataset(DATASET):
        if "memory" in query.tags:
            assert any(item.source_id == MEMORY for item in query.relevant), query.id
