"""Search (TS§9): modes, rerank, post-processing and degradation instead of failure."""

from rag.retrieval.format import HIT_SEPARATOR, TITLE_MAX, format_hit, hit_title, reference
from rag.retrieval.passages import embed_text, rerank_passage
from rag.retrieval.pipeline import ManifestText, ManifestVersion, Retriever, normalize
from rag.retrieval.postprocess import DocText, Scored, postprocess

__all__ = [
    "HIT_SEPARATOR",
    "TITLE_MAX",
    "DocText",
    "ManifestText",
    "ManifestVersion",
    "Retriever",
    "Scored",
    "embed_text",
    "format_hit",
    "hit_title",
    "normalize",
    "postprocess",
    "reference",
    "rerank_passage",
]
