"""Clients of the model server (TS§7.2): dense embeddings and reranking over HTTP; no torch."""

from rag.providers.http import HttpEmbedder, HttpReranker

__all__ = ["HttpEmbedder", "HttpReranker"]
