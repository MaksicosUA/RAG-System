# RAG-System

Local hybrid search over code and documentation for Model Context Protocol (MCP) clients. Ask something like "Where is the access token checked?" and the system returns code chunks with line numbers and the matching documentation sections. The model in the client writes the answer from these sources: the system only finds and ranks them.

Everything runs on one machine without Docker or sudo: Qdrant, Redis, the GPU model server, the MCP server and `rag watch` start as user processes. On its own evaluation set the search reaches Recall@10 0.87 and nDCG@10 0.75. Latency p95 is about 0.55 s without the cache.

## From a file to a search result

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/search-dark.svg">
  <img alt="Indexing: rag watch finds changed source files, skips unchanged ones by hash, splits them into chunks and stores BM25 and a vector of each chunk in Qdrant. Search: an MCP query is normalised, answered from the Redis cache if it can be, otherwise searched by BM25 and vectors, fused by RRF, reranked and post-processed. If the model server or the reranker is down the search goes on and the answer says it is degraded; invalid input stops the call." src="docs/assets/search-light.svg">
</picture>

**Indexing.** `rag watch` polls the sources and starts an incremental ingest a few seconds after a change; `rag ingest` does the same by hand. An SQLite manifest keeps file hashes, so unchanged documents are skipped and deleted ones are removed from the index. Code is split at function and class boundaries (tree-sitter), documents at their sections. For every chunk Qdrant keeps two representations: BM25 for searching by words and identifiers, and a Qwen3-Embedding vector for searching by meaning.

**Search.** BM25 finds an exact name such as `validate_token`, and semantic search finds a description close in meaning, such as "token check". Qdrant merges both lists by result positions (Reciprocal Rank Fusion, RRF). The bge-reranker-v2-m3 model then rescores the top candidates in the context of the query. The client gets the text and the coordinates of its source: the path and lines of code, a PDF page or a document section. Redis caches query vectors, finished responses and reranker scores.

The MCP server provides the tools `search`, `get_document` and `list_sources`. Any MCP client that works over HTTP can connect.

## Changing documents through the REST API

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/api-dark.svg">
  <img alt="A request with the token is checked, a deletion waits for its confirmation, the current version goes to the archive and the file is replaced or deleted. The operation is tracked in api.db while rag watch indexes the change; its status can be asked for or arrives in a signed callback, retried after 5, 30 and 120 s. A wrong token, a refused or expired request and a locked or changed document stop it." src="docs/assets/api-light.svg">
</picture>

Next to MCP, on the same port, runs the REST API `/api` for automation such as n8n. It is off by default and accepts only the token created by `rag api-token`. Writes and deletions are allowed only in sources that permit them (`api.write: true`).

- **A write** atomically replaces the file and puts the previous version into the archive; `rag watch` indexes the new file. `?replaces=` creates a new version next to the old one.
- **A deletion** waits up to 10 minutes for a separate confirmation (unless the source allows deleting at once), archives the file and drops the document from the index immediately. A locked document is neither changed nor deleted.
- **The status of an operation** (`written → indexing → done | failed`) is taken from the manifest. Ask for it with `GET /api/operations/{id}` or get it in a callback to `?callback_url=`: signed with HMAC-SHA256, retried after 5, 30 and 120 s.
- Version history, restoring from the archive and the audit log live in `api.db`. The OpenAPI schema is at `/api/docs`.

## Running

```bash
uv sync --group models   # dependencies, including torch for the model server
make tools               # once: Qdrant, tree-sitter grammars, tokenizer → data/
make models-fetch        # once: model weights → data/models (~3.5 GB)
make up                  # qdrant, redis, model-server, mcp-server, watch
make status
```

Sources are described in `config/sources.yaml`, settings in `config/rag.yaml`. An MCP client connects to `http://127.0.0.1:8765/mcp`. Ports: Qdrant 6333/6334, Redis 6380, model server 8081, MCP and REST API 8765.

Components and algorithms are described in detail in the [architecture](docs/ARCHITECTURE.md) and the [technical specification](docs/TECH_SPEC.md) (both in Ukrainian).
