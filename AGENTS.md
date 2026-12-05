# AGENTS.md — rules for everyone who writes code in this repo

Local hybrid-search RAG (BM25 + dense + rerank) exposed to LLM agents over MCP.
It **retrieves and ranks**; it never generates answers.

## Sources of truth (read in this order when in doubt)

1. `docs/ARCHITECTURE.md` — what we build and why (Ukrainian).
2. `docs/TECH_SPEC.md` — schemas, APIs, algorithms, acceptance details (Ukrainian). Cited as `TS§n`.
3. `docs/memory/decisions/ADR-*.md` — decisions made after (1) and (2); they win over both.
4. `docs/memory/tasks/T-xxx-*.md` — your task: goal, acceptance criteria, scope.

If the code you are asked to write contradicts these documents, stop and write the conflict into
`docs/memory/STATUS.md` → "Blockers". Do not resolve it silently.

## Working memory (local, not in git)

Absolute path: `/media/maksicos/fur_Project/DevShared/RAG-System/docs/memory/`.
It is ignored by this repository and has its own local git history. Read and write it via the
absolute path, even from a worktree. Which agent has which role is in `docs/memory/PROCESS.md`.

| File | Who writes | How |
|---|---|---|
| `STATUS.md` | anyone | overwrite the relevant section; keep it to one screen |
| `BOARD.md` | anyone | only your own rows, plus taking a `todo` task |
| `tasks/T-xxx-*.md` | task owner: body; reviewer: "Review notes" | edit |
| `decisions/ADR-xxx-*.md` | anyone, the project owner approves | new file per decision |
| `log/<name>.md` | **only its owner** | append-only, never edit past entries |

Every memory file starts with frontmatter: `author`, `type`, `date` (`YYYY-MM-DD`).
Commit memory changes in its own repository: `git -C <memory path> commit …`.

## Session protocol

**Start:** `AGENTS.md` → `docs/memory/PROCESS.md` → `STATUS.md` → `BOARD.md` → tail of your log →
your task file.

**Take a task:** set yourself as owner and `in_progress` in `BOARD.md`, then
`git switch -c task/T-xxx main` in your worktree.

**End of session:** append to your log (done / next / learned), update `STATUS.md`.

## Roles

| Role | Does | Never |
|---|---|---|
| **Developer** | writes code and unit/integration tests for every module; fixes what testing and review find; merges after acceptance | merges before the owner accepts |
| **Tester** | on request runs `make check`, `make test-integration` and the task's acceptance scenarios; may add checking tests under `tests/`; writes the report under "Test report" in the task file | edits `src/`, `config/`, `scripts/` |
| **Reviewer** | reads the diff, re-runs commands, writes "Review notes" | writes code, merges |
| **Owner** | decides on ADRs and findings, accepts tasks | — |

Edit only the modules your task lists. `src/rag/core/` (contracts, types, config, fakes) changes
only via an ADR. `docs/ARCHITECTURE.md` and `docs/TECH_SPEC.md` change only via an ADR.

## Commands

```bash
uv sync                      # base + dev deps (no torch)
uv sync --group models       # + torch / sentence-transformers (GPU machine only)
make tools                   # once: qdrant binary, tree-sitter grammars, tokenizer → data/
make models-fetch            # once on the GPU machine: model weights → data/models (~3.5 GB)
make up | down | status      # qdrant, redis, model-server, mcp-server, watcher (user processes)
make check                   # ruff + format check + pyright + unit tests — must be green
make test-integration        # needs `make up`
```

No Docker, no sudo. Ports: qdrant 6333/6334, redis **6380**, model-server 8081, MCP 8765.
Never touch the system Redis on 6379.

## Code rules

- Python 3.12, async I/O, type hints everywhere; `pyright` strict in `src/rag/core/`.
- Inject dependencies through constructors so tests can pass the fakes in `rag.core.fakes`.
- Unit tests: no network, no GPU, no running services. Mock HTTP with `respx`.
- `torch` is imported only inside `src/rag/model_server/`.
- No `print` in `src/` (CLI uses `typer.echo`). Log query text only at `DEBUG`.
- Docstrings (English, checked by `make check`): every public class and public module-level
  function in `src/`; in `src/rag/core/` every public method too, because it is the contract.
  Obvious helpers are made private (`_name`) and need none.
- Code, comments, commit messages in English. Commits: `T-xxx: <imperative summary>`.
- **No co-authors and no attribution to tools**: no `Co-Authored-By:` trailers, no
  "Generated with …" lines, no names of AI tools or agents in commit messages, branch names,
  code or comments. The author of every commit is the repository owner.
- Documents in `docs/` are in Ukrainian.
- Never commit `data/`, `tools/`, `.venv/`, `docs/memory/`, model weights, client configs or secrets.

## Definition of done (required before `review`)

1. Every acceptance criterion in the task file is met, and each one is backed by a test or a
   command you ran and pasted into the task's "Implementation notes".
2. `make check` is green after `git rebase main`.
3. No edits outside the task's modules (except an ADR-approved `core/` change).
4. Docstrings as in Code rules. New config keys are documented in `TS§2` through an ADR.
5. The tester's report for the latest commit is green and recorded in the task file.
6. `BOARD.md` → `review`, and the log entry is written.

## Review checklist

`git diff main...task/T-xxx`, then check:
- acceptance criteria one by one, re-running the commands rather than trusting the notes;
- contract conformance (`TS§3`), edge cases and failure paths (`TS§9.3`);
- tests really assert behavior (not just "runs without error");
- no scope creep, no dead code, no secrets, no attribution.

Write findings under "Review notes" in the task file. The project owner accepts the task; then
the author merges with `git merge --ff-only` and sets `BOARD.md` → `done`.
