UV ?= $(shell command -v uv 2>/dev/null || echo $(HOME)/.local/bin/uv)
PYTEST_UNIT := -m "not integration and not slow"

.PHONY: up down status tools models-fetch check fmt test test-integration eval serve models watch

up:
	scripts/proc.sh start all

down:
	scripts/proc.sh stop all

status:
	@scripts/proc.sh status all

tools:
	scripts/get-qdrant.sh
	$(UV) run python -m rag.ingest.fetch

models-fetch:  # GPU machine, once: embedding and rerank weights into data/models (~3.5 GB)
	$(UV) run python -m rag.model_server.fetch

check:
	$(UV) run ruff check .
	$(UV) run ruff format --check .
	$(UV) run pyright
	$(UV) run pytest $(PYTEST_UNIT)

fmt:
	$(UV) run ruff format .
	$(UV) run ruff check --fix .

test:
	$(UV) run pytest -m "not integration"

test-integration:
	$(UV) run pytest -m integration

eval:
	$(UV) run rag eval --dataset eval/datasets/rag_system.jsonl

serve:
	$(UV) run rag serve

models:
	$(UV) run rag models

watch:
	$(UV) run rag watch
