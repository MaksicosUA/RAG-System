UV ?= $(shell command -v uv 2>/dev/null || echo $(HOME)/.local/bin/uv)
PYTEST_UNIT := -m "not integration and not slow"

.PHONY: up down status check fmt test test-integration eval serve models

up down status:
	@echo "make $@: not implemented yet (see T-002)" >&2; exit 1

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
