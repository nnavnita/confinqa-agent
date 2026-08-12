# Makefile for the ConvFinQA agent (root package).
#
# Run from the repo root, e.g. `make eval LIMIT=20`. `eval` defaults to the
# `train` split at concurrency 6; override either inline:
#   make eval DATASET_MODE=dev CONCURRENCY=8

.PHONY: help sync chat eval test test-fast lint typecheck check

# eval defaults
DATASET_MODE ?= train
CONCURRENCY ?= 6
export DATASET_MODE

help:
	@echo "ConvFinQA agent targets:"
	@echo "  make sync              install dependencies (uv sync)"
	@echo "  make chat ID=<rec_id>  chat about one record"
	@echo "  make eval [LIMIT=N] [CONCURRENCY=N] [CHECKPOINT=N]  evaluate (default: train split, concurrency 6)"
	@echo "  make test              run all tests (incl. dataset-file tests)"
	@echo "  make test-fast         run tests, skipping dataset-file tests"
	@echo "  make lint              ruff check src + tests"
	@echo "  make typecheck         mypy over src"
	@echo "  make check             lint + typecheck + test"

sync:
	uv sync

chat:
	uv run python -m convfinqa.main chat "$(ID)"

eval:
	uv run python -m convfinqa.main eval \
		--concurrency $(CONCURRENCY) \
		$(if $(LIMIT),--limit $(LIMIT),) \
		$(if $(CHECKPOINT),--checkpoint-every $(CHECKPOINT),)

test:
	uv run pytest

test-fast:
	uv run pytest -m "not data"

lint:
	uv run ruff check src tests

typecheck:
	uv run mypy src

check: lint typecheck test
