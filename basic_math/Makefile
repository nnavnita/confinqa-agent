# Makefile for the basic-math MCP server.
#
# Run from anywhere, e.g. `make -C basic_math test`. Targets run inside this
# directory so uv uses this package's own pyproject.toml.

HERE := $(dir $(lastword $(MAKEFILE_LIST)))

.PHONY: help test test-unit test-integration typecheck serve

help:
	@echo "basic-math targets:"
	@echo "  make test              run unit + integration tests"
	@echo "  make test-unit         run unit tests only"
	@echo "  make test-integration  run integration tests only"
	@echo "  make typecheck         run mypy over the server and its tests"
	@echo "  make serve             start the MCP server over stdio"

test:
	cd $(HERE) && uv run pytest tests -v

test-unit:
	cd $(HERE) && uv run pytest tests -m unit -v

test-integration:
	cd $(HERE) && uv run pytest tests -m integration -v

typecheck:
	cd $(HERE) && uv run mypy src tests

serve:
	cd $(HERE) && PYTHONPATH=src uv run python -m server
