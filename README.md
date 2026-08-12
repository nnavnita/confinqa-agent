# ConvFinQA Agent

A tool-based conversational agent for multi-turn numerical reasoning over
financial documents, built on the [ConvFinQA](https://github.com/czyssrs/ConvFinQA)
dataset (Chen et al., 2022). Each record pairs a financial document (table +
surrounding text) with a chain of questions where later turns refer back to
earlier answers. The agent answers each turn through a bounded tool loop,
grounding all arithmetic in a standalone `basic-math` MCP server rather than
doing mental math.

On the dev split (421 records / 1490 turns) it reaches **82.1%** on the exact
official ConvFinQA metric and **84.0%** under a 5%-tolerance lenient metric —
see [`REPORT.md`](REPORT.md) for the full write-up (method, metric ladder,
error analysis, and a strategy comparison against single-call and
Program-of-Thought baselines).

See [`dataset.md`](dataset.md) for details on the dataset and the cleaning
applied to it.

## Get started

### Prerequisites
- Python 3.12+
- [UV environment manager](https://docs.astral.sh/uv/getting-started/installation/)

### Setup
```bash
# install uv
brew install uv

# set up env
uv sync
```

### Use the CLI

Built on a [typer](https://typer.tiangolo.com/) CLI (sister of fastapi,
built on click). See
[`src/convfinqa/agent/README.md`](src/convfinqa/agent/README.md) for the
full architecture, evaluation methodology, and options.

Installed as a script, so you can run it with:
```bash
uv run main
```
or the longer form:
```bash
uv run python -m convfinqa.main
```

Chat about a record:
```bash
uv run main chat <record_id>
```

Evaluate a split (`DATASET_MODE` = `train` | `dev`):
```bash
DATASET_MODE=dev uv run main eval --concurrency 6
```
See [`src/convfinqa/agent/README.md`](src/convfinqa/agent/README.md) for
options, metrics, and cost notes.

## Repo layout

- [`src/convfinqa/agent`](src/convfinqa/agent) — the agent: schema, dataset
  loading, Responses API tool loop, guardrails, eval harness, telemetry.
- [`basic_math`](basic_math) — standalone MCP server exposing the closed set
  of arithmetic ops the agent is allowed to use.
- `tests/` — unit tests for everything except live LLM calls.
- `results/` — checkpointed eval runs (per-turn detail + summary metrics).

## Testing

```bash
make test           # all, incl. dataset-file tests (marked `data`)
make test-fast       # skips `data` tests
make check           # lint + typecheck + test
```

CI runs lint + typecheck + tests on PRs touching `src/`, `tests/`, or
`pyproject.toml`.

## License

Code in this repo is [MIT licensed](LICENSE). `data/convfinqa_dataset.json`
is derived from the [ConvFinQA](https://github.com/czyssrs/ConvFinQA) /
[FinQA](https://github.com/czyssrs/FinQA) datasets — check their license
terms before reusing that file outside this repo.
