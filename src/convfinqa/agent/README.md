# ConvFinQA Agent

A conversational agent that answers a record's dialogue turns against its
financial document, **grounding all arithmetic** in the standalone
[`basic-math`](../../../basic_math/README.md) MCP server rather than doing mental math.

## How it works

Each record is a document (surrounding text + a table) and a chain of questions
where later turns refer back to earlier answers. One `Agent` is scoped to one record:

1. `load_document` pins the document into the agent's context as a stable prefix.
2. `ask` answers a turn via the **Responses API** so a reasoning model can both
   reason *and* call the math tools. It runs a tool loop: the model requests
   arithmetic ops → they execute on the MCP server → results feed back → repeat
   until it returns a final answer.
3. `format_value` deterministically strips presentation noise ($, commas,
   magnitude words) from the answer.
4. `remember` appends the turn to `CONVERSATION SO FAR` so later turns have
   antecedents.

### Design principles

| concern | owner |
|---|---|
| arithmetic (incl. rounding) | `basic-math` MCP tools (deterministic) |
| precision *choice* | the model (reads the document) |
| presentation stripping | `format_value` (deterministic) |
| gold comparison | `eval` official (`is_match_official`, the headline) + lenient (`is_match_lenient`), both vs `executed_answers` |

## Modules

| file | role |
|---|---|
| `schema.py` | Pydantic models mirroring `dataset.md` (`ConvFinQARecord`, ...) |
| `dataset.py` | load a split by `DATASET_MODE`, fetch a record by id (cached) |
| `mcp_tools.py` | sync bridge to the `basic-math` MCP (persistent stdio session on a background asyncio loop) |
| `core.py` | the agent: Responses API tool loop, `_extract_answer`, program-carrying memory |
| `prompts.py` | the tool-calling system prompt + shared answer conventions (scale · precision · shape) |
| `trace.py` | shared parsing of tool traces + numeric literals (single owner of the trace format) |
| `eval.py` | batch harness: official + lenient scoring, program-alignment, guardrail + telemetry per turn, per-record resilience, checkpointing |
| `guardrails.py` | runtime checks: operand **grounding** (must appear in the document), numeric sanity, injection/PII scan, abstention |
| `telemetry.py` | OpenTelemetry traces + metrics; no-op until `OTEL_ENABLED` / an OTLP endpoint is set |
| [`../main.py`](../main.py) | Typer CLI (`chat`, `eval`) |

## Setup

```bash
uv sync            # or: make sync
```

Environment — copy [`../../../.env.example`](../../../.env.example) to `.env` and fill in.
The LLM config is typed & validated via `pydantic-settings` ([`config.py`](config.py));
a missing `OPENAI_API_KEY` fails fast with a clear message rather than a cryptic
SDK error deep inside a run.

| var | default | meaning |
|---|---|---|
| `OPENAI_API_KEY` | — | **required** |
| `AGENT_MODEL` | `gpt-5.6-sol` | OpenAI model id (uses the Responses API tool loop) |
| `DATASET_MODE` | `train` | dataset split: `train` or `dev` |
| `LOG_LEVEL` | `INFO` | logging verbosity |
| `REQUEST_TIMEOUT` | `60` | seconds per LLM call |
| `MAX_RETRIES` | `8` | SDK exponential backoff on 429/5xx |
| `MAX_TOOL_ROUNDS` | `10` | hard cap on the agentic tool loop |
| `TEMPERATURE` / `SEED` | unset | opt-in determinism (many reasoning models reject these) |

So a transient rate-limit or hang doesn't fail a whole record, each call has a
timeout and bounded retries (both configurable above).

> **Strategy comparison.** Earlier iterations also evaluated a single-LLM-call
> baseline, a Program-of-Thought comparator, and local / cross-provider models
> (Claude Opus 4.8 and local OSS models like GPT-OSS and Gemma 4). The tool-calling
> path here was the strongest  and is the only one shipped; the full comparison
> — metric ladder, per-model and per-strategy tables, failure taxonomy — is written up
> in [`REPORT.md`](../../../REPORT.md) (*Results* and *Error Analysis*).

## Usage

```bash
# chat about one record
uv run main chat "Single_JKHY/2009/page_28.pdf-3"
make chat ID="Single_JKHY/2009/page_28.pdf-3"
```

## Running evaluations

`eval` replays every record's gold questions through a fresh agent (one per
record, so context never leaks across conversations) and scores each turn. It
requires `OPENAI_API_KEY` (calls the live model) — costs money, so start small.

```bash
# smoke test: first 5 records of the current split (cheap)
uv run main eval --limit 5

# full split — pick the split with DATASET_MODE
DATASET_MODE=train uv run main eval            # 3037 records (expensive)
DATASET_MODE=dev   uv run main eval            # 421 records (the reported number)

# run records in parallel (each worker gets its own MCP session)
uv run main eval --concurrency 8

# Makefile shortcuts
make eval LIMIT=20
DATASET_MODE=train make eval
```

### Options

| flag | default | purpose |
|---|---|---|
| `--limit N` | all | cap records evaluated — **cost safety valve**; always use it first |
| `--concurrency N` | 1 | records scored in parallel (one MCP session per worker) |
| `--checkpoint-every N` | 25 | flush partial results to disk every N records |

Pick the model with `AGENT_MODEL` and the split with `DATASET_MODE` (see
[Setup](#setup)), e.g. `AGENT_MODEL=gpt-4o DATASET_MODE=dev uv run main eval`.

### Reading the output

Two accuracies are printed (and saved) — the gap isolates presentation artefacts
from genuine reasoning error:

- **official** *(headline)* — the OFFICIAL ConvFinQA metric vs `executed_answers`:
  exact 5-dp equality, ratio convention. Comparable to published baselines.
- **lenient** — execution accuracy vs `executed_answers`: 5% relative tolerance,
  scale-aware, yes/no branch. Looser; the official↔lenient gap is presentation.

Results are written to `results/eval_<split>_<timestamp>.json` — per-turn detail
(`gold`, `gold_exe`, `pred`, both correctness flags) + summary accuracies + token
usage. The run is checkpointed every `--checkpoint-every` records so a long run
survives a crash, and a failed record is isolated (logged with traceback), not
fatal.

## Testing

Non-LLM logic (scoring, normalization, table rendering, schema, dataset access)
is unit-tested in [`../../../tests`](../../../tests):

```bash
make test           # all, incl. dataset-file tests (marked `data`)
make test-fast      # skips `data` tests
make check          # lint + typecheck + test
```

CI runs lint + typecheck + tests on PRs touching `src/`, `tests/`, or
`pyproject.toml` (`.github/workflows/agent.yml`).
