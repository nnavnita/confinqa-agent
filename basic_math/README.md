# Basic Math

A small, standalone **MCP server** exposing a closed set of seven
arithmetic operations. While this is based on the FinQA DSL, it is
self-contained and designed to be application-agnostic: it depends
on nothing outside this package and can be consumed by any MCP client,
or swapped for a richer math server like [Math-MCP](https://github.com/ethanhenrickson/math-mcp) or [MCP-Mathematics](https://github.com/SHSharkar/MCP-Mathematics).

All arithmetic lives in `ops.py` as pure `float -> float` (or `-> bool`)
functions; `server.py` is a thin MCP/stdio transport wrapper.

## Tools

| Tool | Signature | Result | Notes |
|------|-----------|--------|-------|
| `add` | `(a, b) -> float` | `a + b` | |
| `subtract` | `(a, b) -> float` | `a - b` | |
| `multiply` | `(a, b) -> float` | `a * b` | |
| `divide` | `(a, b) -> float` | `a / b` | raises on division by zero |
| `greater` | `(a, b) -> bool` | `a > b` | |
| `exp` | `(a, b) -> float` | `a ** b` | raises on overflow |
| `round` | `(value, ndigits) -> float` | `value` to `ndigits` decimals | |

Operations take **plain numbers** and return full precision — any rounding,
formatting, or unit handling is the caller's responsibility. Invalid inputs
raise `BasicMathError`, which the server surfaces as an MCP tool error
(`is_error`) rather than a silent `inf`/`nan`.

## Running the server

The server speaks MCP over **stdio**. The modules live directly under `src/`
(flat layout), so run it with `PYTHONPATH=src`:

```bash
make -C basic_math serve
# equivalently:
cd basic_math && PYTHONPATH=src uv run python -m server
```

### MCP client configuration

```json
{
  "mcpServers": {
    "basic-math": {
      "command": "uv",
      "args": ["run", "python", "-m", "server"],
      "env": { "PYTHONPATH": "src" },
      "cwd": "/absolute/path/to/basic_math"
    }
  }
}
```

`PYTHONPATH` is relative to `cwd` (this package's directory).

## Testing

Tests live in `tests/` and are split by pytest marker (`unit`, `integration`).
Use the Makefile:

```bash
make -C basic_math test              # unit + integration
make -C basic_math test-unit         # fast, in-process (ops)
make -C basic_math test-integration  # spawns the server over real stdio
make -C basic_math typecheck         # mypy over the server + its tests
```

Equivalent raw commands (run from this directory):

```bash
cd basic_math
uv run pytest -m unit
uv run pytest -m integration
uv run mypy src tests
```

- **unit** (`test_ops.py`) — value tests for the six operations.
- **integration** (`test_server.py`) — registers all tools in-process, and
  spawns the server as a subprocess to complete a real MCP handshake, compute a
  result, and confirm a tool error propagates.

## Contributing

- **Keep it self-contained.** No use-case specific additions.
- **Operations stay pure numeric ops.** No parsing, presentation/formatting,
- or state here — that belongs in the caller(s).
- **Design decisions are encoded as tests.** `divide` raises on zero, `exp`
  raises on overflow — it's recommended to change behaviour by changing the test
  first, then the op.
- **Tests use plain values** and **assert the exception _type_**, not message
  text, to stay robust.
- Run the tests and typechecks before opening a PR.
