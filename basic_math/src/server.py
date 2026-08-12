"""MCP stdio server exposing the basic-math operations as tools.

Thin transport wrapper: it registers the pure functions from
:mod:`ops` as MCP tools and runs over stdio. All arithmetic logic
lives in `ops` and is unit-tested there; this module only handles tool
registration and transport.
"""

from __future__ import annotations

from typing import Any

import ops
from mcp.server import MCPServer

_OPERATIONS = (
    ops.subtract,
    ops.divide,
    ops.add,
    ops.multiply,
    ops.greater,
    ops.exp,
    ops.round,
)


def build_server() -> MCPServer[Any]:
    """Create the `basic-math` server with all operations registered."""
    server: MCPServer[Any] = MCPServer(
        name="basic-math",
        instructions=(
            "Arithmetic tools for numerical reasoning: add, subtract, multiply, "
            "divide, greater, exp, and round (round a value to N decimal "
            "places). Pass plain numbers only — convert percentages and units "
            "to numbers before calling."
        ),
    )
    for fn in _OPERATIONS:
        server.add_tool(fn)
    return server


def main() -> None:
    """Run the server over stdio (module entry point)."""
    build_server().run(transport="stdio")


if __name__ == "__main__":
    main()
