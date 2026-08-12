"""Tests for the basic-math MCP server wrapper.

The arithmetic is covered by `test_ops`. Here we check the wrapper in two
ways: in-process (that it registers the six operations) and end-to-end (that a
freshly spawned server process completes an MCP handshake over stdio, computes,
and surfaces a tool error).
"""

from __future__ import annotations

import os
import pathlib
import sys
from typing import Any

import anyio
import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from server import build_server

pytestmark = pytest.mark.integration

_EXPECTED = {
    "subtract",
    "divide",
    "add",
    "multiply",
    "greater",
    "exp",
    "round",
}
# Derive the src/ dir relative to this test file (tests/ and src/ are siblings),
# so the spawned subprocess gets the right PYTHONPATH wherever this test lives.
_SRC = str(pathlib.Path(__file__).resolve().parent.parent / "src")


def test_registers_all_operations() -> None:
    server = build_server()
    tools = anyio.run(server.list_tools)
    assert {tool.name for tool in tools} == _EXPECTED


def test_server_spawns_and_handshakes_over_stdio() -> None:
    """Spawn the server as a subprocess and drive it as a real MCP client."""

    async def run() -> tuple[set[str], Any, bool]:
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "server"],
            env={**os.environ, "PYTHONPATH": _SRC},
        )
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                tools = await session.list_tools()
                ok = await session.call_tool("subtract", {"a": 10, "b": 3})
                err = await session.call_tool("divide", {"a": 1, "b": 0})
                return {t.name for t in tools.tools}, ok.structured_content, err.is_error

    names, structured, div_by_zero_is_error = anyio.run(run)
    assert names == _EXPECTED
    assert structured == {"result": 7.0}
    assert div_by_zero_is_error is True  # BasicMathError surfaces as an MCP tool error
