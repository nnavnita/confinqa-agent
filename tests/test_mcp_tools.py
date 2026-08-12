"""Tests for the MCP sync bridge — including a real server round-trip.

The bridge (thread + asyncio loop + stdio subprocess) is the riskiest seam in
the system and the one a pure-unit suite silently misses: a wrong `SERVER_PY`
path fails only at runtime. The integration test here spawns the actual
`basic-math` server once and exercises start → call → error → close.
"""

from types import SimpleNamespace

import pytest

from convfinqa.agent.mcp_tools import SERVER_PY, MathTools, _first_text


def test_server_py_path_exists() -> None:
    # Guards the repo layout: a refactor that moves this package (or basic_math)
    # without updating SERVER_PY breaks chat/eval at startup, not in CI.
    assert SERVER_PY.exists(), f"basic-math server not found at {SERVER_PY}"


def test_first_text_returns_first_text_block() -> None:
    content = [SimpleNamespace(type="image"), SimpleNamespace(text="25587.0")]
    assert _first_text(content) == "25587.0"

def test_first_text_empty_when_no_text() -> None:
    assert _first_text([SimpleNamespace(type="image")]) == ""
    assert _first_text([]) == ""


@pytest.mark.integration
def test_bridge_round_trip_against_real_server() -> None:
    with MathTools() as tools:
        names = {t.name for t in tools.tools}
        assert {"add", "subtract", "multiply", "divide", "greater", "exp", "round"} <= names
        assert tools.call("add", {"a": 2, "b": 3}) == "5.0"
        assert tools.call("divide", {"a": 1, "b": 4}) == "0.25"
        # a tool-side failure surfaces as an ERROR string, never an exception
        assert tools.call("divide", {"a": 1, "b": 0}).startswith("ERROR:")


def test_call_before_start_raises() -> None:
    with pytest.raises(RuntimeError, match="not started"):
        MathTools().call("add", {"a": 1, "b": 2})
