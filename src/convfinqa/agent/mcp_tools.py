"""Sync bridge to the `basic-math` MCP server.

The MCP client is async but the agent/CLI are sync. This runs a persistent
asyncio loop on a daemon thread, opens one stdio session to the server, and
keeps it alive by parking a long-lived coroutine on an `asyncio.Event`. Sync
callers dispatch tool calls onto that loop via `run_coroutine_threadsafe`.

One server process is spawned per :class:`MathTools` instance and reused across
turns, so evaluation over many records does not pay a subprocess spawn per call.
"""

import asyncio
import sys
import threading
from pathlib import Path
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from convfinqa.agent import telemetry
from convfinqa.logger import get_logger

logger = get_logger(__name__)

# repo root is three levels up: mcp_tools.py → agent → convfinqa → src → root
SERVER_PY = (
    Path(__file__).resolve().parents[3] / "basic_math" / "src" / "server.py"
)
_TIMEOUT = 30.0

def _first_text(content: list[Any]) -> str:
    """Return the text of the first text-bearing content block, else ""."""
    for block in content:
        text = getattr(block, "text", None)
        if text is not None:
            return str(text)
    return ""

class MathTools:
    """Persistent, thread-safe handle to the basic-math MCP tools."""

    def __init__(self, server_py: Path = SERVER_PY) -> None:
        self._server_py = str(server_py)
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)
        self._session: ClientSession | None = None
        self._stop: asyncio.Event | None = None
        self._ready = threading.Event()
        self._exc: BaseException | None = None
        self.tools: list[Any] = []

    def start(self) -> "MathTools":
        """Spawn the server and open a session; blocks until tools are listed."""
        self._thread.start()
        self._serve_future = asyncio.run_coroutine_threadsafe(self._serve(), self._loop)
        if not self._ready.wait(_TIMEOUT):
            raise TimeoutError("basic-math MCP server did not start in time")
        if self._exc is not None:
            raise RuntimeError("Failed to start basic-math MCP server") from self._exc
        logger.info("MCP tools ready: %s", [t.name for t in self.tools])
        return self

    async def _serve(self) -> None:
        """Long-lived task: open session, publish tools, park until stopped."""
        try:
            params = StdioServerParameters(
                command=sys.executable, args=[self._server_py]
            )
            async with stdio_client(params) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    self._session = session
                    self.tools = (await session.list_tools()).tools
                    self._stop = asyncio.Event()
                    self._ready.set()
                    await self._stop.wait()
        except BaseException as exc:  # noqa: BLE001 - surfaced to start()
            self._exc = exc
            self._ready.set()

    def responses_schemas(self) -> list[dict[str, Any]]:
        """Expose the MCP tools as OpenAI Responses API function-tool schemas."""
        return [
            {
                "type": "function",
                "name": t.name,
                "description": t.description,
                "parameters": t.input_schema,
            }
            for t in self.tools
        ]

    def call(self, name: str, arguments: dict[str, Any]) -> str:
        """Invoke a tool on the server and return its result as a string."""
        if self._session is None:
            raise RuntimeError("MathTools not started")
        with telemetry.tracer.start_as_current_span("tool.call") as span:
            span.set_attribute("tool.name", name)
            future = asyncio.run_coroutine_threadsafe(
                self._session.call_tool(name, arguments), self._loop
            )
            result = future.result(_TIMEOUT)
            telemetry.tool_calls.add(1, {"tool": name})
            if result.is_error:
                span.set_attribute("tool.error", True)
                return f"ERROR: {_first_text(result.content) or 'unknown error'}"
            structured = result.structured_content
            if isinstance(structured, dict) and "result" in structured:
                return str(structured["result"])
            return _first_text(result.content)

    def close(self) -> None:
        """Tear down the session and stop the background loop."""
        if self._stop is not None:
            self._loop.call_soon_threadsafe(self._stop.set)
            try:
                self._serve_future.result(_TIMEOUT)
            except Exception:  # noqa: BLE001 - best-effort shutdown
                pass
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(_TIMEOUT)
        self._loop.close()

    def __enter__(self) -> "MathTools":
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.close()
