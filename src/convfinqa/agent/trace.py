"""Shared parsing of tool-call traces and numeric literals.

The agent's tool trace is an `op(a, b)=result; ...` string (built in
`core.Agent.ask`). Both the program-alignment scorer (`eval`) and the grounding
guardrail (`guardrails`) parse it, so this module is the single owner of the
format — the two consumers can never drift apart on what a trace means.
"""

import re

# A numeric literal, e.g. "-12", "0.14136". Public: guardrails' sanity check
# searches with it directly.
NUM = re.compile(r"-?\d+(?:\.\d+)?")
# One trace step: `op(args)=result`, terminated by `;` or end-of-string.
_CALL = re.compile(r"(\w+)\((.*?)\)=([^;]*)")


def numbers(text: str, *, absolute: bool = False) -> set[float]:
    """Every numeric literal in `text`, rounded to 5 dp; commas stripped ("1,234" -> 1234).

    `absolute=True` returns magnitudes — used by grounding, where a document
    figure grounds an operand regardless of the sign convention the model
    applied (accounting parens, "loss" negation).
    """
    vals = (round(float(n), 5) for n in NUM.findall(text.replace(",", "")))
    return {abs(v) for v in vals} if absolute else set(vals)


def calls(trace: str) -> list[tuple[str, str, str]]:
    """The (op-name, args-text, result-text) of each step in a tool trace."""
    return _CALL.findall(trace)


def leaf_operands(trace: str, *, absolute: bool = False) -> set[float]:
    """The trace's leaf inputs: call args minus values appearing as call results.

    A result of one call fed as an arg to a later call is an intermediate (the
    trace's analogue of the gold DSL's `#n` references), so subtracting results
    leaves only the literal document values the computation consumed.
    """
    args: set[float] = set()
    results: set[float] = set()
    for _, arg_str, res in calls(trace):
        args |= numbers(arg_str, absolute=absolute)
        results |= numbers(res, absolute=absolute)
    return args - results
