"""Binary arithmetic operations exposed by this server. Each is a pure
`float -> float` (or `-> bool`) primitive: it takes plain numbers and returns
full precision. Any input conversion belongs to the caller, and any rounding or
tolerance belongs to the consumer — not to these operations. The server does,
however, expose a rounding function for the consumer to call if needed.
"""

from __future__ import annotations

import builtins

from exceptions import BasicMathError


def add(a: float, b: float) -> float:
    """Return `a + b`  (sum, total)."""
    return a + b

def subtract(a: float, b: float) -> float:
    """Return `a - b`  (change, difference)."""
    return a - b

def multiply(a: float, b: float) -> float:
    """Return `a * b`  (product)."""
    return a * b


def greater(a: float, b: float) -> bool:
    """Return whether `a > b`."""
    return a > b


def divide(a: float, b: float) -> float:
    """Return `a / b`  (quotient).

    Design decision: division by zero raises :class:`BasicMathError` so the
    caller sees an explicit failure rather than a silent `inf`.
    """
    try:
        result = a / b
    except ZeroDivisionError:
        raise BasicMathError(f"{a!r} cannot be divided by 0") from None
    return float(result)

def exp(a: float, b: float) -> float:
    """Return `a ** b`  (power).

    Design decision: validate the domain so we never silently return an
    overflow.
    """
    try:
        result = a ** b
    except OverflowError as err:
        raise BasicMathError(f"{a!r} ** {b!r} is undefined or overflows") from err
    return float(result)

def round(value: float, ndigits: int) -> float:
    """Return `value` rounded to `ndigits` decimal places."""
    return float(builtins.round(value, ndigits))
