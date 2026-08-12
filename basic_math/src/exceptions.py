"""Exceptions raised by the basic-math server"""

from __future__ import annotations


class BasicMathError(Exception):
    """An operation received invalid input or could not compute a real result.

    Raised (rather than returning a sentinel like ``inf`` or ``nan``) so the
    caller observes an explicit failure instead of a silent wrong number.
    """
