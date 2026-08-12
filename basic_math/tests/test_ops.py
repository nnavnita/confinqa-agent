"""Tests for the basic-math operations.

Generic arithmetic values only — the server is domain-agnostic and does not
depend on any specific dataset. The `divide` and `exp` tests encode the design
decisions (raise on division by zero; raise on overflow).
"""

from __future__ import annotations

import pytest
from exceptions import BasicMathError
from ops import add, divide, exp, greater, multiply, round, subtract

pytestmark = pytest.mark.unit


def test_add() -> None:
    assert add(2.0, -3.0) == -1.0


def test_subtract() -> None:
    assert subtract(10.0, 4.0) == 6.0


def test_multiply() -> None:
    assert multiply(6.0, 7.0) == 42.0


def test_greater_returns_bool() -> None:
    assert greater(5.0, 3.0) is True
    assert greater(3.0, 5.0) is False


def test_divide() -> None:
    assert divide(3.0, 4.0) == pytest.approx(0.75)


def test_divide_by_zero_raises() -> None:
    with pytest.raises(BasicMathError):
        divide(1.0, 0.0)


def test_exp_basic() -> None:
    assert exp(2.0, 3.0) == pytest.approx(8.0)


def test_exp_overflow_raises() -> None:
    with pytest.raises(BasicMathError):
        exp(10.0, 1000.0)

def test_round() -> None:
    assert round(14.136385, 1) == 14.1
    assert round(1234.0, 0) == 1234.0
