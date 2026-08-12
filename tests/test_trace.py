"""Unit tests for the shared trace/number parsing (`convfinqa.agent.trace`)."""

from convfinqa.agent import trace


def test_numbers_strips_commas_and_rounds() -> None:
    assert trace.numbers("1,234 and -0.123456789") == {1234.0, -0.12346}

def test_numbers_absolute_returns_magnitudes() -> None:
    assert trace.numbers("-5 and 5", absolute=True) == {5.0}


def test_calls_parses_each_step() -> None:
    t = "subtract(60.94, 25.14)=35.8; divide(35.8, 25.14)=1.42403"
    assert trace.calls(t) == [
        ("subtract", "60.94, 25.14", "35.8"),
        ("divide", "35.8, 25.14", "1.42403"),
    ]


def test_leaf_operands_excludes_intermediates() -> None:
    t = "subtract(60.94, 25.14)=35.8; divide(35.8, 25.14)=1.42403"
    # 35.8 is a result fed back in — an intermediate, not a leaf
    assert trace.leaf_operands(t) == {60.94, 25.14}

def test_leaf_operands_absolute() -> None:
    t = "subtract(10, 25)=-15"
    assert trace.leaf_operands(t, absolute=True) == {10.0, 25.0}
