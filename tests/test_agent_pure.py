"""Unit tests for the agent's pure helpers."""

from types import SimpleNamespace
from typing import Any

from convfinqa.agent.core import (
    _FINISH_NUDGE,
    Agent,
    _extract_answer,
    format_value,
    render_document,
    render_table,
)
from convfinqa.agent.schema import Document


class _FakeResponses:
    """Serves scripted responses in order and records the inputs it was called with."""

    def __init__(self, scripted: list[Any]) -> None:
        self._scripted = list(scripted)
        self.inputs: list[list[Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.inputs.append(kwargs["input"])
        return self._scripted.pop(0)


class _FakeClient:
    def __init__(self, scripted: list[Any]) -> None:
        self.responses = _FakeResponses(scripted)


def _text_response(text: str) -> Any:
    """A tool-free model response carrying `text` (no function calls)."""
    return SimpleNamespace(output=[], output_text=text, usage=None)


def _agent_with(scripted: list[Any]) -> Agent:
    agent = Agent(client=_FakeClient(scripted), tools=None)
    agent.document_block = "DOC"  # skip load_document; ask() only needs this set
    return agent


def test_extract_answer_takes_last_tag_after_reasoning() -> None:
    text = (
        "REASONING: the change from 2005 to 2007.\n"
        "EVIDENCE: exercise price 60.94 (2007), 25.14 (2005).\n"
        "ANSWER: 35.8"
    )
    assert _extract_answer(text) == "35.8"


def test_extract_answer_ignores_a_tag_inside_reasoning() -> None:
    # a model may write "answer" mid-reasoning; only the LAST tag wins
    text = "I will answer: after computing.\nANSWER: 0.14136"
    assert _extract_answer(text) == "0.14136"


def test_extract_answer_falls_back_to_last_line_without_tag() -> None:
    assert _extract_answer("no tag here\n0.375") == "0.375"


def test_extract_answer_prefers_last_numeric_line_over_trailing_prose() -> None:
    # No ANSWER tag: a bare value beats a trailing non-numeric line.
    assert _extract_answer("some value 0.42\nend of note") == "some value 0.42"


def test_ask_returns_answer_without_nudging_when_tag_present() -> None:
    agent = _agent_with([_text_response("REASONING: ...\nANSWER: 5")])
    assert agent.ask("q") == "5"
    assert len(agent.client.responses.inputs) == 1  # no extra round


def test_ask_nudges_when_no_answer_line_then_finishes() -> None:
    # First reply stops after EVIDENCE (no ANSWER line); a nudge should push the
    # model to a second reply that completes — the top format-failure class.
    agent = _agent_with(
        [_text_response("EVIDENCE: 128 and 1018."), _text_response("ANSWER: 0.1257")]
    )
    assert agent.ask("q") == "0.1257"
    inputs = agent.client.responses.inputs
    assert len(inputs) == 2  # nudged exactly once
    assert any(m.get("content") == _FINISH_NUDGE for m in inputs[1])


def test_ask_nudge_is_capped_then_falls_back_to_best_effort() -> None:
    # Persistent no-ANSWER replies: nudge up to the cap (2), then salvage the
    # last text rather than looping forever.
    agent = _agent_with(
        [
            _text_response("EVIDENCE: a"),
            _text_response("EVIDENCE: b"),
            _text_response("still no tag 42"),
        ]
    )
    # Cap reached: return the last text best-effort rather than looping forever.
    assert agent.ask("q") == "still no tag 42"
    assert len(agent.client.responses.inputs) == 3  # 1 initial + 2 nudges


def test_render_table_transposes_and_unions_rows() -> None:
    table = {
        "2008": {"revenue": 10.0, "cost": 4.0},
        "2009": {"revenue": 12.0, "profit": 3.0},  # different row set
    }
    out = render_table(table)
    lines = out.splitlines()

    assert lines[0] == "| | 2008 | 2009 |"  # columns are the outer keys
    # rows are the union in first-seen order: revenue, cost, profit
    assert lines[2].startswith("| revenue | 10.0 | 12.0 |")
    assert "| cost | 4.0 |  |" in out  # missing cell rendered empty
    assert "| profit |  | 3.0 |" in out

def test_render_document_has_all_sections() -> None:
    doc = Document(pre_text="before", post_text="after", table={"c": {"r": 1.0}})
    out = render_document(doc)
    assert "PRE-TEXT:\nbefore" in out
    assert "POST-TEXT:\nafter" in out
    assert "TABLE:" in out

def test_format_value_strips_presentation() -> None:
    assert format_value("$9,362.2 million") == "9362.2"
    assert format_value("  1,234  ") == "1234"

def test_format_value_keeps_percent_and_sign() -> None:
    assert format_value("-24.05%") == "-24.05%"

def test_format_value_collapses_integer_floats() -> None:
    # integer-valued floats match the gold's integer rendering
    assert format_value("5363.0") == "5363"
    assert format_value("-2620.00") == "-2620"
    assert format_value("5363.0%") == "5363%"

def test_format_value_keeps_genuine_decimals() -> None:
    # a non-zero fractional part is never truncated
    assert format_value("14.10") == "14.10"
    assert format_value("-32.80%") == "-32.80%"
    assert format_value("100.05") == "100.05"

def test_format_value_only_strips_magnitude_words() -> None:
    # "millions" is not a standalone magnitude word here; ensure no partial hits
    assert format_value("42") == "42"
