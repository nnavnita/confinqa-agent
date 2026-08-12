"""Unit tests for the ConvFinQA Pydantic schema."""

import pytest
from pydantic import ValidationError

from convfinqa.agent.schema import ConvFinQARecord

_SAMPLE = {
    "id": "Single_X/2009/page_1.pdf-1",
    "doc": {"pre_text": "p", "post_text": "q", "table": {"2009": {"rev": 1.0}}},
    "dialogue": {
        "conv_questions": ["q1"],
        "conv_answers": ["1"],
        "turn_program": ["1"],
        "executed_answers": [1.0],
        "qa_split": [False],
    },
    "features": {
        "num_dialogue_turns": 1,
        "has_type2_question": False,
        "has_duplicate_columns": False,
        "has_non_numeric_values": False,
    },
}

def test_valid_record_round_trips() -> None:
    rec = ConvFinQARecord.model_validate(_SAMPLE)
    assert rec.id == _SAMPLE["id"]
    assert rec.doc.table["2009"]["rev"] == 1.0
    assert rec.dialogue.conv_questions == ["q1"]

def test_missing_required_field_raises() -> None:
    bad = {k: v for k, v in _SAMPLE.items() if k != "dialogue"}
    with pytest.raises(ValidationError):
        ConvFinQARecord.model_validate(bad)
