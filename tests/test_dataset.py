"""Unit tests for dataset loading.

`get_mode` is pure env parsing. `get_record` reads the committed dataset file,
so those tests are marked `data` and can be deselected with `-m 'not data'`.
"""

import pytest

from convfinqa.agent.dataset import get_mode, get_record
from convfinqa.agent.schema import ConvFinQARecord

# A record known to exist in the train split.
_KNOWN_ID = "Single_JKHY/2009/page_28.pdf-3"

def test_get_mode_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DATASET_MODE", raising=False)
    assert get_mode() == "train"

def test_get_mode_normalizes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATASET_MODE", "  DEV ")
    assert get_mode() == "dev"

def test_get_mode_invalid_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATASET_MODE", "test")
    with pytest.raises(ValueError):
        get_mode()

@pytest.mark.data
def test_get_record_by_id() -> None:
    rec = get_record(_KNOWN_ID, mode="train")
    assert isinstance(rec, ConvFinQARecord)
    assert rec.id == _KNOWN_ID
    assert rec.dialogue.conv_questions  # non-empty

@pytest.mark.data
def test_get_record_missing_raises() -> None:
    with pytest.raises(KeyError):
        get_record("does/not/exist.pdf-999", mode="train")
