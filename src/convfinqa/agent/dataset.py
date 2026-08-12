"""Load the ConvFinQA dataset and fetch a single record by id.

The split ("train" / "dev") is controlled by the `DATASET_MODE` env var so the
same CLI can be pointed at either split without a code change.
"""

import json
import os
from functools import cache
from pathlib import Path

from dotenv import load_dotenv

from convfinqa.agent.schema import ConvFinQARecord

load_dotenv()

# repo root is three levels up: dataset.py → agent → convfinqa → src → root
DATA_PATH = Path(__file__).resolve().parents[3] / "data" / "convfinqa_dataset.json"
VALID_MODES = {"train", "dev"}

def get_mode() -> str:
    """Return the active split from `DATASET_MODE` (defaults to "train")."""
    mode = os.getenv("DATASET_MODE", "train").strip().lower()
    if mode not in VALID_MODES:
        raise ValueError(
            f"DATASET_MODE must be one of {sorted(VALID_MODES)}, got {mode!r}"
        )
    return mode

@cache
def _load_split(mode: str) -> dict[str, ConvFinQARecord]:
    """Load one split and index it by record id.

    Cached so the 20MB JSON is parsed at most once per split per process.
    """
    with DATA_PATH.open() as f:
        raw = json.load(f)

    if mode not in raw:
        raise KeyError(f"Split {mode!r} not found; available: {sorted(raw)}")

    return {rec["id"]: ConvFinQARecord.model_validate(rec) for rec in raw[mode]}

def get_record(record_id: str, mode: str | None = None) -> ConvFinQARecord:
    """Fetch a single record by id from `dataset[mode]`.

    Args:
        record_id: The record id, e.g. `"Single_JKHY/2009/page_28.pdf-3"`.
        mode: Split override; falls back to `DATASET_MODE` when omitted.
    """
    mode = mode or get_mode()
    records = _load_split(mode)
    try:
        return records[record_id]
    except KeyError:
        raise KeyError(
            f"Record {record_id!r} not found in {mode!r} split "
            f"({len(records)} records)."
        ) from None
