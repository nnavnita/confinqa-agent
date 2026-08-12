"""Unit tests for the eval scorers and summary aggregation."""

from convfinqa.agent.eval import (
    RecordResult,
    TurnResult,
    _build_summary,
    classify_failure_kind,
    is_match_lenient,
    is_match_official,
    score_program,
)

# --- program alignment: tool trace vs gold turn_program ---------------------

def test_score_program_matches_operators_and_operands() -> None:
    gold = "subtract(60.94, 25.14), divide(#0, 25.14)"
    trace = "subtract(60.94, 25.14)=35.8; divide(35.8, 25.14)=1.42403"
    assert score_program(gold, trace) == (True, True)  # #0 result excluded as intermediate


def test_score_program_resolves_const_tokens() -> None:
    gold = "divide(3.8, 35.1), multiply(#0, const_100)"
    trace = "divide(3.8, 35.1)=0.10826; multiply(0.10826, 100)=10.82621"
    assert score_program(gold, trace) == (True, True)  # const_100 -> 100 matches the literal


def test_score_program_wrong_operand_flags_selection() -> None:
    gold = "subtract(129.05, 110.28)"
    trace = "subtract(109.54, 110.28)=-0.74"  # misread cell: 109.54 not 129.05
    program_ok, operands_ok = score_program(gold, trace)
    assert program_ok is False and operands_ok is False


def test_score_program_na_for_lookup_none_and_nontrace() -> None:
    assert score_program("60.94", "anything") == (None, None)  # gold pure lookup, no op
    assert score_program("subtract(1, 2)", None) == (None, None)  # no program produced
    assert score_program("subtract(1, 2)", "1 - 2") == (None, None)  # not a recognizable trace


# --- lenient: exec-acc vs executed_answers ---------------------------------

def test_lenient_scale_aware_percent_vs_ratio() -> None:
    # agent "14.1%" (-> 0.141) matches the raw ratio gold within 5%
    assert is_match_lenient("14.1%", 0.14136) is True
    # and the rows where executed_answers is already percent-scaled
    assert is_match_lenient("11.1%", 11.11111) is True

def test_lenient_within_relative_tolerance() -> None:
    # sloppy human gold truncated to 0dp; agent's precise answer still passes
    assert is_match_lenient("-32.8%", -0.3282) is True

def test_lenient_rejects_beyond_tolerance() -> None:
    assert is_match_lenient("20%", 0.14136) is False
    assert is_match_lenient("6.3", -6.3) is False  # sign error


def test_lenient_categorical_yes_no() -> None:
    assert is_match_lenient("yes", "yes") is True
    assert is_match_lenient("no", "yes") is False


# --- aggregation ------------------------------------------------------------

def test_build_summary_counts_and_accuracy() -> None:
    records = [
        RecordResult(
            record_id="a",
            turns=[
                TurnResult(
                    turn_index=0, question="q1", gold="1", gold_exe="1", pred="1",
                    correct_official=True, correct_lenient=True, prev_correct=None,
                ),
                # q2: correct ratio but rounded display ("14.1%" -> 0.141) fails
                # exact-5dp official against 0.14136, while lenient's tol accepts it
                TurnResult(
                    turn_index=1, question="q2", gold="14.1%", gold_exe="0.14136",
                    pred="14.1%", correct_official=False, correct_lenient=True,
                    prev_correct=True,
                ),
                TurnResult(
                    turn_index=2, question="q3", gold="2", gold_exe="2", pred="9",
                    correct_official=False, correct_lenient=False,
                    prev_correct=True, failure_kind="other",
                ),
                # q4 follows a WRONG prior (q3) yet recovers
                TurnResult(
                    turn_index=3, question="q4", gold="5", gold_exe="5", pred="5",
                    correct_official=True, correct_lenient=True, prev_correct=False,
                ),
            ],
        ),
        RecordResult(record_id="b", turns=[], error="boom"),
    ]
    summary = _build_summary("train", "m", records, input_tokens=100, output_tokens=20)

    assert summary.num_records == 2
    assert summary.num_turns == 4
    assert summary.num_official == 2  # q1, q4 (q2 lost to display rounding)
    assert summary.num_lenient == 3
    assert summary.num_errors == 1
    assert summary.official_accuracy == 2 / 4
    assert summary.lenient_accuracy == 3 / 4
    assert (summary.input_tokens, summary.output_tokens) == (100, 20)
    # diagnostics derived from the same per-turn results
    assert summary.failure_taxonomy == {"other": 1}
    # prev-correct bucket = {q2 ✓, q3 ✗} -> 0.5; prev-wrong bucket = {q4 ✓} -> 1.0
    assert summary.conditional_accuracy["given_prev_correct"] == 0.5
    assert summary.conditional_accuracy["given_prev_wrong"] == 1.0
    assert summary.depth_accuracy == {"0": 1.0, "1": 1.0, "2": 0.0, "3": 1.0}


def test_classify_failure_kind_buckets() -> None:
    assert classify_failure_kind("6.3", -6.3) == "sign"          # flipped sign
    assert classify_failure_kind("2.2", "2200.0") == "scale"     # ×1000 unit slip
    assert classify_failure_kind("18%", "yes") == "categorical"  # numeric vs yes/no
    assert classify_failure_kind("9", "2") == "other"            # genuine wrong value

def test_build_summary_no_turns_is_zero_accuracy() -> None:
    summary = _build_summary("train", "m", [], input_tokens=0, output_tokens=0)
    assert summary.official_accuracy == 0.0
    assert summary.lenient_accuracy == 0.0


def test_is_match_official_ratio_convention_and_precision() -> None:
    # ratio form is the spec: "%" is divided by 100 by str_to_num
    assert is_match_official("14.136%", "0.14136")      # exact ratio, via %/100
    assert is_match_official("0.14136", "0.14136")      # exact ratio, bare
    # display rounding fails EXACT official but passes at 1% tolerance
    assert not is_match_official("14.1%", "0.14136")
    assert is_match_official("14.1%", "0.14136", rel_tol=0.01)
    # bare number without "%" is NOT rescaled by official (unlike lenient)
    assert not is_match_official("14.136", "0.14136")
    # no scale forgiveness: ×100 slip stays wrong even at 1% tol
    assert not is_match_official("61.3", "0.613", rel_tol=0.01)
    # categorical falls back to string match
    assert is_match_official("yes", "yes")
    assert not is_match_official("no", "yes")
