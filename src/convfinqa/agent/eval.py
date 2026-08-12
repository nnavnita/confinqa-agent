"""Batch evaluation of the agent against a dataset split.

Replays each record's gold `conv_questions` through a fresh Agent (one per
record, so context never leaks across conversations) and scores every turn on a
tolerance ladder against the numeric `executed_answers` truth — its steps
isolate presentation artefacts from genuine reasoning error:

  * official — the OFFICIAL ConvFinQA metric (exact 5-dp equality, ratio
              convention). The headline, comparable to published baselines; see
              `is_match_official` for the source-verified definition.
  * lenient — exec-accuracy with 5% relative tolerance AND ×100 scale
              forgiveness (tries pred as-is, ÷100, ×100). Looser than official.

Results (per-turn detail + summary) are written to `results/` as JSON.
"""

import json
import queue
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path

from opentelemetry.trace import Span
from pydantic import BaseModel

from convfinqa.agent import guardrails, telemetry, trace
from convfinqa.agent.config import get_settings
from convfinqa.agent.core import Agent
from convfinqa.agent.dataset import _load_split, get_mode
from convfinqa.agent.mcp_tools import MathTools
from convfinqa.agent.schema import ConvFinQARecord
from convfinqa.logger import get_logger

logger = get_logger(__name__)

# repo root is three levels up: eval.py → agent → convfinqa → src → root
RESULTS_DIR = Path(__file__).resolve().parents[3] / "results"

REL_TOL = 0.05  # 5% relative tolerance (grounded in FinChain ChainEval)
ABS_TOL = 1e-4  # absolute floor, also guards near-zero / div-by-zero golds


def _parse_number(value: str | float) -> float | None:
    """Parse a printed answer into a float, or None if non-numeric.

    Strips $/,/% and accounting parens. Note: `%` is only removed, NOT rescaled —
    scale handling is done by `is_match_lenient`, which tries both ratio and
    percent interpretations.
    """
    s = str(value).strip().lower()
    if s.startswith("(") and s.endswith(")"):
        s = "-" + s[1:-1]
    for ch in ("$", ",", "%", " "):
        s = s.replace(ch, "")
    try:
        return float(s)
    except ValueError:
        return None


def _str_to_num(value: str | float) -> float | None:
    """Port of FinQA's `str_to_num` (czyssrs/FinQA/code/evaluate/evaluate.py).

    Strips thousands separators; parses a plain float; and, crucially, divides by
    100 when a `%` sign is present. That last rule is what makes RATIO form the
    dataset's own convention: "14.1%" parses to 0.141, matching a ratio gold,
    while a bare "14.1" parses to 14.1 and (correctly) does NOT. Returns None for
    anything unparseable ("n/a"). (The `$` strip is a defensive addition over the
    original, which strips only commas; harmless, since our preds carry no `$`.)
    """
    text = str(value).strip().replace(",", "").replace("$", "")
    try:
        return float(text)
    except ValueError:
        if "%" in text:
            try:
                return float(text.replace("%", "")) / 100.0
            except ValueError:
                return None
        return None


def is_match_official(pred: str, gold_exe: str | float, rel_tol: float = 0.0) -> bool:
    """OFFICIAL ConvFinQA metric: `str_to_num` then exact `round(.,5)` equality.

    Verified against czyssrs/FinQA/code/evaluate/evaluate.py: `eval_program`
    rounds to 5 dp (line 188) then `evaluate_result` compares with bare `==`
    (line 444) — no tolerance and no scale forgiveness (the `±100` rescale of
    `is_match_lenient` is deliberately absent — ratio form is the spec, via
    `_str_to_num`). Categorical yes/no golds fall back to string match.

    `rel_tol` > 0 relaxes the exact test to a relative tolerance while keeping
    the official ratio convention. It is used ONLY as a diagnostic: at 1% it
    measures how much of the exact-vs-tolerant gap is the agent rounding its
    display output (e.g. "14.1%" → 0.141 vs a 0.14136 gold) rather than reasoning
    error — never as the headline.
    """
    g = str(gold_exe).strip().lower()
    if g in {"yes", "no"}:
        return pred.strip().lower() == g
    gold = _str_to_num(gold_exe)
    p = _str_to_num(pred)
    if gold is None or p is None:
        return False
    if rel_tol > 0.0:
        return abs(p - gold) <= max(rel_tol * abs(gold), ABS_TOL)
    return round(p, 5) == round(gold, 5)


def is_match_lenient(pred: str, gold_exe: float | str) -> bool:
    """LENIENT: execution accuracy against the numeric `executed_answers` truth.

    Mirrors how the published ConvFinQA baselines are scored — on the numeric
    answer, not the display string:
      * categorical golds ("yes"/"no") → string match;
      * numeric golds → accept if within 5% relative (or `ABS_TOL` absolute) of
        the gold, trying the prediction as-is AND rescaled by ×100 / ÷100 so a
        percentage (`14.1%` → 0.141) matches the raw ratio gold (0.14136), and
        vice-versa for the rows where `executed_answers` is already percent-scaled.
    """
    g = str(gold_exe).strip().lower()
    if g in {"yes", "no"}:
        return pred.strip().lower() == g

    gold = _parse_number(gold_exe)
    p = _parse_number(pred)
    if gold is None or p is None:
        return False

    tol = max(REL_TOL * abs(gold), ABS_TOL)
    return any(abs(cand - gold) <= tol for cand in (p, p / 100.0, p * 100.0))

FailureKind = str  # one of: "scale" | "sign" | "categorical" | "other"
SCALE_FACTORS = (10, 100, 1000, 0.1, 0.01, 0.001)

def _within(a: float, b: float) -> bool:
    """True if `a` is within the eval tolerance of `b` (same band as scoring).

    Uses the same REL_TOL/ABS_TOL as `is_match_lenient`, so a "scale" or "sign"
    match is judged exactly as strictly as a correct answer would be — the tag
    can never be looser than the pass/fail decision it explains.
    """
    return abs(a - b) <= max(REL_TOL * abs(b), ABS_TOL)


def classify_failure_kind(pred: str, gold_exe: str | float) -> FailureKind:
    """Bucket a LENIENT-failed turn by its turn-local error signature.

    Called only when `is_match_lenient` already returned False, so the prediction
    is genuinely wrong vs the numeric truth — this decides *how* it is wrong. Pure
    function of (pred, gold_exe): no cross-turn state, so the label is stable and
    re-derives identically on any stored run.

    Returns exactly one bucket, tested in this order:
      1. "categorical" — the gold is yes/no. Any miss here is a type mismatch (the
         model gave a number, or the wrong word), scored before the numeric path.
      2. "sign"        — right magnitude, flipped sign (|pred| ≈ |gold|, signs
         differ). Checked before scale: a sign flip is the more informative story
         and a sign error is never also a scale error under this magnitude test.
      3. "scale"       — right digits, wrong magnitude (pred ≈ gold × f for some
         f in SCALE_FACTORS): the thousands/millions/percent confusions.
      4. "other"       — none of the above: a genuine retrieval/operation error,
         also the fallback for anything unparseable or a zero gold/pred (where a
         multiplicative scale test is undefined).
    """
    if str(gold_exe).strip().lower() in {"yes", "no"}:
        return "categorical"

    gold, p = _parse_number(gold_exe), _parse_number(pred)
    if p is None and gold is not None:
        # numeric gold, non-numeric prediction (e.g. answered "yes") — a type error
        return "categorical"
    if gold is None or p is None or p == 0 or gold == 0:
        # unparseable, or a zero that makes the scale ratio undefined
        return "other"

    if _within(abs(p), abs(gold)) and (p < 0) != (gold < 0):
        return "sign"
    if any(_within(p, gold * f) for f in SCALE_FACTORS):
        return "scale"
    return "other"


# --- program alignment: does the model's computation match the gold program? ---
# The gold `turn_program` is a DSL string: comma-separated `op(a, b)` steps, with
# `#n` referring to an earlier step and `const_100` / `const_m1` for constants.
# The agent's tool trace is a comparable `op(a, b)=result; ...` string (parsed by
# the shared `trace` module), so we score that trace against gold — measuring
# whether the model chose the right operations and operands, not just landed the
# right final number. Pure-lookup turns (gold has no operator / agent produced no
# trace) score as N/A.

_PROG_OP = re.compile(r"\b(add|subtract|multiply|divide|greater|exp)\b")


def _gold_program_parts(gold: str) -> tuple[list[str], set[float]]:
    """(operator sequence, leaf operand set) of a gold DSL program.

    Constants become their value (`const_100` -> 100, `const_m1` -> -1); `#n`
    intermediate references are dropped, leaving only the literal document values
    the program consumes — the evidence-selection signal.
    """
    ops = _PROG_OP.findall(gold)
    cleaned = gold.replace("const_m1", "-1").replace("const_", "")
    cleaned = re.sub(r"#\d+", " ", cleaned)  # drop step references before pulling numbers
    return ops, trace.numbers(cleaned)


def _trace_parts(pred_trace: str) -> tuple[list[str], set[float]]:
    """(operator sequence, leaf operand set) of a tool-call trace.

    Operators are restricted to the gold DSL's op set (a `round` call is
    presentation, not computation); leaf operands are the trace's input args
    minus intermediates — see `trace.leaf_operands`.
    """
    return _PROG_OP.findall(pred_trace), trace.leaf_operands(pred_trace)


def score_program(gold: str, pred: str | None) -> tuple[bool | None, bool | None]:
    """Score a predicted program against gold: (program_match, operands_match).

    A component is None (not scorable, excluded from the metric) when the gold is a
    pure lookup (no operator) or the agent produced no tool trace (a lookup turn),
    so the metric reflects the computed turns where trace and gold are comparable.

    * operands_match — same set of leaf document values (evidence selection).
    * program_match  — operands match AND the operator multiset matches (full
      structural equivalence, order-insensitive).
    """
    g_ops, g_nums = _gold_program_parts(gold)
    if not g_ops or not pred:
        return None, None
    p_ops, p_nums = _trace_parts(pred)
    if not p_ops:  # pred carries no recognizable op() call — N/A
        return None, None
    operands_match = g_nums == p_nums
    return (operands_match and sorted(g_ops) == sorted(p_ops)), operands_match


class TurnResult(BaseModel):
    turn_index: int  # 0-based position in the dialogue (for depth/conditional stats)
    question: str
    gold: str  # the human conv_answers rendering (e.g. "14.1%")
    gold_exe: str  # the numeric executed_answers truth (e.g. "0.14136")
    pred: str
    correct_official: bool = False  # HEADLINE: official metric (exact 5dp, ratio) vs executed_answers
    correct_lenient: bool  # exec-acc (5% tol, scale-aware) vs executed_answers
    prev_correct: bool | None = None  # lenient result of the PRIOR turn (None on turn 0)
    failure_kind: FailureKind | None = None  # set only when correct_lenient is False
    gold_program: str = ""  # the gold DSL turn_program
    pred_program: str | None = None  # the model's program/tool-trace (None if it produced none)
    program_correct: bool | None = None  # ops+operands match gold; None when not scorable
    operands_correct: bool | None = None  # leaf operands match gold (evidence selection); None when N/A
    grounded: bool = True  # every leaf operand appears in the document (runtime guardrail)
    abstained: bool = False  # guardrail says defer rather than return (ungrounded / insane number)
    guardrail_reasons: list[str] = []  # human-readable guardrail findings, for audit

class RecordResult(BaseModel):
    record_id: str
    turns: list[TurnResult]
    error: str | None = None  # set if the record failed; turns will be partial/empty

class EvalSummary(BaseModel):
    mode: str
    model: str
    num_records: int
    num_turns: int
    num_official: int  # official metric (exact 5dp, ratio) vs executed_answers
    num_lenient: int  # exec-acc (5% tol, scale-aware) vs executed_answers
    num_errors: int
    official_accuracy: float  # headline, matches the official evaluator exactly
    lenient_accuracy: float  # exec-acc with 5% tol + scale forgiveness (looser)
    input_tokens: int
    output_tokens: int
    # --- diagnostics (all derived from per-turn results, so fully reproducible) ---
    num_program_scored: int  # turns where program alignment was scorable (tool-trace vs gold)
    program_accuracy: float  # ops+operands match gold, over scorable turns
    operand_accuracy: float  # leaf operands match gold (evidence selection), over scorable turns
    grounding_fail_rate: float  # fraction of turns with an ungrounded operand (label-free drift signal)
    abstain_rate: float  # fraction of turns the guardrail would defer to a human
    failure_taxonomy: dict[str, int]  # lenient-fail counts by turn-local kind
    conditional_accuracy: dict[str, float]  # P(turn ✓ | prev ✓) vs | prev ✗)
    depth_accuracy: dict[str, float]  # lenient accuracy bucketed by turn index
    records: list[RecordResult]

def _build_summary(
    mode: str,
    model: str,
    results: list[RecordResult],
    input_tokens: int,
    output_tokens: int,
) -> EvalSummary:
    """Derive aggregate metrics from the per-record results collected so far."""
    turns = [t for r in results for t in r.turns]
    num_turns = len(turns)
    num_official = sum(t.correct_official for t in turns)
    num_lenient = sum(t.correct_lenient for t in turns)
    num_errors = sum(1 for r in results if r.error is not None)
    prog = [t.program_correct for t in turns if t.program_correct is not None]
    ops = [t.operands_correct for t in turns if t.operands_correct is not None]
    num_ungrounded = sum(1 for t in turns if not t.grounded)
    num_abstained = sum(1 for t in turns if t.abstained)
    return EvalSummary(
        mode=mode,
        model=model,
        num_records=len(results),
        num_turns=num_turns,
        num_official=num_official,
        num_lenient=num_lenient,
        num_errors=num_errors,
        official_accuracy=(num_official / num_turns if num_turns else 0.0),
        lenient_accuracy=(num_lenient / num_turns if num_turns else 0.0),
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        num_program_scored=len(prog),
        program_accuracy=(sum(prog) / len(prog) if prog else 0.0),
        operand_accuracy=(sum(ops) / len(ops) if ops else 0.0),
        grounding_fail_rate=(num_ungrounded / num_turns if num_turns else 0.0),
        abstain_rate=(num_abstained / num_turns if num_turns else 0.0),
        failure_taxonomy=_failure_taxonomy(turns),
        conditional_accuracy=_conditional_accuracy(turns),
        depth_accuracy=_depth_accuracy(turns),
        records=results,
    )


def _rate(correct: int, total: int) -> float:
    """Accuracy as a fraction, guarding an empty bucket."""
    return correct / total if total else 0.0


def _failure_taxonomy(turns: list["TurnResult"]) -> dict[str, int]:
    """Count lenient failures by their turn-local `failure_kind`."""
    counts: dict[str, int] = {}
    for t in turns:
        if not t.correct_lenient and t.failure_kind is not None:
            counts[t.failure_kind] = counts.get(t.failure_kind, 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: -kv[1]))


def _conditional_accuracy(turns: list["TurnResult"]) -> dict[str, float]:
    """Lenient accuracy split by whether the PRIOR turn was correct.

    The reliable, defensible measure of cascade: a large `given_prev_wrong` <
    `given_prev_correct` gap is the propagation effect, without falsely claiming
    which turns depend on which. Turn-0 (no prior) is excluded.
    """
    buckets = {"given_prev_correct": [0, 0], "given_prev_wrong": [0, 0]}
    for t in turns:
        if t.prev_correct is None:
            continue
        key = "given_prev_correct" if t.prev_correct else "given_prev_wrong"
        buckets[key][0] += t.correct_lenient
        buckets[key][1] += 1
    return {k: _rate(c, n) for k, (c, n) in buckets.items()}


def _depth_accuracy(turns: list["TurnResult"]) -> dict[str, float]:
    """Lenient accuracy bucketed by turn index — the degradation curve.

    Later indices are pooled into a `6+` bucket so the tail is not dominated by a
    handful of very long dialogues.
    """
    buckets: dict[str, list[int]] = {}
    for t in turns:
        key = str(t.turn_index) if t.turn_index < 6 else "6+"
        b = buckets.setdefault(key, [0, 0])
        b[0] += t.correct_lenient
        b[1] += 1
    order = [*(str(i) for i in range(6)), "6+"]
    return {k: _rate(*buckets[k]) for k in order if k in buckets}

def _emit_turn_telemetry(
    span: Span,
    idx: int,
    model: str,
    latency_ms: float,
    tokens_in: int,
    tokens_out: int,
    official_ok: bool,
    guard: "guardrails.GuardrailResult",
) -> None:
    """Set span attributes and record metrics for one answered turn.

    Span attributes use the OTel GenAI convention (`gen_ai.*`) where one exists;
    metrics feed a dashboard / drift monitor without needing to parse logs.
    """
    span.set_attribute("gen_ai.request.model", model)
    span.set_attribute("gen_ai.usage.input_tokens", tokens_in)
    span.set_attribute("gen_ai.usage.output_tokens", tokens_out)
    span.set_attribute("convfinqa.turn_index", idx)
    span.set_attribute("convfinqa.correct_official", official_ok)
    span.set_attribute("convfinqa.grounded", guard.grounded)
    span.set_attribute("convfinqa.abstain", guard.abstain)

    attrs = {"model": model}
    telemetry.turn_latency.record(latency_ms, attrs)
    telemetry.llm_tokens.add(tokens_in, {**attrs, "direction": "input"})
    telemetry.llm_tokens.add(tokens_out, {**attrs, "direction": "output"})
    for kind, tripped in (
        ("ungrounded", not guard.grounded),
        ("abstain", guard.abstain),
        ("injection", guard.injection),
        ("pii", guard.pii),
    ):
        if tripped:
            telemetry.guardrail_trips.add(1, {"kind": kind})


def _run_record(
    record: ConvFinQARecord, tools: MathTools
) -> tuple[RecordResult, int, int]:
    """Evaluate one record's dialogue. Returns (result, input_tokens, output_tokens).

    A failure is captured on the result (not raised) so it never kills the run.
    Tokens are returned even on failure — the cost was still incurred.
    """
    agent = Agent(tools=tools)
    try:
        agent.load_document(record)
        turns: list[TurnResult] = []
        prev_correct: bool | None = None  # threads the prior turn's lenient result
        for idx, (question, gold, gold_exe, gold_prog) in enumerate(
            zip(
                record.dialogue.conv_questions,
                record.dialogue.conv_answers,
                record.dialogue.executed_answers,
                record.dialogue.turn_program,
                strict=True,
            )
        ):
            with telemetry.tracer.start_as_current_span("agent.turn") as span:
                tok0 = (agent.input_tokens, agent.output_tokens)
                t0 = time.perf_counter()
                pred = agent.ask(question)
                latency_ms = (time.perf_counter() - t0) * 1000.0
                pred_prog = agent.last_program  # the program/trace this turn produced
                agent.remember(question, pred)

                lenient = is_match_lenient(pred, gold_exe)
                official = is_match_official(pred, gold_exe)
                program_correct, operands_correct = score_program(gold_prog, pred_prog)
                guard = guardrails.evaluate_turn(
                    record.doc, question, pred, pred_prog, agent.derived_values
                )
                d_in = agent.input_tokens - tok0[0]
                d_out = agent.output_tokens - tok0[1]

                _emit_turn_telemetry(
                    span, idx, agent.model, latency_ms, d_in, d_out, official, guard,
                )
                turns.append(
                    TurnResult(
                        turn_index=idx,
                        question=question,
                        gold=str(gold),
                        gold_exe=str(gold_exe),
                        pred=pred,
                        correct_official=official,
                        correct_lenient=lenient,
                        prev_correct=prev_correct,
                        failure_kind=None if lenient else classify_failure_kind(pred, gold_exe),
                        gold_program=str(gold_prog),
                        pred_program=pred_prog,
                        program_correct=program_correct,
                        operands_correct=operands_correct,
                        grounded=guard.grounded,
                        abstained=guard.abstain,
                        guardrail_reasons=guard.reasons,
                    )
                )
                prev_correct = lenient
        result = RecordResult(record_id=record.id, turns=turns)
    except Exception as exc:  # isolate one record's failure
        logger.exception("%s FAILED: %s", record.id, exc)
        result = RecordResult(record_id=record.id, turns=[], error=str(exc))
    return result, agent.input_tokens, agent.output_tokens


def run_eval(
    mode: str | None = None,
    limit: int | None = None,
    checkpoint_every: int = 25,
    concurrency: int = 1,
) -> EvalSummary:
    """Run evaluation over `dataset[mode]` and return a summary.

    Records are independent, so they are evaluated across a pool of
    `concurrency` workers, each with its own MCP session (never shared
    concurrently). Resilient to per-record failures and checkpoints to a stable
    file every `checkpoint_every` completed records, so a crash mid-run does not
    lose completed work.

    Args:
        mode: Split override; falls back to `DATASET_MODE` when omitted.
        limit: Cap the number of records evaluated (safety valve for cost).
        checkpoint_every: Flush partial results to disk every N completions.
        concurrency: Number of records evaluated in parallel (>=1).
    """
    mode = mode or get_mode()
    records = list(_load_split(mode).values())
    if limit is not None:
        records = records[:limit]

    path = _results_path(mode)
    total = len(records)
    concurrency = max(1, concurrency)
    model = get_settings().agent_model

    # A bounded pool of MCP sessions handed out one-per-worker via a queue, so a
    # given session is never used by two workers at once.
    tool_pool = [MathTools().start() for _ in range(concurrency)]
    tools_q: queue.Queue[MathTools] = queue.Queue()
    for t in tool_pool:
        tools_q.put(t)

    results_by_idx: dict[int, RecordResult] = {}
    input_tokens = output_tokens = 0

    def task(idx: int, record: ConvFinQARecord) -> tuple[int, RecordResult, int, int]:
        tools = tools_q.get()
        try:
            result, itok, otok = _run_record(record, tools)
            return idx, result, itok, otok
        finally:
            tools_q.put(tools)

    def ordered() -> list[RecordResult]:
        return [results_by_idx[i] for i in sorted(results_by_idx)]

    try:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futures = [pool.submit(task, i, r) for i, r in enumerate(records)]
            done = 0
            for future in as_completed(futures):
                idx, result, itok, otok = future.result()
                results_by_idx[idx] = result
                input_tokens += itok
                output_tokens += otok
                done += 1
                logger.info(
                    "[%d/%d] %s: %d/%d lenient (%d official)%s",
                    done, total, result.record_id,
                    sum(t.correct_lenient for t in result.turns),
                    len(result.turns),
                    sum(t.correct_official for t in result.turns),
                    " (FAILED)" if result.error else "",
                )
                if done % checkpoint_every == 0:
                    _write_results(
                        _build_summary(
                            mode, model, ordered(), input_tokens, output_tokens
                        ),
                        path,
                    )
                    logger.info("checkpoint written at %d/%d", done, total)
    finally:
        for t in tool_pool:
            t.close()

    summary = _build_summary(mode, model, ordered(), input_tokens, output_tokens)
    _write_results(summary, path)
    return summary

def _results_path(mode: str) -> Path:
    """Timestamped results path, fixed once per run so checkpoints overwrite it."""
    RESULTS_DIR.mkdir(exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return RESULTS_DIR / f"eval_{mode}_{stamp}.json"

def _run_comment(summary: EvalSummary) -> str:
    """One-line self-description prepended to a results file."""
    return (
        f"{summary.model} | {summary.num_records} {summary.mode} records, "
        f"{summary.num_turns} turns | strategy: tools (agentic typed math tools)"
    )


def _write_results(summary: EvalSummary, path: Path) -> Path:
    """Persist the summary to `path` as JSON (atomic via a temp file).

    A human-readable `_comment` (model · #records · strategy) is prepended as the
    first key so a stored run is self-describing at a glance.
    """
    data = {"_comment": _run_comment(summary), **json.loads(summary.model_dump_json())}
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)
    logger.info("Wrote results to %s", path)
    return path
