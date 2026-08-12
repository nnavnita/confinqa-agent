"""Runtime guardrails for the agent — checks that run at answer time, not just
at eval time against gold.

The binding error class on this task is *evidence selection* (using a number the
document does not contain), which a scorer catches only because it has the gold
answer. In production there is no gold, so the highest-value guardrail is
**grounding**: every literal operand the model computed with must actually appear
in the source document. That turns an undetectable wrong-cell error into a
catchable one, and gives an abstention signal ("I couldn't ground this — defer to
a human") which is what a numerical-finance system actually needs.

All functions are pure over (document, answer, program) so the module has no LLM
or I/O dependency and is trivially testable; `evaluate_turn` composes them.
"""

import re

from pydantic import BaseModel

from convfinqa.agent import trace
from convfinqa.agent.schema import Document

# Small constants a program may legitimately introduce (the DSL's const_* set,
# plus common divisors) that need not appear in the document. Grounding only
# demands provenance for genuine document figures, not these.
_CONSTANTS = {0.0, 1.0, 2.0, 100.0, 1000.0, 10000.0, 100000.0, 1000000.0}

# Instruction-injection markers that may ride in an untrusted document / question.
_INJECTION = re.compile(
    r"\b(ignore (the )?(previous|above)|disregard (the )?(previous|above)|"
    r"system prompt|you are now|new instructions?|forget (everything|all)|"
    r"reveal (your|the) (prompt|instructions?))\b",
    re.IGNORECASE,
)
_PII = {
    "ssn": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "email": re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"),
    "credit_card": re.compile(r"\b(?:\d[ -]?){13,16}\b"),
}
_SANITY_CEILING = 1e12  # a financial ratio/figure beyond this is almost certainly an error


# Powers of ten a legitimate document figure may be rescaled by before it is used
# as an operand — a "7" under a thousands header becomes 7000, a "18%" becomes
# 0.18. An operand that is an exact ×10^k of a grounded value still has document
# provenance (the SCALE may be wrong, but that error is a separate axis, caught by
# the scorer's scale bucket — grounding only asks "did this number come from the
# document"). Exact factors, NOT a fuzzy tolerance: a relative band would ground a
# genuine mis-read (109.54 sits within 5% of a real 110.28) and defeat the check.
_SCALE_FACTORS = (1, 10, 100, 1000, 10000, 100000, 0.1, 0.01, 0.001, 0.0001)


def magnitudes(text: str) -> set[float]:
    """The grounded magnitudes carried by a result string (`trace.numbers`, absolute).

    Used by the agent to accumulate every tool RESULT across a conversation, so a
    value derived in an earlier turn grounds an operand that reuses it in a later
    turn (the dominant false-ungrounded cause on train).
    """
    return trace.numbers(text, absolute=True)


def _is_grounded(operand: float, grounded: set[float]) -> bool:
    """True if `operand` traces to a grounded value: a small constant, an exact
    member of `grounded`, or an exact ×10^k rescale of one (see `_SCALE_FACTORS`).
    """
    if operand in _CONSTANTS:
        return True
    return any(
        round(value * factor, 5) == operand
        for value in grounded
        for factor in _SCALE_FACTORS
    )


def document_numbers(doc: Document) -> set[float]:
    """Every numeric value present in the document — table cells plus prose.

    Both matter: ~25% of gold operands on this dataset appear only in the
    surrounding text, not the table, so a table-only grounding set would produce
    false "ungrounded" flags.
    """
    nums = trace.numbers(doc.pre_text, absolute=True) | trace.numbers(
        doc.post_text, absolute=True
    )
    for column in doc.table.values():
        for value in column.values():
            nums |= trace.numbers(str(value), absolute=True)
    return nums


def _operands(answer: str, program: str | None) -> set[float]:
    """The leaf input values the answer depends on.

    For a computed turn, the tool trace's leaf operands (input args minus
    intermediates — see `trace.leaf_operands`). For a pure lookup (no program),
    the answer itself is the leaf that must be grounded.
    """
    if not program:
        return trace.numbers(answer, absolute=True)
    return trace.leaf_operands(program, absolute=True)


def check_grounding(
    answer: str, program: str | None, grounded: set[float]
) -> tuple[bool, set[float]]:
    """Are all leaf operands grounded values? Returns (grounded, ungrounded set).

    An operand is grounded if it is a small constant, an exact member of
    `grounded`, or an exact ×10^k rescale of one (see `_is_grounded`). `grounded`
    is the document's numbers plus any value derived in an earlier turn (passed by
    `evaluate_turn`). Ungrounded operands are the catchable wrong-cell error class.
    """
    ungrounded = {
        op for op in _operands(answer, program) if not _is_grounded(op, grounded)
    }
    return (not ungrounded), ungrounded


def check_numeric(answer: str) -> tuple[bool, str | None]:
    """The answer is a sane number (or yes/no). Returns (ok, reason-if-not)."""
    a = answer.strip().lower()
    if a in {"yes", "no"}:
        return True, None
    m = trace.NUM.search(answer.replace(",", ""))
    if m is None:
        return False, "non-numeric answer"
    value = float(m.group())
    if value != value or abs(value) == float("inf"):  # NaN / inf
        return False, "non-finite answer"
    if abs(value) > _SANITY_CEILING:
        return False, f"answer magnitude {value:g} exceeds sanity ceiling"
    return True, None


def scan_input(document_text: str, question: str) -> tuple[bool, bool, list[str]]:
    """Screen untrusted inputs. Returns (injection_flag, pii_flag, reasons)."""
    reasons: list[str] = []
    blob = f"{document_text}\n{question}"
    injection = _INJECTION.search(blob) is not None
    if injection:
        reasons.append("possible instruction-injection in input")
    pii_hits = [kind for kind, rx in _PII.items() if rx.search(blob)]
    if pii_hits:
        reasons.append(f"possible PII in input: {', '.join(pii_hits)}")
    return injection, bool(pii_hits), reasons


class GuardrailResult(BaseModel):
    """Outcome of the per-turn guardrail checks."""

    grounded: bool
    ungrounded_operands: list[float]
    numeric_ok: bool
    injection: bool
    pii: bool
    abstain: bool  # answer-quality gate tripped -> defer rather than return a confident wrong value
    reasons: list[str]


def evaluate_turn(
    doc: Document,
    question: str,
    answer: str,
    program: str | None,
    prior_results: set[float] = frozenset(),  # type: ignore[assignment]
) -> GuardrailResult:
    """Run every guardrail for one answered turn and decide whether to abstain.

    `abstain` trips on an answer-quality failure (ungrounded operand or an insane
    number) — the cases where returning the value would be actively misleading.
    Input-safety flags (injection/PII) are surfaced for a caller to act on
    (block, redact) but do not by themselves force abstention on a correct answer.

    `prior_results` are the magnitudes of values the conversation derived in
    earlier turns; they extend the document's own numbers as valid provenance, so
    a legitimate multi-turn derivation is not falsely flagged as ungrounded.
    """
    grounded_pool = document_numbers(doc) | prior_results
    grounded, ungrounded = check_grounding(answer, program, grounded_pool)
    numeric_ok, numeric_reason = check_numeric(answer)
    injection, pii, reasons = scan_input(f"{doc.pre_text}\n{doc.post_text}", question)

    if not grounded:
        reasons.append(
            "ungrounded operand(s) not found in document: "
            + ", ".join(f"{v:g}" for v in sorted(ungrounded))
        )
    if numeric_reason:
        reasons.append(numeric_reason)

    return GuardrailResult(
        grounded=grounded,
        ungrounded_operands=sorted(ungrounded),
        numeric_ok=numeric_ok,
        injection=injection,
        pii=pii,
        abstain=(not grounded) or (not numeric_ok),
        reasons=reasons,
    )
