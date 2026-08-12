"""A conversational agent for answering questions about one ConvFinQA record.

Lifecycle:
    agent = Agent()
    agent.load_document(record)      # pins the doc into the agent's context
    answer = agent.ask(question)     # answers using doc + prior turns
    agent.remember(question, answer) # appends a long-form statement to context

The agent holds the document as a single pinned context block and accumulates
one declarative statement per answered turn, so later questions that refer back
("what about in 2008?", "the difference?") have explicit antecedents.
"""

import json
import re
from typing import Any

from openai import OpenAI

from convfinqa.agent.config import Settings, get_settings
from convfinqa.agent.exceptions import ConfigError
from convfinqa.agent.guardrails import magnitudes
from convfinqa.agent.mcp_tools import MathTools
from convfinqa.agent.prompts import TOOLS_SYSTEM_PROMPT
from convfinqa.agent.schema import ConvFinQARecord, Document
from convfinqa.logger import get_logger

logger = get_logger(__name__)


def build_client(settings: Settings) -> OpenAI:
    """OpenAI client with a per-call timeout + retries; fails fast if key is unset."""
    if not settings.openai_api_key:
        raise ConfigError(
            "OPENAI_API_KEY is not set. Add it to your .env (see .env.example)."
        )
    return OpenAI(
        api_key=settings.openai_api_key,
        timeout=settings.request_timeout,
        max_retries=settings.max_retries,
    )

def render_table(table: dict[str, dict[str, float | str | int]]) -> str:
    """Render the column-major table as a markdown grid.

    The dataset stores tables as `{column: {row: value}}`. Rows are the union
    of inner keys across all columns (preserving first-seen order).
    """
    columns = list(table)
    rows: list[str] = []
    for col in columns:
        for row in table[col]:
            if row not in rows:
                rows.append(row)

    header = "| | " + " | ".join(columns) + " |"
    sep = "| --- " * (len(columns) + 1) + "|"
    lines = [header, sep]
    for row in rows:
        cells = [str(table[col].get(row, "")) for col in columns]
        lines.append(f"| {row} | " + " | ".join(cells) + " |")
    return "\n".join(lines)

def render_document(doc: Document) -> str:
    """Flatten a Document into a single text block for the model."""
    return (
        f"PRE-TEXT:\n{doc.pre_text}\n\n"
        f"TABLE:\n{render_table(doc.table)}\n\n"
        f"POST-TEXT:\n{doc.post_text}"
    )

_MAGNITUDE_WORDS = re.compile(r"\b(?:million|billion|trillion|thousand)\b", re.IGNORECASE)
# An integer-valued float: whole part + a fractional part that is ALL zeros,
# e.g. "5363.0" or "-2620.00" (also before a "%"). Not "14.10" (frac not all 0).
_INTEGER_FLOAT = re.compile(r"(?<!\d)(-?\d+)\.0+\b")
# The final tagged answer line, e.g. "ANSWER: 0.14136". Reasoning-first prompts
# emit free-form working THEN this tag; we score only what follows it.
_ANSWER_TAG = re.compile(r"answer\s*:\s*(.+)", re.IGNORECASE)

# When the model returns text with no `ANSWER:` line, it stopped early (often
# after EVIDENCE) or refused — the top format-failure class on train. We push it
# to finish rather than scoring the incomplete prose, capped so a stuck turn
# can't burn the whole tool budget.
_MAX_NUDGES = 2
_FINISH_NUDGE = (
    "You did not output a final answer. If any arithmetic is needed, call the "
    "math tools now, then end with exactly 'ANSWER: <value>' on the last line. "
    "Do not reply that the value cannot be determined."
)


def _extract_answer(text: str) -> str:
    """Pull the final `ANSWER:` value out of a reasoning-first response.

    The prompt asks the model to reason first (free-form) and end with
    `ANSWER: <value>` — Tam et al. (2024) show forcing the answer before the
    reasoning collapses accuracy, so structure lives only at the final boundary.
    Takes the LAST tag match (a model may write "ANSWER:" inside its reasoning),
    and falls back to the last non-empty line if the tag is missing, so a
    formatting slip degrades gracefully rather than scoring blank.
    """
    matches = _ANSWER_TAG.findall(text)
    if matches:
        return str(matches[-1]).strip()
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return text.strip()
    # No tag: the model broke the output contract. Prefer the last line that
    # carries a number (a value beats a trailing prose line); else last line.
    numeric = [ln for ln in lines if re.search(r"\d", ln)]
    return (numeric or lines)[-1]

def format_value(answer: str) -> str:
    """Strip presentation noise from a final answer, leaving a bare value.

    Deterministically removes currency symbols, thousands separators, and
    magnitude words (e.g. "million") that an exact-match scorer would otherwise
    reject — so correct presentation no longer relies on the model following
    the prompt. Also collapses integer-valued floats ("5363.0" -> "5363") to
    match the gold's integer rendering. Does NOT rescale (the model answers in
    the document's own scale; this only cleans presentation) and leaves the %
    sign and any genuine decimals intact.
    """
    cleaned = _MAGNITUDE_WORDS.sub("", answer)
    cleaned = cleaned.replace("$", "").replace(",", "")
    cleaned = _INTEGER_FLOAT.sub(r"\1", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


class Agent:
    """Stateful conversational agent scoped to a single document."""

    def __init__(
        self,
        model: str | None = None,
        client: OpenAI | None = None,
        tools: MathTools | None = None,
    ) -> None:
        settings = get_settings()
        self.model: str = model or settings.agent_model
        # A caller-supplied client (e.g. a test double) skips key validation.
        self.client = client or build_client(settings)
        self.tools = tools
        self.system_prompt = TOOLS_SYSTEM_PROMPT
        self._temperature = settings.temperature
        self._seed = settings.seed
        self._reasoning_effort = settings.reasoning_effort
        self._max_tool_rounds = settings.max_tool_rounds
        self.document_block: str | None = None
        self.statements: list[str] = []
        # Tool-trace for the CURRENT turn, stashed by `ask` so `remember` can
        # thread it into history as a (Q, PROGRAM, ANSWER) triple — program
        # history resolves anaphora ("that change") better than prose history
        # (per ConvFinQA's ablation). None for pure-lookup turns (no arithmetic).
        self._last_program: str | None = None
        # Magnitudes of every tool RESULT produced so far this conversation. Fed
        # to the grounding guardrail as valid provenance, so a value derived in an
        # earlier turn grounds an operand that reuses it in a later turn.
        self.derived_values: set[float] = set()
        self.input_tokens = 0
        self.output_tokens = 0

    @property
    def last_program(self) -> str | None:
        """The tool-trace the model produced for the most recent `ask`.

        A canonical `op(a, b)=result; ...` string, or None for a pure-lookup turn
        (no arithmetic). Read by the eval harness to score program alignment
        against the gold `turn_program`.
        """
        return self._last_program

    def load_document(self, record: ConvFinQARecord) -> None:
        """Load a record's document into the agent's initial context."""
        self.document_block = render_document(record.doc)
        self.statements = []
        self.derived_values = set()
        logger.info("Loaded document for record %s", record.id)

    def _messages(self, question: str) -> list[dict[str, Any]]:
        """Assemble the message list: system + doc + prior facts + question."""
        if self.document_block is None:
            raise RuntimeError("Call load_document() before ask().")

        context = f"DOCUMENT:\n{self.document_block}"
        if self.statements:
            context += "\n\nCONVERSATION SO FAR:\n" + "\n".join(
                f"- {s}" for s in self.statements
            )
        return [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": context},
            {"role": "user", "content": f"Question: {question}"},
        ]

    def ask(self, question: str) -> str:
        """Answer a question using the document, CONVERSATION SO FAR, and tools.

        Uses the Responses API so a reasoning model can both reason and call the
        math tools. Runs a tool loop: the model may request arithmetic ops,
        which run on the MCP server and are fed back, until it returns a final
        answer with no further tool calls. A response that carries no `ANSWER:`
        line (stopped early / refused) is nudged to finish, up to `_MAX_NUDGES`.
        """
        input_items: list[Any] = self._messages(question)
        tools = self.tools.responses_schemas() if self.tools else None
        trace: list[str] = []  # tool calls this turn, for program-carrying history
        nudges = 0

        for _ in range(self._max_tool_rounds):
            kwargs: dict[str, Any] = {"model": self.model, "input": input_items}
            if tools:
                kwargs["tools"] = tools
            if self._reasoning_effort is not None:
                kwargs["reasoning"] = {"effort": self._reasoning_effort}
            if self._temperature is not None:
                kwargs["temperature"] = self._temperature
            if self._seed is not None:
                kwargs["seed"] = self._seed
            response = self.client.responses.create(**kwargs)

            usage = response.usage
            if usage is not None:
                self.input_tokens += usage.input_tokens
                self.output_tokens += usage.output_tokens

            calls = [item for item in response.output if item.type == "function_call"]
            if not calls:
                text = (response.output_text or "").strip()
                # No `ANSWER:` line means the model stopped short of the output
                # contract; nudge it to complete rather than scoring the prose.
                if not _ANSWER_TAG.search(text) and nudges < _MAX_NUDGES:
                    nudges += 1
                    input_items += response.output
                    input_items.append({"role": "user", "content": _FINISH_NUDGE})
                    logger.info("nudge %d (no ANSWER line) for: %s", nudges, question)
                    continue
                answer = format_value(_extract_answer(text))
                self._last_program = "; ".join(trace) or None
                logger.info("Q: %s -> A: %s", question, answer)
                return answer

            # Preserve all output items (reasoning + function_call) before results.
            input_items += response.output
            for fc in calls:
                args = json.loads(fc.arguments or "{}")
                result = self.tools.call(fc.name, args)  # type: ignore[union-attr]
                trace.append(f"{fc.name}({', '.join(f'{v}' for v in args.values())})={result}")
                self.derived_values |= magnitudes(result)  # provenance for later turns
                logger.info("tool %s(%s) -> %s", fc.name, args, result)
                input_items.append(
                    {
                        "type": "function_call_output",
                        "call_id": fc.call_id,
                        "output": result,
                    }
                )

        raise RuntimeError(
            f"Exceeded {self._max_tool_rounds} tool rounds for: {question!r}"
        )

    def remember(self, question: str, answer: str) -> None:
        """Append the answered turn to context as a long-form statement."""
        statement = self._to_statement(question, answer)
        self.statements.append(statement)
        logger.info("Remembered: %s", statement)

    def _to_statement(self, question: str, answer: str) -> str:
        """Convert a (question, answer) turn into a memory statement.

        Keeps the raw question text (so later ellipsis turns like "what about in
        2008?" have an antecedent in CONVERSATION SO FAR). When the turn produced
        a program/tool-trace (`self._last_program`, set by `ask`), thread it in as
        a (Q, PROGRAM, ANSWER) triple: an anaphoric turn resolves "that change"
        against the prior PROGRAM rather than a bare number. Pure-lookup and
        single-call turns have no program and fall back to Q/A prose.
        """
        if self._last_program:
            return f"Q: {question}\n  PROGRAM: {self._last_program}\n  ANSWER: {answer}"
        return f"Q: {question} A: {answer}"
