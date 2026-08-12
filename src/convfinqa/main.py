"""Typer CLI for the ConvFinQA agent: `chat` one record, or `eval` a split."""

import typer
from rich import print as rich_print

from convfinqa.agent import guardrails, telemetry
from convfinqa.agent.core import Agent
from convfinqa.agent.dataset import get_record
from convfinqa.agent.eval import run_eval
from convfinqa.agent.exceptions import ConfigError
from convfinqa.agent.mcp_tools import MathTools

app = typer.Typer(
    name="convfinqa",
    help="Conversational financial QA over ConvFinQA records.",
    add_completion=True,
    no_args_is_help=True,
)


def _render_turn(answer: str, guard: guardrails.GuardrailResult) -> None:
    """Print the answer, deferring when a guardrail deems the value untrustworthy.

    Chat has no gold to fall back on, so `abstain` (ungrounded operand / insane
    number) surfaces the value as tentative and defers to a human rather than
    asserting it. Non-blocking flags (injection / PII) print as a caution.
    """
    if guard.abstain:
        rich_print(
            "[yellow]⚠ Low confidence — I couldn't ground this in the document, "
            "so I'd defer to a human.[/yellow]"
        )
        rich_print(f"[dim]{'; '.join(guard.reasons)}[/dim]")
        rich_print(f"[dim]Tentative value: {answer}[/dim]")
        return
    rich_print(f"[blue][bold]ConvFinQA Bot:[/bold] {answer}[/blue]")
    if guard.reasons:  # injection / PII cautions that don't force a defer
        rich_print(f"[yellow]⚠ {'; '.join(guard.reasons)}[/yellow]")


@app.command()
def chat(
    record_id: str = typer.Argument(..., help="ID of the record to chat about"),
) -> None:
    """Ask questions about a specific record"""
    telemetry.configure()  # no-op unless OTEL_ENABLED / OTLP endpoint is set
    try:
        record = get_record(record_id)
    except KeyError as exc:
        rich_print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from None

    with MathTools() as tools:
        try:
            agent = Agent(tools=tools)
        except ConfigError as exc:
            rich_print(f"[red]{exc}[/red]")
            raise typer.Exit(code=1) from None
        agent.load_document(record)
        rich_print(
            f"[green]Loaded record [bold]{record_id}[/bold]. "
            f"Ask a question (or 'exit').[/green]"
        )

        while True:
            message = input(">>> ")

            if message.strip().lower() in {"exit", "quit"}:
                break
            if not message.strip():
                continue

            with telemetry.tracer.start_as_current_span("agent.turn"):
                answer = agent.ask(message)
                guard = guardrails.evaluate_turn(
                    record.doc, message, answer, agent.last_program, agent.derived_values
                )
            _render_turn(answer, guard)
            agent.remember(message, answer)


def _fmt_taxonomy(taxonomy: dict[str, int]) -> str:
    """Render the lenient-failure taxonomy as a compact `kind=n` list."""
    return ", ".join(f"{k}={n}" for k, n in taxonomy.items()) or "none"


@app.command("eval")
def evaluate(
    limit: int = typer.Option(
        None, help="Cap number of records (safety valve for cost). Default: all."
    ),
    checkpoint_every: int = typer.Option(
        25, help="Flush partial results to disk every N records."
    ),
    concurrency: int = typer.Option(
        1, help="Records evaluated in parallel (one MCP session each)."
    ),
) -> None:
    """Evaluate the agent over dataset[DATASET_MODE] (official + lenient exec-acc)."""
    telemetry.configure()  # no-op unless OTEL_ENABLED / OTLP endpoint is set
    try:
        with telemetry.tracer.start_as_current_span("eval.run"):
            summary = run_eval(
                limit=limit, checkpoint_every=checkpoint_every, concurrency=concurrency
            )
    except ConfigError as exc:
        rich_print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from None
    # Program alignment only applies to the tool-calling path (scorable trace);
    # show it only when at least one turn was scored, else it is a misleading 0%.
    program_line = (
        f"[cyan]  program vs gold ({summary.num_program_scored} scored): "
        f"exact {summary.program_accuracy:.1%} · operand-selection "
        f"{summary.operand_accuracy:.1%}[/cyan]\n"
        if summary.num_program_scored
        else ""
    )
    rich_print(
        f"[green][bold]{summary.mode}[/bold] ({summary.model}) "
        f"over {summary.num_records} records, {summary.num_turns} turns "
        f"({summary.num_errors} failed):[/green]\n"
        f"[green]  official (exact 5dp, ratio, vs executed):  "
        f"{summary.num_official}/{summary.num_turns} "
        f"= [bold]{summary.official_accuracy:.1%}[/bold]  ← headline[/green]\n"
        f"[green]  lenient (5% tol + scale, vs executed):     "
        f"{summary.num_lenient}/{summary.num_turns} "
        f"= [bold]{summary.lenient_accuracy:.1%}[/bold][/green]\n"
        f"[cyan]  cascade — lenient acc | prev ✓ vs prev ✗: "
        f"{summary.conditional_accuracy['given_prev_correct']:.1%} vs "
        f"{summary.conditional_accuracy['given_prev_wrong']:.1%}[/cyan]\n"
        f"{program_line}"
        f"[cyan]  guardrails — grounding-fail {summary.grounding_fail_rate:.1%} · "
        f"would-abstain {summary.abstain_rate:.1%}[/cyan]\n"
        f"[cyan]  failure kinds: "
        f"{_fmt_taxonomy(summary.failure_taxonomy)}[/cyan]\n"
        f"[dim]tokens: {summary.input_tokens:,} in / "
        f"{summary.output_tokens:,} out[/dim]"
    )


if __name__ == "__main__":
    app()
