"""Telemetry is a no-op until enabled, and emits real spans once a provider is
installed. We do not call `configure()` here (it would need env + an OTLP
endpoint); instead we install an in-memory provider, the same rebind mechanism
`configure()` relies on."""

from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from convfinqa.agent import telemetry


def test_configure_is_noop_without_env(monkeypatch) -> None:
    for var in ("OTEL_ENABLED", "OTEL_EXPORTER_OTLP_ENDPOINT"):
        monkeypatch.delenv(var, raising=False)
    telemetry._configured = False
    assert telemetry.configure() is False  # nothing installed, export stays off


def test_tracer_emits_nested_spans_with_a_provider() -> None:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    trace.set_tracer_provider(provider)

    with telemetry.tracer.start_as_current_span("agent.turn"):
        with telemetry.tracer.start_as_current_span("tool.call") as t:
            t.set_attribute("tool.name", "divide")
        telemetry.tool_calls.add(1, {"tool": "divide"})

    names = {s.name for s in exporter.get_finished_spans()}
    assert {"agent.turn", "tool.call"} <= names
