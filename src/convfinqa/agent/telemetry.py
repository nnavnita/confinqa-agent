"""OpenTelemetry instrumentation — traces + metrics for the agent.

Design: the OTel *API* is a no-op until a *provider* is installed, so importing
this module and calling `tracer.start_as_current_span(...)` costs nothing until
`configure()` wires up the SDK. `configure()` only does so when telemetry is
explicitly enabled (env `OTEL_ENABLED=true` or an `OTEL_EXPORTER_OTLP_ENDPOINT`
is set), so tests and offline eval runs pay zero overhead and need no collector.

Spans nest `eval.run` -> `agent.turn` -> `tool.call`; turn attributes use the
OTel GenAI semantic-convention keys (`gen_ai.*`) where they exist. Metrics cover
latency, tokens, tool calls, and guardrail trips so a dashboard / drift monitor
can read them without parsing logs.
"""

import os

from opentelemetry import metrics, trace

SERVICE_NAME = "convfinqa-agent"

# API handles — no-op until `configure()` installs providers. Safe to import and
# call anywhere; instruments created here bind to whatever provider is active.
tracer = trace.get_tracer(SERVICE_NAME)
_meter = metrics.get_meter(SERVICE_NAME)

turn_latency = _meter.create_histogram(
    "convfinqa.turn.latency", unit="ms", description="Wall time per answered turn"
)
llm_tokens = _meter.create_counter(
    "convfinqa.llm.tokens", unit="1", description="LLM tokens (attribute: direction)"
)
tool_calls = _meter.create_counter(
    "convfinqa.tool.calls", unit="1", description="MCP math tool invocations"
)
guardrail_trips = _meter.create_counter(
    "convfinqa.guardrail.trips", unit="1", description="Guardrail failures (attribute: kind)"
)

_configured = False


def _enabled() -> bool:
    """Telemetry export is on if explicitly enabled or an OTLP endpoint is set."""
    return (
        os.getenv("OTEL_ENABLED", "").strip().lower() in {"1", "true", "yes"}
        or bool(os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT"))
    )


def configure() -> bool:
    """Install SDK trace + metric providers with an OTLP (and optional console)
    exporter. Idempotent and safe to call at every entry point; a no-op (leaving
    the API no-op) unless telemetry is enabled. Returns whether export is active.

    Reads standard OTel env vars — `OTEL_EXPORTER_OTLP_ENDPOINT`,
    `OTEL_EXPORTER_OTLP_HEADERS`, etc. — so the collector is configured the same
    way as any other OTel service. `OTEL_CONSOLE=true` also mirrors to stdout.
    """
    global _configured
    if _configured or not _enabled():
        return _configured
    # Imported lazily so the SDK is only touched when telemetry is actually on.
    from opentelemetry.exporter.otlp.proto.http.metric_exporter import (
        OTLPMetricExporter,
    )
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.metrics import MeterProvider
    from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter

    resource = Resource.create({"service.name": SERVICE_NAME})

    tp = TracerProvider(resource=resource)
    tp.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    if os.getenv("OTEL_CONSOLE", "").strip().lower() in {"1", "true", "yes"}:
        tp.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))
    trace.set_tracer_provider(tp)

    reader = PeriodicExportingMetricReader(OTLPMetricExporter())
    metrics.set_meter_provider(MeterProvider(resource=resource, metric_readers=[reader]))

    _configured = True
    return True
