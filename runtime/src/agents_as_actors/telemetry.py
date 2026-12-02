"""OpenTelemetry export, built from the runtime's event bus.

The exporter is one more subscriber to the event bus, like the console, so the kernel and the agents
carry no tracing code of their own. It follows the OpenTelemetry GenAI semantic conventions, which
are still marked as in development. Each task becomes an ``invoke_agent`` span, each model call a
``chat`` span and each tool call an ``execute_tool`` span, and a sub-agent's span sits under the tool
call that started it. Failures, restarts, retries and reconciled side effects appear as span events,
so a trace shows where the runtime recovered as well as what the agent did.

Install the extra with ``pip install -e ".[otel]"``. The OTLP exporter reads the standard
``OTEL_EXPORTER_OTLP_ENDPOINT`` variable and defaults to ``http://localhost:4318``, which suits
Jaeger, Grafana Tempo, Arize Phoenix, Langfuse and other OTLP back ends.
"""
from __future__ import annotations

from opentelemetry import trace
from opentelemetry.trace import Span, SpanKind, Status, StatusCode

from .kernel import Event

ANNOTATED = {"failed", "restarted", "resumed", "escalated", "model_retry", "model_failover", "effect_unknown",
             "effect_confirmed", "effect_skipped", "spawn_refused", "dead_letter", "dropped", "budget", "compacted",
             "approval_requested", "approval_decided", "tainted", "quarantined"}


def tracer_provider(exporter: str = "otlp", service_name: str = "agents-as-actors"):
    """A tracer provider that sends spans over OTLP, or prints them to the console."""
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter, SimpleSpanProcessor

    provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
    if exporter == "otlp":
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    elif exporter == "console":
        provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))
    else:
        raise ValueError(f"unknown exporter {exporter!r}, use otlp or console")
    return provider


def _provider_and_model(provider: str) -> tuple[str, str]:
    if not provider:
        return "unknown", "unknown"
    if ":" not in provider:
        return "scripted", provider
    kind, rest = provider.split(":", 1)
    return ("openai" if kind == "openai-compatible" else kind), rest.split("@")[0]


class TelemetryExporter:
    def __init__(self, provider=None):
        self.tracer = (provider or trace.get_tracer_provider()).get_tracer("agents_as_actors")
        self.agents: dict[str, Span] = {}
        self.models: dict[tuple[str, object], Span] = {}
        self.tools: dict[tuple[str, str], Span] = {}
        self.paths: dict[str, str] = {}

    def __call__(self, event: Event) -> None:
        handler = getattr(self, f"_on_{event.kind}", None)
        if handler is not None:
            handler(event)
        if event.kind in ANNOTATED:
            self._annotate(event)

    def close(self) -> None:
        """Ends spans that are still open, as when the process stops before a task finishes."""
        for span in [*self.tools.values(), *self.models.values(), *self.agents.values()]:
            span.set_status(Status(StatusCode.ERROR, "interrupted before it finished"))
            span.end()
        self.tools.clear()
        self.models.clear()
        self.agents.clear()

    @staticmethod
    def _time(event: Event) -> int:
        return int(event.at * 1e9)

    def _start(self, name: str, parent: Span | None, event: Event, attributes: dict) -> Span:
        context = trace.set_span_in_context(parent) if parent is not None else None
        return self.tracer.start_span(name, context=context, kind=SpanKind.INTERNAL, start_time=self._time(event),
                                      attributes=attributes)

    def _agent_span(self, event: Event, resumed: bool = False) -> Span:
        task, agent = event.data["task"], event.data.get("agent", "coder")
        parent = None
        if "." in task:
            parent_task, call_id = task.rsplit(".", 1)
            parent = self.tools.get((parent_task, call_id)) or self.agents.get(parent_task)
        span = self._start(f"invoke_agent {agent}", parent, event, {
            "gen_ai.operation.name": "invoke_agent", "gen_ai.agent.name": agent, "gen_ai.conversation.id": task,
            "agents_as_actors.actor.path": event.path, "agents_as_actors.resumed": resumed})
        self.agents[task] = span
        self.paths[event.path] = task
        return span

    def _on_task_started(self, event: Event) -> None:
        self._agent_span(event)

    def _on_resumed(self, event: Event) -> None:
        if event.data["task"] not in self.agents:  # a new process picking up an unfinished task
            self._agent_span(event, resumed=True)

    def _on_model_call(self, event: Event) -> None:
        task = event.data["task"]
        span = self._start("chat", self.agents.get(task), event, {
            "gen_ai.operation.name": "chat", "gen_ai.agent.name": event.data.get("agent", "")})
        self.models[(task, event.data["step"])] = span

    def _on_model_reply(self, event: Event) -> None:
        span = self.models.pop((event.data["task"], event.data["step"]), None)
        if span is None:
            return
        provider, model = _provider_and_model(event.data.get("provider", ""))
        span.update_name(f"chat {model}")
        usage = event.data.get("usage") or {}
        span.set_attributes({
            "gen_ai.provider.name": provider, "gen_ai.request.model": model,
            "gen_ai.response.finish_reasons": [event.data.get("stop", "")],
            "gen_ai.usage.input_tokens": int(usage.get("input_tokens", 0)),
            "gen_ai.usage.output_tokens": int(usage.get("output_tokens", 0))})
        if event.data.get("error"):
            span.set_status(Status(StatusCode.ERROR, event.data["error"]))
        span.end(end_time=self._time(event))

    def _on_message(self, event: Event) -> None:
        role, task = event.data.get("role"), event.data.get("task", "")
        if role == "tool_call":
            tool = event.data.get("tool", "")
            span = self._start(f"execute_tool {tool}", self.agents.get(task), event, {
                "gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": tool,
                "gen_ai.tool.call.id": event.data.get("call_id", ""), "gen_ai.tool.type": "function"})
            self.tools[(task, event.data.get("call_id", ""))] = span
        elif role in ("tool_result", "tool_error"):
            span = self.tools.pop((task, event.data.get("call_id", "")), None)
            if span is None:
                return
            if role == "tool_error":
                span.set_status(Status(StatusCode.ERROR, event.detail[:200]))
            span.end(end_time=self._time(event))

    def _on_task_finished(self, event: Event) -> None:
        span = self.agents.pop(event.data["task"], None)
        if span is None:
            return
        status = event.data.get("status", "")
        span.set_attribute("agents_as_actors.task.status", status)
        if status != "done":
            span.set_status(Status(StatusCode.ERROR, event.detail[:200]))
        span.end(end_time=self._time(event))

    def _task_of(self, event: Event) -> str | None:
        if event.data.get("task"):
            return event.data["task"]
        key = event.data.get("key", "")
        if key:
            return key.split("/")[0]
        return self.paths.get(event.path)

    def _annotate(self, event: Event) -> None:
        task = self._task_of(event)
        span = self.agents.get(task) if task else None
        if span is None:
            return
        span.add_event(event.kind, {"agents_as_actors.actor.path": event.path, "agents_as_actors.detail": event.detail},
                       timestamp=self._time(event))
        if event.kind == "failed" and event.path == next((p for p, t in self.paths.items() if t == task), None):
            # The session's in-flight model and tool calls died with it.
            for key in [k for k in self.models if k[0] == task]:
                self._interrupt(self.models.pop(key), event)
            for key in [k for k in self.tools if k[0] == task]:
                self._interrupt(self.tools.pop(key), event)

    def _interrupt(self, span: Span, event: Event) -> None:
        span.set_status(Status(StatusCode.ERROR, f"interrupted, {event.detail}"))
        span.end(end_time=self._time(event))
