import asyncio

import pytest

pytest.importorskip("opentelemetry.sdk")

from opentelemetry.sdk.trace import TracerProvider  # noqa: E402
from opentelemetry.sdk.trace.export import SimpleSpanProcessor  # noqa: E402
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter  # noqa: E402

from agents_as_actors import Runtime, RuntimeConfig  # noqa: E402
from agents_as_actors.examples.ticket import SAMPLE_TICKET, TicketAgent  # noqa: E402


def test_a_task_exports_one_trace_with_agent_model_and_tool_spans(tmp_path):
    exported = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exported))

    async def main():
        runtime = await Runtime(TicketAgent(), RuntimeConfig(tmp_path, tracer_provider=provider)).start()

        def crash_after_deploy(event):
            if event.kind == "message" and event.data.get("tool") == "deploy_to_staging" and \
                    event.data.get("role") == "tool_result":
                asyncio.get_running_loop().call_soon(runtime.system.crash, "/sessions/TICKET-42", "crash in a test")

        runtime.system.events.subscribe(crash_after_deploy)
        await runtime.wait(await runtime.submit(SAMPLE_TICKET), timeout=30)
        await runtime.stop()

    asyncio.run(main())
    spans = {span.name: span for span in exported.get_finished_spans()}
    coder, reviewer = spans["invoke_agent coder"], spans["invoke_agent reviewer"]
    review_call = spans["execute_tool request_review"]
    assert {span.context.trace_id for span in exported.get_finished_spans()} == {coder.context.trace_id}
    assert review_call.parent.span_id == coder.context.span_id
    assert reviewer.parent.span_id == review_call.context.span_id  # the sub-agent sits under the tool call
    assert spans["chat scripted-main"].attributes["gen_ai.usage.input_tokens"] > 0
    assert spans["execute_tool deploy_to_staging"].attributes["gen_ai.tool.name"] == "deploy_to_staging"
    assert {"failed", "resumed", "restarted"} <= {event.name for event in coder.events}
