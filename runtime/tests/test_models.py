import asyncio

import pytest

from agents_as_actors.agent import Complete, ModelActor, ModelReply, ModelRequest, ScriptedModel
from agents_as_actors.kernel import ActorSystem

TRANSCRIPT = [
    {"role": "user", "text": "Fix auth.py"},
    {"role": "assistant", "text": "Reading it.", "tool_calls": [{"id": "c1", "name": "read_file", "input": {"path": "auth.py"}}],
     "raw": [{"type": "thinking", "thinking": "", "signature": "sig"}, {"type": "text", "text": "Reading it."},
             {"type": "tool_use", "id": "c1", "name": "read_file", "input": {"path": "auth.py"}}],
     "provider": "anthropic:claude-opus-5-5"},
    {"role": "tool", "results": [{"id": "c1", "content": "def load_user(user): ...", "is_error": False}]},
    {"role": "user", "text": "Also keep the docstring."},
]


def test_model_actor_retries_then_fails_over_to_the_next_provider():
    async def main():
        system = await ActorSystem().start()
        primary = ScriptedModel(lambda request: ModelReply("from primary"), "primary")
        primary.fail_next = 10
        backup = ScriptedModel(lambda request: ModelReply("from backup"), "backup")
        model = system.spawn(lambda: ModelActor([primary, backup], max_retries=1, base_delay=0.0), "model")
        reply = await model.ask(Complete(ModelRequest("coder", "", [{"role": "user", "text": "hi"}])), timeout=5)
        kinds = [e.kind for e in system.events.history]
        await system.shutdown()
        assert reply.text == "from backup"
        assert primary.calls == 2
        assert "model_retry" in kinds and "model_failover" in kinds

    asyncio.run(main())


def test_anthropic_messages_replay_raw_blocks_and_keep_tool_results_first():
    pytest.importorskip("anthropic")
    from agents_as_actors.agent.anthropic_model import to_messages

    messages = to_messages(TRANSCRIPT, "anthropic:claude-opus-5-5")
    assert [m["role"] for m in messages] == ["user", "assistant", "user"]
    assert messages[1]["content"] == TRANSCRIPT[1]["raw"]  # thinking blocks go back unchanged
    assert [block["type"] for block in messages[2]["content"]] == ["tool_result", "text"]
    rebuilt = to_messages(TRANSCRIPT, "anthropic:claude-sonnet-5-5")
    assert [block["type"] for block in rebuilt[1]["content"]] == ["text", "tool_use"]


def test_openai_compatible_messages():
    pytest.importorskip("openai")
    from agents_as_actors.agent.openai_model import to_messages

    messages = to_messages("You fix tickets.", TRANSCRIPT)
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "tool", "user"]
    assert messages[2]["tool_calls"][0]["function"]["arguments"] == '{"path": "auth.py"}'
    assert messages[3]["tool_call_id"] == "c1"


def test_model_actor_streams_text_on_the_event_bus():
    async def main():
        system = await ActorSystem().start()
        provider = ScriptedModel(lambda request: ModelReply("One two three."), "scripted")
        model = system.spawn(lambda: ModelActor([provider]), "model")
        reply = await model.ask(Complete(ModelRequest("coder", "", [{"role": "user", "text": "hi"}], task="t")), 5)
        streamed = "".join(e.detail for e in system.events.history if e.kind == "model_text")
        await system.shutdown()
        assert streamed == reply.text == "One two three."

    asyncio.run(main())


def test_openai_compatible_stream_puts_tool_calls_back_together():
    pytest.importorskip("openai")
    from types import SimpleNamespace as NS

    from agents_as_actors.agent.openai_model import from_stream

    def chunk(content=None, calls=None, finish=None, usage=None):
        choices = [] if usage else [NS(delta=NS(content=content, tool_calls=calls), finish_reason=finish)]
        return NS(choices=choices, usage=usage)

    def piece(index, id=None, name=None, arguments=None):
        return NS(index=index, id=id, function=NS(name=name, arguments=arguments))

    async def stream():
        for item in [chunk("Reading "), chunk("it."), chunk(calls=[piece(0, "c1", "read_file", '{"pa')]),
                     chunk(calls=[piece(0, arguments='th": "auth.py"}')], finish="tool_calls"),
                     chunk(usage=NS(prompt_tokens=12, completion_tokens=7))]:
            yield item

    async def main():
        seen = []
        reply = await from_stream(stream(), "openai-compatible:test", seen.append)
        assert "".join(seen) == reply.text == "Reading it."
        assert [(c.id, c.name, c.input) for c in reply.tool_calls] == [("c1", "read_file", {"path": "auth.py"})]
        assert reply.stop == "tool_use" and reply.usage == {"input_tokens": 12, "output_tokens": 7}

    asyncio.run(main())


def test_anthropic_streams_and_returns_the_final_message():
    anthropic = pytest.importorskip("anthropic")
    from types import SimpleNamespace as NS

    from agents_as_actors.agent.anthropic_model import AnthropicModel

    message = anthropic.types.Message.model_validate({
        "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
        "content": [{"type": "text", "text": "Reading it."},
                    {"type": "tool_use", "id": "t1", "name": "read_file", "input": {"path": "auth.py"}}],
        "stop_reason": "tool_use", "stop_sequence": None, "usage": {"input_tokens": 10, "output_tokens": 5}})

    class Stream:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        @property
        async def text_stream(self):
            for text in ["Read", "ing it."]:
                yield text

        async def get_final_message(self):
            return message

    class Messages:
        def stream(self, **params):
            self.params = params
            return Stream()

    class Client:
        def __init__(self):
            self.messages = Messages()
            self.beta = NS(messages=self.messages)

        def with_options(self, **options):
            return self

    async def main():
        client, seen = Client(), []
        model = AnthropicModel("claude-opus-5-5", client=client)
        reply = await model.complete(ModelRequest("coder", "You fix tickets.", TRANSCRIPT[:1]), 30, seen.append)
        assert "".join(seen) == reply.text == "Reading it."
        assert reply.tool_calls[0].input == {"path": "auth.py"} and reply.stop == "tool_use"
        assert client.messages.params["fallbacks"] == "default"

    asyncio.run(main())


def test_a_caller_that_gives_up_cancels_its_model_call():
    async def main():
        cancelled = []

        class Slow:
            name = "slow"

            async def complete(self, request, timeout, on_text=None):
                try:
                    await asyncio.sleep(10)
                except asyncio.CancelledError:
                    cancelled.append(request.task)
                    raise

        system = await ActorSystem().start()
        model = system.spawn(lambda: ModelActor([Slow()]), "model")
        with pytest.raises(asyncio.TimeoutError):
            await model.ask(Complete(ModelRequest("coder", "", [{"role": "user", "text": "hi"}], task="t")), 0.1)
        await asyncio.sleep(0.05)
        await system.shutdown()
        assert cancelled == ["t"]

    asyncio.run(main())


def test_a_setup_error_from_the_sdk_fails_the_request_once():
    anthropic = pytest.importorskip("anthropic")
    from types import SimpleNamespace as NS

    from agents_as_actors.agent import ModelError, RetryableModelError
    from agents_as_actors.agent.anthropic_model import AnthropicModel

    class Messages:
        async def create(self, **params):
            raise anthropic.AnthropicError("no credentials were found")

    class Client:
        def __init__(self):
            self.messages = Messages()
            self.beta = NS(messages=self.messages)

        def with_options(self, **options):
            return self

    async def main():
        model = AnthropicModel("claude-opus-5-5", client=Client())
        with pytest.raises(ModelError, match="no credentials") as caught:
            await model.complete(ModelRequest("coder", "You fix tickets.", TRANSCRIPT[:1], stream=False), 30)
        assert not isinstance(caught.value, RetryableModelError)  # the session fails the task, without a crash loop

    asyncio.run(main())
