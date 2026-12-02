import asyncio
import socket
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

pytest.importorskip("mcp")

from agents_as_actors.agent import EffectClass, Invoke, ToolCall  # noqa: E402
from agents_as_actors.agent.mcp import effect_class  # noqa: E402
from agents_as_actors import Runtime, RuntimeConfig  # noqa: E402
from agents_as_actors.examples.ticket import SAMPLE_TICKET, TicketAgent  # noqa: E402

SERVER = ["-m", "agents_as_actors.examples.ticket.conventions_server"]
TOOL = "mcp__conventions__search_conventions"


def hints(read_only=None, destructive=None, idempotent=None):
    return SimpleNamespace(read_only_hint=read_only, destructive_hint=destructive, idempotent_hint=idempotent)


def test_tool_annotations_map_onto_effect_classes():
    assert effect_class(None) is EffectClass.IRREVERSIBLE
    assert effect_class(hints(read_only=True)) is EffectClass.PURE
    assert effect_class(hints(idempotent=True)) is EffectClass.IDEMPOTENT
    assert effect_class(hints(destructive=False)) is EffectClass.COMPENSABLE
    assert effect_class(hints()) is EffectClass.IRREVERSIBLE


def test_an_mcp_server_runs_as_an_actor_and_comes_back_after_a_crash(tmp_path):
    async def main():
        config = RuntimeConfig(tmp_path, mcp={"conventions": [sys.executable, *SERVER]}, trusted_mcp=("conventions",))
        runtime = await Runtime(TicketAgent(), config).start()
        task = await runtime.submit(SAMPLE_TICKET)
        event = await runtime.wait(task, timeout=30)
        history = list(runtime.system.events.history)
        runtime.system.crash("/mcp/conventions", "crash in a test")
        outcome = await runtime.system.address(f"/tools/{TOOL}").ask(
            Invoke(ToolCall("c1", TOOL, {"topic": "tests"}), "TICKET-43"), timeout=20)
        effect = runtime.tools[TOOL].effect
        await runtime.stop()
        assert effect is EffectClass.PURE
        assert event.data["status"] == "done"
        assert any(e.kind == "message" and e.data.get("tool") == TOOL and e.data.get("role") == "tool_result"
                   and "None" in e.detail for e in history)
        assert not outcome.is_error and "test" in outcome.content

    asyncio.run(main())


def test_an_untrusted_server_taints_the_session(tmp_path):
    async def main():
        config = RuntimeConfig(tmp_path, mcp={"conventions": [sys.executable, *SERVER]}, auto_approve=True)
        runtime = await Runtime(TicketAgent(), config).start()
        held = []

        def approve(event):
            if event.kind == "approval_requested":
                held.append(event)
                asyncio.get_running_loop().create_task(runtime.decide(event.data["call_id"], True))

        runtime.system.events.subscribe(approve)
        task = await runtime.submit(SAMPLE_TICKET)
        event = await runtime.wait(task, timeout=30)
        await runtime.stop()
        assert event.data["status"] == "done"
        assert [e.data["tool"] for e in held] == ["deploy_to_staging", "comment_on_ticket"]
        assert all(TOOL in e.data["tainted"] for e in held)  # held although approvals are automatic

    asyncio.run(main())


def test_an_mcp_server_over_http(tmp_path):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    server = subprocess.Popen([sys.executable, *SERVER, "--http", str(port)],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(100):
            with socket.socket() as attempt:
                if attempt.connect_ex(("127.0.0.1", port)) == 0:
                    break
            time.sleep(0.1)

        async def main():
            config = RuntimeConfig(tmp_path, mcp={"conventions": f"http://127.0.0.1:{port}/mcp"},
                                   trusted_mcp=("conventions",))
            runtime = await Runtime(TicketAgent(), config).start()
            outcome = await runtime.system.address(f"/tools/{TOOL}").ask(
                Invoke(ToolCall("c1", TOOL, {"topic": "deploys"}), "TICKET-43"), timeout=20)
            await runtime.stop()
            assert not outcome.is_error and "staging" in outcome.content

        asyncio.run(main())
    finally:
        server.terminate()
        server.wait(timeout=10)
