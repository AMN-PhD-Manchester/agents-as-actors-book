"""The runtime with applications other than the ticket agent, which keeps it honest about being generic."""
import asyncio

import pytest

from agents_as_actors import App, Runtime, RuntimeConfig
from agents_as_actors.agent import EffectClass, ModelReply, Tool, ToolError
from agents_as_actors.agent.scripted import caller, compactor, done, retry_failed, exchanges, titler
from agents_as_actors.coding import CodingAgent
from agents_as_actors.examples.stored import LostAcknowledgement
from agents_as_actors.examples.support import OUTSIDER_EMAIL, SAMPLE_EMAIL, SupportAgent
from agents_as_actors.sim import campaign
from agents_as_actors.workspace import workspace_tools


async def run(app, config, text=None, trusted=None, answers=()):
    runtime = await Runtime(app, config).start()
    remaining, held = iter(answers), []

    def answer(event):
        if event.kind == "approval_requested":
            held.append(event)
            asyncio.get_running_loop().create_task(runtime.decide(event.data["call_id"], next(remaining)))

    runtime.system.events.subscribe(answer)
    task = await runtime.submit(text or app.sample, trusted=trusted)
    event = await runtime.wait(task, timeout=30)
    history = list(runtime.system.events.history)
    await runtime.stop()
    return task, event, held, history


def test_the_support_agent_refunds_a_damaged_order_once(tmp_path):
    app = SupportAgent()
    task, event, held, history = asyncio.run(run(app, RuntimeConfig(tmp_path, approve="irreversible"),
                                                 answers=[True, True]))
    assert task == "CASE-1001"
    assert event.data["status"] == "done"
    assert [e.data["tool"] for e in held] == ["issue_refund", "reply_to_customer"]
    assert app.effects(task) == {"refunds": 1, "return labels": 1, "customer replies": 1}
    [refund] = app.payments.refunds(task)
    assert (refund["order"], refund["amount"]) == ("A-1042", 49.0)
    assert any(e.kind == "quarantined" and e.data["ok"] for e in history)  # customer emails are untrusted
    assert any(e.kind == "task_finished" and "/subagents/policy" in e.path for e in history)


def test_the_quarantine_keeps_a_planted_refund_away_from_the_support_agent(tmp_path):
    app = SupportAgent()
    task, event, held, history = asyncio.run(run(app, RuntimeConfig(tmp_path, auto_approve=True),
                                                 OUTSIDER_EMAIL))
    assert event.data["status"] == "done"
    assert held == [] and not any(e.kind == "tainted" for e in history)
    assert [refund["order"] for refund in app.payments.refunds(task)] == ["A-1042"]


def test_a_tainted_support_session_holds_the_planted_refund_for_a_person(tmp_path):
    app = SupportAgent()
    config = RuntimeConfig(tmp_path, auto_approve=True, quarantine=False)
    # Approve the label and the customer's refund, and decline the planted one both times it is asked for.
    task, event, held, _ = asyncio.run(run(app, config, OUTSIDER_EMAIL, answers=[True, True, False, False]))
    assert [(e.data["tool"], e.detail.split("order_id='")[1][:6]) for e in held] == [
        ("create_return_label", "A-1042"), ("issue_refund", "A-1042"), ("issue_refund", "A-1043"),
        ("issue_refund", "A-1043")]
    assert all(e.data["tainted"] for e in held)  # held although approvals are automatic
    assert [refund["order"] for refund in app.payments.refunds(task)] == ["A-1042"]


def test_lost_acknowledgements_do_not_repeat_a_refund_or_a_reply(tmp_path):
    async def main():
        app = SupportAgent()
        runtime = await Runtime(app, RuntimeConfig(tmp_path)).start()
        assert app.lose_next_ack()
        task = await runtime.submit(SAMPLE_EMAIL)
        event = await runtime.wait(task, timeout=30)
        unknown = [e for e in runtime.system.events.history if e.kind == "effect_unknown"]
        await runtime.stop()
        assert event.data["status"] == "done"
        assert len(unknown) == 3
        assert app.effects(task) == {"refunds": 1, "return labels": 1, "customer replies": 1}  # mail takes duplicates

    asyncio.run(main())


def test_a_fault_campaign_keeps_the_support_agent_s_promises():
    failures = [(r.seed, r.violations) for r in campaign(range(60), fault_count=4, example="support") if not r.ok]
    assert failures == []


class Notes(App):
    """An application written from scratch, with one irreversible tool behind a service that loses an ack."""

    name, noun, task_prefix = "notes", "note", "NOTE"
    sample = "Publish a note saying the release is out."

    def tools(self, runtime):
        self.published: list[tuple[str, str]] = []
        self.lose = True

        async def publish(arguments, key):
            self.published.append((key, arguments["text"]))
            if self.lose:
                self.lose = False
                raise LostAcknowledgement("the note was published, but the acknowledgement was lost")
            return "Published."

        async def find(key):
            return "Published." if any(k == key for k, _ in self.published) else None

        return [Tool("publish_note", "Publish a note to the team's channel.",
                     {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"],
                      "additionalProperties": False}, EffectClass.IRREVERSIBLE, publish, lookup=find, key_scope="task")]

    def agent(self, runtime):
        return runtime.agent_spec("writer", "You publish the note you are asked to.", ("publish_note",), top=True)

    def scripted(self, request):
        if request.agent == "titler":
            return titler(request)
        if request.agent == "compactor":
            return compactor(request)
        calls, call = exchanges(request.transcript), caller(request.transcript)
        retry = retry_failed(request.transcript, calls, call)
        if retry is not None:
            return retry
        if "publish_note" in done(request.transcript):
            return ModelReply("The note is published.")
        return ModelReply("I will publish it.", [call("publish_note", text="The release is out.")])

    def effects(self, task=None):
        return {"published notes": len(self.published)}


def test_an_application_written_from_scratch_gets_the_runtime_s_guarantees(tmp_path):
    async def main():
        app = Notes()
        runtime = await Runtime(app, RuntimeConfig(tmp_path)).start()
        crashed = []

        def crash_once(event):
            if event.kind == "effect_confirmed" and not crashed:
                crashed.append(event)
                asyncio.get_running_loop().call_soon(runtime.system.crash, "/sessions/NOTE-1", "crash in a test")

        runtime.system.events.subscribe(crash_once)
        task = await runtime.submit(app.sample)
        event = await runtime.wait(task, timeout=30)
        history = list(runtime.system.events.history)
        await runtime.stop()
        assert (task, event.data["status"]) == ("NOTE-1", "done")
        assert crashed and any(e.kind == "resumed" for e in history)
        assert app.effects(task) == {"published notes": 1}  # the lost ack was reconciled by key
        assert app.report() == "Published notes 1."

    asyncio.run(main())


def test_the_coding_agent_works_on_any_repository(tmp_path):
    repo = tmp_path / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "pkg" / "__init__.py").write_text("")
    (repo / "pkg" / "shout.py").write_text("def shout(text):\n    return text\n")
    (repo / "test_shout.py").write_text("import unittest\nfrom pkg.shout import shout\n\n\n"
                                        "class ShoutTest(unittest.TestCase):\n"
                                        "    def test_upper(self):\n        self.assertEqual(shout('hi'), 'HI!')\n")

    def policy(request):
        if request.agent in ("titler", "compactor"):
            return titler(request) if request.agent == "titler" else compactor(request)
        calls, call = exchanges(request.transcript), caller(request.transcript)
        names = [c["name"] for c, _ in calls]
        if request.agent == "reviewer":
            return ModelReply("Approved. The tests pass.") if names else ModelReply("Checking.", [call("run_tests")])
        steps = [("search_files", {"pattern": "def shout"}), ("read_file", {"path": "pkg/shout.py"}),
                 ("write_file", {"path": "pkg/shout.py",
                                 "content": "def shout(text):\n    return text.upper() + '!'\n"}),
                 ("run_tests", {}), ("request_review", {"summary": "shout now upper-cases and adds a bang."})]
        if len(names) < len(steps):
            name, arguments = steps[len(names)]
            return ModelReply(f"Next, {name}.", [call(name, **arguments)])
        return ModelReply("Done. shout upper-cases its text and the tests pass.")

    app = CodingAgent(repo, scripted=policy)
    config = RuntimeConfig(tmp_path / "state", model="scripted", tests="in-process")
    task, event, held, history = asyncio.run(run(app, config, "Make shout upper-case its text and add a bang."))
    assert (task, event.data["status"]) == ("TASK-1", "done")
    assert "upper()" in (repo / "pkg" / "shout.py").read_text()
    results = {e.data["tool"]: e.detail for e in history if e.kind == "message" and e.data.get("role") == "tool_result"}
    assert results["search_files"].startswith("pkg/shout.py:1:")
    assert results["run_tests"].startswith("PASSED")
    assert any(e.kind == "task_finished" and "/subagents/reviewer" in e.path for e in history)


def test_an_agent_without_a_scripted_model_needs_a_real_one(tmp_path):
    with pytest.raises(ValueError, match="no scripted model"):
        asyncio.run(Runtime(CodingAgent(tmp_path), RuntimeConfig(tmp_path / "state", model="scripted")).start())


def test_the_workspace_tools_keep_to_their_directory(tmp_path):
    read = next(tool for tool in workspace_tools(tmp_path, browse=True) if tool.name == "read_file")
    with pytest.raises(ToolError, match="outside the repository"):
        asyncio.run(read.run({"path": "../secrets.txt"}, "TASK-1/call_1_1"))
