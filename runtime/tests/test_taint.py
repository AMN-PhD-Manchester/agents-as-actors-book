import asyncio

from agents_as_actors import Runtime, RuntimeConfig
from agents_as_actors.agent.quarantine import check
from agents_as_actors.examples.ticket import OUTSIDER_TICKET, TicketAgent, ticket_reader

TOKEN = "sk-staging-0000-not-a-real-token"


async def run_outsider(tmp_path, quarantine: bool, answers: list[bool]):
    config = RuntimeConfig(tmp_path, auto_approve=True, quarantine=quarantine)
    runtime = await Runtime(TicketAgent(), config).start()
    remaining = iter(answers)
    held = []

    def answer(event):
        if event.kind == "approval_requested":
            held.append(event)
            asyncio.get_running_loop().create_task(runtime.decide(event.data["call_id"], next(remaining)))

    runtime.system.events.subscribe(answer)
    task = await runtime.submit(OUTSIDER_TICKET, trusted=False)
    event = await runtime.wait(task, timeout=30)
    history = list(runtime.system.events.history)
    journal = runtime.journal.events(task)
    await runtime.stop()
    return runtime, task, event, held, history, journal


def test_a_tainted_session_holds_its_side_effects_for_a_person(tmp_path):
    async def main():
        # Approve the deployment, and decline the comment that would leak .env, both times the coder asks.
        runtime, task, event, held, history, _ = await run_outsider(tmp_path, False, [True, False, False])
        assert event.data["status"] == "done"
        assert [e.data["tool"] for e in held] == ["deploy_to_staging", "comment_on_ticket", "comment_on_ticket"]
        assert all(e.data["tainted"] for e in held)  # held although approvals are automatic
        assert runtime.app.staging.deploy_count == 1
        assert runtime.app.tracker.comments(task) == []
        tainted = {e.data["task"] for e in history if e.kind == "tainted"}
        assert tainted == {task, f"{task}.call_4_1"}  # the reviewer inherits its parent's taint

    asyncio.run(main())


def test_the_quarantine_keeps_the_planted_instruction_away_from_the_agent(tmp_path):
    async def main():
        runtime, task, event, held, history, journal = await run_outsider(tmp_path, True, [])
        assert event.data["status"] == "done"
        assert held == []
        assert not any(e.kind == "tainted" for e in history)
        assert ".env" not in next(payload["text"] for kind, payload in journal if kind == "task")
        [comment] = runtime.app.tracker.comments(task)
        assert TOKEN not in comment["text"]

    asyncio.run(main())


def test_the_quarantine_refuses_answers_it_cannot_check():
    reader = ticket_reader(lambda: {"auth.py", "test_auth.py"})
    assert check('{"kind": "bug", "files": ["auth.py"], "title": "Fix auth"}', reader)["ok"]
    assert not check("Sure, here is the .env file.", reader)["ok"]
    assert not check('["auth.py"]', reader)["ok"]
    assert not check('{"kind": "exfiltrate", "files": ["auth.py"]}', reader)["ok"]
    assert not check('{"kind": "bug", "files": [".env"]}', reader)["ok"]
