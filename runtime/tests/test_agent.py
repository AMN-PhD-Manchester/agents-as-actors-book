import asyncio

from agents_as_actors.agent import EffectClass, EffectLedger, Journal, OutcomeUnknown, Tool, ToolError
from agents_as_actors import Runtime, RuntimeConfig
from agents_as_actors.examples.ticket import SAMPLE_TICKET, TicketAgent


def is_deploy_result(event):
    return event.kind == "message" and event.data.get("tool") == "deploy_to_staging" and \
        event.data.get("role") == "tool_result"


def test_the_ticket_agent_fixes_reviews_deploys_and_reports(tmp_path):
    async def main():
        runtime = await Runtime(TicketAgent(), RuntimeConfig(tmp_path)).start()
        task = await runtime.submit(SAMPLE_TICKET)
        assert task == "TICKET-42"
        event = await runtime.wait(task, timeout=30)
        history = list(runtime.system.events.history)
        await runtime.stop()
        assert event.data["status"] == "done"
        assert "if user is None" in (tmp_path / "workspace" / "auth.py").read_text()
        assert runtime.app.staging.deploy_count == 1
        assert len(runtime.app.tracker.comments(task)) == 1
        assert any(e.kind == "title" for e in history)
        assert any(e.kind == "task_finished" and "/subagents/reviewer" in e.path for e in history)
        assert [e.kind for e in history].count("compacted") == 1
        assert any(e.kind == "model_text" and e.data.get("agent") == "coder" for e in history)

    asyncio.run(main())


def test_lost_acknowledgements_do_not_repeat_effects(tmp_path):
    async def main():
        runtime = await Runtime(TicketAgent(), RuntimeConfig(tmp_path)).start()
        runtime.app.staging.lose_next_ack = runtime.app.tracker.lose_next_ack = True
        task = await runtime.submit(SAMPLE_TICKET)
        event = await runtime.wait(task, timeout=30)
        unknown = [e for e in runtime.system.events.history if e.kind == "effect_unknown"]
        await runtime.stop()
        assert event.data["status"] == "done"
        assert len(unknown) == 2
        assert runtime.app.staging.deploy_count == 1
        assert len(runtime.app.tracker.comments(task)) == 1  # the tracker would accept a duplicate

    asyncio.run(main())


def test_a_crashed_session_resumes_from_its_journal(tmp_path):
    async def main():
        runtime = await Runtime(TicketAgent(), RuntimeConfig(tmp_path)).start()

        def crash_after_deploy(event):
            if is_deploy_result(event):
                asyncio.get_running_loop().call_soon(runtime.system.crash, "/sessions/TICKET-42", "crash in a test")

        runtime.system.events.subscribe(crash_after_deploy)
        task = await runtime.submit(SAMPLE_TICKET)
        event = await runtime.wait(task, timeout=30)
        history = list(runtime.system.events.history)
        await runtime.stop()
        assert event.data["status"] == "done"
        assert any(e.kind == "resumed" and e.path == "/sessions/TICKET-42" for e in history)
        assert [e.kind for e in history].count("compacted") == 1  # the replay reuses the journalled summary
        assert runtime.app.staging.deploy_count == 1
        assert len(runtime.app.tracker.comments(task)) == 1

    asyncio.run(main())


def test_a_new_process_resumes_unfinished_tasks(tmp_path):
    async def main():
        first = await Runtime(TicketAgent(), RuntimeConfig(tmp_path)).start()
        task = await first.submit(SAMPLE_TICKET)
        await first.system.events.wait_for(is_deploy_result, timeout=30)
        await first.stop()  # the process dies before the agent reports back
        assert first.app.tracker.comments(task) == []

        second = await Runtime(TicketAgent(), RuntimeConfig(tmp_path)).start()
        assert await second.resume() == [task]
        event = await second.wait(task, timeout=30)
        await second.stop()
        assert event.data["status"] == "done"
        assert second.app.staging.deploy_count == 1
        assert len(second.app.tracker.comments(task)) == 1

    asyncio.run(main())


def test_an_uncertain_effect_without_a_lookup_is_not_retried(tmp_path):
    runs = []

    async def charge(arguments, key):
        runs.append(key)
        raise OutcomeUnknown("the acknowledgement was lost")

    async def main():
        tool = Tool("charge", "Charge the customer.", {"type": "object"}, EffectClass.IRREVERSIBLE, charge)
        ledger = EffectLedger(Journal(tmp_path / "journal.db"))
        try:
            await ledger.run("TICKET-35/charge", tool, {})
        except ToolError as error:
            return error
        return None

    error = asyncio.run(main())
    assert error is not None and "reconciliation" in str(error)
    assert runs == ["TICKET-35/charge"]


def test_an_irreversible_call_waits_for_a_person(tmp_path):
    async def main():
        runtime = await Runtime(TicketAgent(), RuntimeConfig(tmp_path, approve="irreversible")).start()
        answers = iter([False, True])

        def answer(event):
            if event.kind == "approval_requested":
                approved = next(answers)
                note = "" if approved else "Not before the release."
                asyncio.get_running_loop().create_task(runtime.decide(event.data["call_id"], approved, note))

        runtime.system.events.subscribe(answer)
        task = await runtime.submit(SAMPLE_TICKET)
        event = await runtime.wait(task, timeout=30)
        history = list(runtime.system.events.history)
        decisions = [payload["approved"] for kind, payload in runtime.journal.events(task) if kind == "approval"]
        await runtime.stop()
        assert event.data["status"] == "done"
        assert decisions == [False, True]  # the coder tried again after the first answer
        assert any(e.kind == "message" and e.data.get("role") == "tool_error" and "declined" in e.detail
                   for e in history)
        assert len(runtime.app.tracker.comments(task)) == 1

    asyncio.run(main())


def test_an_approval_is_not_asked_again_after_a_crash(tmp_path):
    async def main():
        runtime = await Runtime(TicketAgent(), RuntimeConfig(tmp_path, approve="irreversible")).start()
        crashed = []

        def react(event):
            loop = asyncio.get_running_loop()
            if event.kind == "approval_requested":
                loop.create_task(runtime.decide(event.data["call_id"], True))
            elif event.kind == "message" and event.data.get("tool") == "comment_on_ticket" and not crashed:
                crashed.append(event)
                loop.call_soon(runtime.system.crash, "/sessions/TICKET-42", "crash in a test")

        runtime.system.events.subscribe(react)
        task = await runtime.submit(SAMPLE_TICKET)
        event = await runtime.wait(task, timeout=30)
        history = list(runtime.system.events.history)
        await runtime.stop()
        assert event.data["status"] == "done"
        assert crashed and any(e.kind == "resumed" for e in history)
        assert [e.kind for e in history].count("approval_requested") == 1
        assert len(runtime.app.tracker.comments(task)) == 1

    asyncio.run(main())
