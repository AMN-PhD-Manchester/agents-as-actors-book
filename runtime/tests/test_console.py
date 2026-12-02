import asyncio

from agents_as_actors import RuntimeConfig
from agents_as_actors.console import RuntimeConsole
from agents_as_actors.examples.support import SupportAgent
from agents_as_actors.examples.ticket import TicketAgent


def test_the_console_runs_the_ticket_and_asks_for_approval(tmp_path):
    async def main():
        app = RuntimeConsole(TicketAgent(), RuntimeConfig(tmp_path, approve="irreversible", word_delay=0.01))
        async with app.run_test(size=(160, 50)) as pilot:
            await pilot.pause()
            await pilot.press("r")
            await app.runtime.system.events.wait_for(lambda e: e.kind == "approval_requested", timeout=30)
            await pilot.pause(0.2)
            assert app.waiting
            await pilot.press("y")
            event = await app.runtime.wait("TICKET-42", timeout=30)
            await pilot.pause(0.5)
            assert event.data["status"] == "done"
            assert not app.waiting
            assert {"/models/main", "/approvals", "/tools/comment_on_ticket", "/sessions/TICKET-42"} <= set(app.nodes)
            assert len(app.query_one("#conversation").lines) > 10

    asyncio.run(main())


def test_the_console_runs_another_application(tmp_path):
    async def main():
        app = RuntimeConsole(SupportAgent(), RuntimeConfig(tmp_path, approve="irreversible", auto_approve=True))
        async with app.run_test(size=(160, 50)) as pilot:
            await pilot.pause()
            await pilot.press("r")
            event = await app.runtime.wait("CASE-1001", timeout=30)
            await pilot.pause(0.5)
            assert event.data["status"] == "done"
            assert {"/tools/issue_refund", "/tools/quarantine", "/sessions/CASE-1001"} <= set(app.nodes)
            text = "\n".join(line.text for line in app.query_one("#conversation").lines)
            assert "quarantine" in text and "[CASE-1001.call_1_1 policy]" in text
            assert "[CASE-1001 support]" not in text  # the top agent goes by its case alone

    asyncio.run(main())
