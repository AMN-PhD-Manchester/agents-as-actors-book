import asyncio

from agents_as_actors.app import RuntimeConfig
from agents_as_actors.console import RuntimeConsole


def test_the_console_runs_the_ticket_and_asks_for_approval(tmp_path):
    async def main():
        app = RuntimeConsole(RuntimeConfig(tmp_path, approve="irreversible", word_delay=0.01))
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
