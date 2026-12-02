import asyncio

import pytest

from agents_as_actors.kernel import (Actor, ActorCrashed, ActorSystem, ChildSpec, DynamicSupervisor, SpawnRefused, StartChild,
                                     Strategy, Supervisor)


class Counter(Actor):
    async def started(self):
        self.count = 0

    async def receive(self, message):
        if message == "boom":
            raise RuntimeError("boom")
        self.count += 1
        return self.count


def kinds(system, path):
    return [event.kind for event in system.events.history if event.path == path]


def test_a_crashed_actor_restarts_with_fresh_state_and_keeps_its_mailbox():
    async def main():
        system = await ActorSystem().start()
        counter = system.spawn(Counter, "counter")
        assert await counter.ask("tick", timeout=1) == 1
        counter.tell("boom")
        # The message queued behind the crash reaches the new incarnation, which starts from zero.
        assert await counter.ask("tick", timeout=1) == 1
        row = next(r for r in system.snapshot() if r["path"] == "/counter")
        assert (row["incarnation"], row["restarts"]) == (2, 1)
        assert "failed" in kinds(system, "/counter") and "restarted" in kinds(system, "/counter")
        await system.shutdown()

    asyncio.run(main())


def test_too_many_restarts_escalate_to_the_parent():
    async def main():
        system = await ActorSystem().start()
        system.spawn(lambda: Supervisor([ChildSpec("worker", Counter)], Strategy(max_restarts=1, within=10)), "team")
        for _ in range(2):
            await asyncio.sleep(0.01)
            system.find("/team/worker").tell("boom")
        await asyncio.sleep(0.05)
        assert "escalated" in kinds(system, "/team")
        assert "restarted" in kinds(system, "/team")  # the root restarted the whole team
        assert await system.find("/team/worker").ask("tick", timeout=1) == 1
        await system.shutdown()

    asyncio.run(main())


def test_a_dynamic_supervisor_enforces_its_quota():
    async def main():
        system = await ActorSystem().start()
        pool = system.spawn(lambda: DynamicSupervisor(max_children=1), "pool")
        first = await pool.ask(StartChild(Counter, "a"), timeout=1)
        assert await pool.ask(StartChild(Counter, "a"), timeout=1) is first  # asking again is idempotent
        with pytest.raises(SpawnRefused):
            await pool.ask(StartChild(Counter, "b"), timeout=1)
        await system.shutdown()

    asyncio.run(main())



class Slow(Actor):
    async def receive(self, message):
        await asyncio.sleep(30)
        return "late"


def test_a_crash_mid_message_fails_the_caller_at_once():
    async def main():
        system = await ActorSystem().start()
        slow = system.spawn(Slow, "slow")
        ask = asyncio.ensure_future(slow.ask("work", timeout=10))
        await asyncio.sleep(0.05)
        started = asyncio.get_running_loop().time()
        system.crash(slow)
        # The caller hears that the actor restarted before it replied, instead of waiting out its timeout.
        with pytest.raises(ActorCrashed):
            await ask
        assert asyncio.get_running_loop().time() - started < 1
        await system.shutdown()

    asyncio.run(main())


def test_an_actor_does_not_inherit_the_deadline_of_the_request_that_started_it():
    class Slow(Actor):
        async def receive(self, message):
            await asyncio.sleep(0.3)
            return "late but fine"

    class Asker(Actor):
        async def started(self):
            # The work begins in started(), as a session that resumes mid-task does.
            self.answer = self.ctx.pipe(self.ctx.system.address("/slow").ask("go", timeout=5), "slow")

        async def receive(self, message):
            return await self.answer

    async def main():
        system = await ActorSystem().start()
        system.spawn(Slow, "slow")
        supervisor = system.spawn(lambda: Supervisor([], Strategy()), "workers")
        # The start request has a deadline of 0.1s, and the asker's ask allows 5s, which is the one that counts.
        asker = await supervisor.ask(StartChild(Asker, "asker"), timeout=0.1)
        assert await asker.ask("result", timeout=2) == "late but fine"
        await system.shutdown()

    asyncio.run(main())
