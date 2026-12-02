"""Deterministic simulation with virtual time and fault injection.

The simulator runs the whole runtime, with one of the example applications, on an event loop whose
clock is virtual. When no actor has work to do, the loop jumps straight to the next timer, so a task
that takes minutes of model latency, backoff and timeouts finishes in a fraction of a second. The
scripted models, the fault plan and the actors' random choices all come from one seed, and the tests
run in-process, so a seed gives one run, event for event, and a failing seed can be
replayed until the bug is found.

A run follows a fault plan drawn from its seed, which crashes the session, the model actor, a tool
actor or a whole supervisor, overloads the model and loses acknowledgements, at moments in virtual
time. After the run the simulator checks the invariants the runtime promises, which are that the
task finishes, the application's side effects happen once, such as one deployment and one comment
for the ticket or one refund, one return label and one reply for the support case, and no failure
reaches the root.

    agents-as-actors simulate --seeds 200
    agents-as-actors simulate --example support --seeds 200
"""
from __future__ import annotations

import asyncio
import hashlib
import random
import selectors
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

from .examples import EXAMPLES
from .runtime import Runtime, RuntimeConfig

FAULTS = ("crash_session", "crash_model", "crash_tool", "crash_tools", "overload", "lose_ack")


class _VirtualSelector:
    """Polls the real selector without waiting, and moves virtual time on in place of blocking."""

    def __init__(self, selector: selectors.BaseSelector, loop: VirtualTimeLoop):
        self._selector = selector
        self._loop = loop

    def select(self, timeout: float | None = None):
        events = self._selector.select(0)
        if events or timeout is None:
            return events or self._selector.select(timeout)
        self._loop.advance(timeout)
        return []

    def __getattr__(self, name: str):
        return getattr(self._selector, name)


class VirtualTimeLoop(asyncio.SelectorEventLoop):
    def __init__(self) -> None:
        super().__init__()
        self._now = 0.0
        self._selector = _VirtualSelector(self._selector, self)

    def time(self) -> float:
        return self._now

    def advance(self, seconds: float) -> None:
        self._now += max(seconds, 0.0)


@dataclass(frozen=True)
class Fault:
    at: float
    kind: str
    target: str = ""

    def __str__(self) -> str:
        return f"{self.kind}{' ' + self.target if self.target else ''} at {self.at:.1f}s"


@dataclass
class SimResult:
    seed: int
    faults: list[Fault]
    status: str
    effects: dict[str, int]
    virtual_seconds: float
    real_seconds: float
    digest: str
    violations: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.violations


def fault_plan(seed: int, tools: list[str], count: int = 3, horizon: float = 60.0) -> list[Fault]:
    rng = random.Random(seed)
    faults = []
    for _ in range(count):
        kind = rng.choice(FAULTS)
        target = rng.choice(tools) if kind == "crash_tool" else ""
        faults.append(Fault(round(rng.uniform(1.0, horizon), 2), kind, target))
    return sorted(faults, key=lambda fault: fault.at)


def _inject(runtime: Runtime, fault: Fault, task: str) -> None:
    system = runtime.system
    if fault.kind == "crash_session":
        system.crash(f"/sessions/{task}", "crashed by the simulator")
    elif fault.kind == "crash_model":
        system.crash("/models/main", "crashed by the simulator")
    elif fault.kind == "crash_tool":
        system.crash(f"/tools/{fault.target}", "crashed by the simulator")
    elif fault.kind == "crash_tools":
        system.crash("/tools", "crashed by the simulator")
    elif fault.kind == "overload":
        runtime.main_model.fail_next = 2
    elif fault.kind == "lose_ack":
        runtime.app.lose_next_ack()


async def _run(seed: int, faults: list[Fault] | None, fault_count: int, state: Path, limit: float,
               example: str) -> SimResult:
    loop = asyncio.get_running_loop()
    started = time.perf_counter()
    config = RuntimeConfig(state, model="scripted", latency=(0.5, 4.0), seed=seed, tests="in-process")
    runtime = await Runtime(EXAMPLES[example](), config).start()
    faults = fault_plan(seed, list(runtime.tools), fault_count) if faults is None else faults
    trace: list[str] = []
    runtime.system.events.subscribe(
        lambda event: trace.append(f"{loop.time():.3f} {event.kind} {event.path} {event.detail}"))
    task = await runtime.submit(runtime.app.sample)
    for fault in faults:
        loop.call_at(fault.at, _inject, runtime, fault, task)
    violations = []
    try:
        event = await runtime.wait(task, timeout=limit)
        status = event.data["status"]
    except asyncio.TimeoutError:
        status = "unfinished"
        violations.append(f"the task did not finish within {limit:.0f} virtual seconds")
    effects = runtime.app.effects(task)
    elapsed = loop.time()
    await runtime.stop()
    if status not in ("unfinished", "done"):
        violations.append(f"the task finished as {status}")
    for what, count in effects.items():
        if count > 1 or (status == "done" and count != 1):
            violations.append(f"the task made {count} {what}, where it should make one")
    if any(" runtime_failed " in line for line in trace):
        violations.append("a failure escalated to the root")
    digest = hashlib.sha256("\n".join(trace).encode()).hexdigest()[:16]
    return SimResult(seed, faults, status, effects, elapsed, time.perf_counter() - started, digest, violations)


def simulate(seed: int, faults: list[Fault] | None = None, fault_count: int = 3, limit: float = 900.0,
             example: str = "ticket") -> SimResult:
    """Runs one seed of an example on virtual time, with the faults given or a plan drawn from the seed."""
    with tempfile.TemporaryDirectory(prefix="agents-as-actors-sim-") as state:
        with asyncio.Runner(loop_factory=VirtualTimeLoop) as runner:
            return runner.run(_run(seed, faults, fault_count, Path(state), limit, example))


def campaign(seeds: range, fault_count: int = 3, example: str = "ticket") -> list[SimResult]:
    return [simulate(seed, fault_count=fault_count, example=example) for seed in seeds]
