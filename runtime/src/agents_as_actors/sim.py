"""Deterministic simulation with virtual time and fault injection.

The simulator runs the whole runtime on an event loop whose clock is virtual. When no actor has
work to do, the loop jumps straight to the next timer, so a ticket that takes minutes of model
latency, backoff and timeouts finishes in a fraction of a second. The scripted models, the fault
plan and the actors' own random choices all come from one seed, and the tests run in-process, so
the same seed gives the same run event for event, and a failing seed can be replayed until the bug
is found.

Each run follows a fault plan drawn from its seed, which crashes the session, the model actor, a
tool actor or a whole supervisor, overloads the model and loses acknowledgements, each at a moment
in virtual time. After the run the simulator checks the invariants the runtime promises, which are
that the task finishes, staging sees one deployment and the ticket one comment, and no supervisor
gives up on the runtime.

    agents-as-actors simulate --seeds 200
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

from .app import SAMPLE_TICKET, Runtime, RuntimeConfig

FAULTS = ("crash_session", "crash_model", "crash_tool", "crash_tools", "overload", "lose_ack")
TOOLS = ("read_file", "write_file", "run_tests", "deploy_to_staging", "comment_on_ticket")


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
    deployments: int
    comments: int
    virtual_seconds: float
    real_seconds: float
    digest: str
    violations: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.violations


def fault_plan(seed: int, count: int = 3, horizon: float = 60.0) -> list[Fault]:
    rng = random.Random(seed)
    faults = []
    for _ in range(count):
        kind = rng.choice(FAULTS)
        target = rng.choice(TOOLS) if kind == "crash_tool" else ""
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
        runtime.staging.lose_next_ack = runtime.tracker.lose_next_ack = True


async def _run(seed: int, faults: list[Fault], state: Path, limit: float) -> SimResult:
    loop = asyncio.get_running_loop()
    started = time.perf_counter()
    config = RuntimeConfig(state, latency=(0.5, 4.0), seed=seed, tests="in-process")
    runtime = await Runtime(config).start()
    trace: list[str] = []
    runtime.system.events.subscribe(
        lambda event: trace.append(f"{loop.time():.3f} {event.kind} {event.path} {event.detail}"))
    task = await runtime.submit(SAMPLE_TICKET)
    for fault in faults:
        loop.call_at(fault.at, _inject, runtime, fault, task)
    violations = []
    try:
        event = await runtime.wait(task, timeout=limit)
        status = event.data["status"]
    except asyncio.TimeoutError:
        status = "unfinished"
        violations.append(f"the task did not finish within {limit:.0f} virtual seconds")
    deployments, comments = runtime.staging.deploy_count, len(runtime.tracker.comments(task))
    elapsed = loop.time()
    await runtime.stop()
    if status not in ("unfinished", "done"):
        violations.append(f"the task finished as {status}")
    if deployments > 1 or (status == "done" and deployments != 1):
        violations.append(f"staging saw {deployments} deployments")
    if comments > 1 or (status == "done" and comments != 1):
        violations.append(f"the ticket has {comments} comments")
    if any(" runtime_failed " in line for line in trace):
        violations.append("a failure escalated to the root")
    digest = hashlib.sha256("\n".join(trace).encode()).hexdigest()[:16]
    return SimResult(seed, faults, status, deployments, comments, elapsed, time.perf_counter() - started, digest,
                     violations)


def simulate(seed: int, faults: list[Fault] | None = None, fault_count: int = 3, limit: float = 900.0) -> SimResult:
    """Runs one seed on virtual time, with the faults given or a plan drawn from the seed."""
    plan = fault_plan(seed, fault_count) if faults is None else faults
    with tempfile.TemporaryDirectory(prefix="agents-as-actors-sim-") as state:
        with asyncio.Runner(loop_factory=VirtualTimeLoop) as runner:
            return runner.run(_run(seed, plan, Path(state), limit))


def campaign(seeds: range, fault_count: int = 3) -> list[SimResult]:
    return [simulate(seed, fault_count=fault_count) for seed in seeds]
