"""The actor kernel.

An actor owns private state and handles one message at a time from its mailbox. Actors reach each
other through references, start children and supervise them, and the kernel publishes what happens
to them on an event bus that tests, tools and the console can watch. The kernel reads time from the
event loop and keeps its collections in insertion order, so a run on a loop with virtual time and a
fixed seed replays exactly, which is what the simulator relies on.
"""
from __future__ import annotations

import asyncio
import contextvars
import itertools
import random
import time
from collections import deque
from contextlib import suppress
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

from .strategy import Directive, Strategy

# The deadline and trace id of the message being handled. Asks made while handling a message
# inherit its deadline, and messages sent while handling it take on its trace id.
current_deadline: contextvars.ContextVar[float | None] = contextvars.ContextVar("deadline", default=None)
current_trace: contextvars.ContextVar[str | None] = contextvars.ContextVar("trace", default=None)


def now() -> float:
    """The event loop's clock, which the simulator replaces with virtual time."""
    return asyncio.get_running_loop().time()


class ActorStopped(Exception):
    """The actor a message was sent to has stopped."""


class ActorCrashed(Exception):
    """An injected failure, as if the actor's process had died."""


class MailboxFull(Exception):
    """A bounded mailbox had no room for the message."""


@dataclass
class Envelope:
    message: Any
    sender: "ActorRef | None" = None
    reply: asyncio.Future | None = None
    deadline: float | None = None
    trace: str | None = None
    id: int = 0


@dataclass(frozen=True)
class Terminated:
    """Sent to each watcher when the watched actor stops."""

    ref: "ActorRef"
    reason: str


@dataclass(frozen=True)
class PipeResult:
    """The outcome of work started with Context.pipe, delivered back through the mailbox."""

    tag: Any
    value: Any = None
    error: BaseException | None = None


@dataclass(frozen=True)
class Crash:
    """Makes the receiving actor fail when it reaches this message."""

    reason: str = "crash requested"


@dataclass(frozen=True)
class Event:
    """Something that happened in the runtime, published on the event bus."""

    kind: str
    path: str
    detail: str = ""
    data: dict = field(default_factory=dict)
    trace: str | None = None
    at: float = field(default_factory=time.time)


class Actor:
    """Base class for actors.

    Subclasses override ``receive`` and, when they need to, ``started`` and ``stopped``. The kernel
    sets ``ctx`` before it calls ``started``, so work that needs the context belongs there, and
    ``__init__`` keeps to plain configuration.
    """

    supervision: Strategy = Strategy()
    ctx: "Context"

    async def started(self) -> None:
        """Runs when this incarnation starts, including after each restart."""

    async def receive(self, message: Any) -> Any:
        """Handles one message. The return value answers an ask."""
        return None

    async def stopped(self) -> None:
        """Runs when this incarnation ends, whether it was stopped or is about to be restarted."""

    def describe(self) -> str:
        """A short status line for the console."""
        return ""


class ActorRef:
    """The address of one actor. Messages sent through it go to that actor's mailbox."""

    __slots__ = ("_cell",)

    def __init__(self, cell: "Cell"):
        self._cell = cell

    @property
    def path(self) -> str:
        return self._cell.path

    @property
    def name(self) -> str:
        return self._cell.name

    @property
    def alive(self) -> bool:
        return self._cell.status != "stopped"

    def tell(self, message: Any, sender: "ActorRef | None" = None) -> None:
        self._cell.system._deliver(self._cell, Envelope(message, sender, trace=current_trace.get()))

    async def ask(self, message: Any, timeout: float | None = None) -> Any:
        """Sends a message and waits for the reply, within the timeout and the inherited deadline."""
        deadline = None if timeout is None else now() + timeout
        inherited = current_deadline.get()
        if inherited is not None:
            deadline = inherited if deadline is None else min(deadline, inherited)
        future = asyncio.get_running_loop().create_future()
        self._cell.system._deliver(self._cell, Envelope(message, None, future, deadline, current_trace.get()))
        if deadline is None:
            return await future
        remaining = deadline - now()
        try:
            return await asyncio.wait_for(future, max(remaining, 0))
        except asyncio.TimeoutError:
            raise asyncio.TimeoutError(f"no reply from {self.path} within {max(remaining, 0):.1f}s") from None

    def __repr__(self) -> str:
        return f"<ActorRef {self.path}>"


class Address:
    """A path that finds whichever actor currently runs there, much like a registered name in Erlang.

    A reference points at one actor, and it goes stale if that actor's parent restarts and starts a
    replacement. An address stays valid across such restarts.
    """

    def __init__(self, system: "ActorSystem", path: str):
        self.system = system
        self.path = path

    def tell(self, message: Any, sender: ActorRef | None = None) -> None:
        cell = self.system._lookup(self.path)
        if cell is None:
            self.system.events.publish(Event("dead_letter", self.path, type(message).__name__))
            return
        cell.ref.tell(message, sender)

    async def ask(self, message: Any, timeout: float | None = None) -> Any:
        cell = self.system._lookup(self.path)
        if cell is None:
            raise ActorStopped(f"no actor is running at {self.path}")
        return await cell.ref.ask(message, timeout)

    def __repr__(self) -> str:
        return f"<Address {self.path}>"


class Context:
    """What an actor can do, given to it by the kernel as ``self.ctx``."""

    def __init__(self, cell: "Cell"):
        self._cell = cell
        self._deferred = False

    @property
    def self_ref(self) -> ActorRef:
        return self._cell.ref

    @property
    def system(self) -> "ActorSystem":
        return self._cell.system

    @property
    def path(self) -> str:
        return self._cell.path

    @property
    def incarnation(self) -> int:
        return self._cell.incarnation

    @property
    def parent(self) -> ActorRef | None:
        return self._cell.parent.ref if self._cell.parent else None

    @property
    def children(self) -> list[ActorRef]:
        return [child.ref for child in self._cell.children.values() if child.status != "stopped"]

    def child(self, name: str) -> ActorRef | None:
        cell = self._cell.children.get(name)
        return cell.ref if cell and cell.status != "stopped" else None

    @property
    def deadline(self) -> float | None:
        current = self._cell.current
        return current.deadline if current else None

    def remaining(self, default: float | None = None) -> float | None:
        deadline = self.deadline
        return default if deadline is None else max(deadline - now(), 0.0)

    def spawn(self, factory: Callable[[], Actor], name: str, *, restart: str = "permanent",
              mailbox_size: int = 0, overflow: str = "drop") -> ActorRef:
        """Starts a child. ``restart`` is permanent or transient for children that restart when they fail, or
        temporary for children that stop. Transient children differ from permanent ones in OTP after a normal
        exit, and actors here end normally only when they are stopped, so the two behave alike."""
        return self._cell.system._spawn(self._cell, factory, name, restart, mailbox_size, overflow)

    def stop(self, ref: ActorRef | None = None) -> None:
        self._cell.system.stop(ref or self._cell.ref)

    def watch(self, ref: ActorRef) -> None:
        """Asks for a Terminated message when ``ref`` stops."""
        target = ref._cell
        if target.status == "stopped":
            self._cell.ref.tell(Terminated(ref, "already stopped"))
        else:
            target.watchers[self._cell] = None

    def defer(self) -> asyncio.Future | None:
        """Takes over the reply to the current ask, to be answered later through the returned future."""
        self._deferred = True
        current = self._cell.current
        future = current.reply if current else None
        if future is not None:
            self._cell.deferred[future] = None
            future.add_done_callback(lambda done: self._cell.deferred.pop(done, None))
        return future

    def pipe(self, work: Awaitable[Any], tag: Any) -> asyncio.Task:
        """Runs ``work`` without blocking the mailbox and delivers its outcome as a PipeResult."""
        task = self._cell.system._task(work, f"{self._cell.path}:pipe")
        self._cell.pipes[task] = None

        def deliver(done: asyncio.Task) -> None:
            self._cell.pipes.pop(done, None)
            if done.cancelled() or self._cell.status == "stopped":
                return
            error = done.exception()
            self._cell.ref.tell(PipeResult(tag, None if error else done.result(), error))

        task.add_done_callback(deliver)
        return task

    def background(self, work: Awaitable[Any]) -> asyncio.Task:
        """Runs ``work`` alongside the mailbox. It is cancelled when this incarnation ends."""
        task = self._cell.system._task(work, f"{self._cell.path}:background")
        self._cell.pipes[task] = None
        task.add_done_callback(lambda done: self._cell.pipes.pop(done, None))
        return task

    def cancel_pipes(self) -> None:
        for task in list(self._cell.pipes):
            task.cancel()

    def publish(self, kind: str, detail: str = "", **data: Any) -> None:
        self._cell.system.events.publish(Event(kind, self._cell.path, detail, data, current_trace.get()))


class Cell:
    """The kernel's record of one actor across restarts. It keeps the mailbox while incarnations come and go."""

    def __init__(self, system: "ActorSystem", factory: Callable[[], Actor], name: str, parent: "Cell | None",
                 restart: str, mailbox_size: int, overflow: str):
        self.system = system
        self.factory = factory
        self.name = name
        self.parent = parent
        if parent is None:
            self.path = "/"
        elif parent.path == "/":
            self.path = "/" + name
        else:
            self.path = parent.path + "/" + name
        self.restart_policy = restart
        self.mailbox: asyncio.Queue[Envelope] = asyncio.Queue(maxsize=mailbox_size)
        self.overflow = overflow
        self.children: dict[str, Cell] = {}
        self.watchers: dict[Cell, None] = {}
        self.pipes: dict[asyncio.Task, None] = {}
        self.deferred: dict[asyncio.Future, None] = {}
        self.restart_times: deque[float] = deque()
        self.ref = ActorRef(self)
        self.actor: Actor | None = None
        self.task: asyncio.Task | None = None
        self.current: Envelope | None = None
        self.status = "starting"
        self.incarnation = 0
        self.restarts = 0
        self.handled = 0

    def start(self, restarted: bool = False) -> None:
        self.task = self.system._task(self._run(restarted), self.path)

    async def _run(self, restarted: bool) -> None:
        # The task was created while some actor handled a message, such as a supervisor answering StartChild,
        # and it copied that message's deadline. An incarnation outlives that request, so it starts without one.
        current_deadline.set(None)
        try:
            self.incarnation += 1
            self.actor = self.factory()
            self.actor.ctx = Context(self)
            self.status = "running"
            await self.actor.started()
        except asyncio.CancelledError:
            raise
        except Exception as error:
            self.system._failed(self, error)
            return
        self.system._publish("restarted" if restarted else "started", self, f"incarnation {self.incarnation}")
        while True:
            envelope = await self.mailbox.get()
            verdict = self.system.faults.check(self, envelope)
            if verdict == "drop":
                self.system._publish("dropped", self, type(envelope.message).__name__)
                continue
            try:
                if verdict == "crash":
                    raise ActorCrashed(f"crash injected on {type(envelope.message).__name__}")
                if isinstance(envelope.message, Crash):
                    raise ActorCrashed(envelope.message.reason)
                await self._dispatch(envelope)
            except asyncio.CancelledError:
                raise
            except Exception as error:
                if envelope.reply is not None and not envelope.reply.done():
                    envelope.reply.set_exception(error)
                self.system._failed(self, error)
                return
            if self.status == "stopped":
                return

    async def _dispatch(self, envelope: Envelope) -> None:
        self.current = envelope
        context = self.actor.ctx
        context._deferred = False
        deadline_token = current_deadline.set(envelope.deadline)
        trace_token = current_trace.set(envelope.trace or f"t{next(self.system._trace_ids)}")
        try:
            result = await self.actor.receive(envelope.message)
        finally:
            current_deadline.reset(deadline_token)
            current_trace.reset(trace_token)
            self.current = None
            self.handled += 1
        if envelope.reply is not None and not envelope.reply.done() and not context._deferred:
            envelope.reply.set_result(result)

    def fail_waiting_callers(self, error: Exception) -> None:
        for future in list(self.deferred):
            if not future.done():
                future.set_exception(error)
        self.deferred.clear()


class EventBus:
    """Publishes runtime events to callbacks and to subscribed actors, and keeps a short history."""

    def __init__(self, history: int = 5000):
        self.history: deque[Event] = deque(maxlen=history)
        self._callbacks: list[Callable[[Event], None]] = []
        self._refs: list[ActorRef] = []
        self._waiters: list[tuple[Callable[[Event], bool], asyncio.Future]] = []

    def subscribe(self, target: Callable[[Event], None] | ActorRef) -> None:
        (self._refs if isinstance(target, ActorRef) else self._callbacks).append(target)

    def unsubscribe(self, target: Callable[[Event], None] | ActorRef) -> None:
        for collection in (self._refs, self._callbacks):
            if target in collection:
                collection.remove(target)

    def publish(self, event: Event) -> None:
        self.history.append(event)
        for callback in list(self._callbacks):
            with suppress(Exception):
                callback(event)
        for ref in list(self._refs):
            if ref.alive and event.path != ref.path:
                with suppress(MailboxFull):
                    ref.tell(event)
        for predicate, future in list(self._waiters):
            if not future.done() and predicate(event):
                future.set_result(event)

    async def wait_for(self, predicate: Callable[[Event], bool], timeout: float | None = None) -> Event:
        """Returns the first event, past or future, that matches ``predicate``."""
        for event in self.history:
            if predicate(event):
                return event
        future = asyncio.get_running_loop().create_future()
        waiter = (predicate, future)
        self._waiters.append(waiter)
        try:
            return await asyncio.wait_for(future, timeout)
        finally:
            self._waiters.remove(waiter)


@dataclass
class _FaultRule:
    action: str
    path: str
    message_type: type | None
    remaining: int
    probability: float


class FaultInjector:
    """Drops or crashes on chosen messages, from a seeded random generator so runs repeat."""

    def __init__(self, seed: int = 0):
        self.random = random.Random(seed)
        self.rules: list[_FaultRule] = []

    def drop(self, path: str, message_type: type | None = None, count: int = 1, probability: float = 1.0) -> None:
        self.rules.append(_FaultRule("drop", path, message_type, count, probability))

    def crash(self, path: str, message_type: type | None = None, count: int = 1, probability: float = 1.0) -> None:
        self.rules.append(_FaultRule("crash", path, message_type, count, probability))

    def check(self, cell: Cell, envelope: Envelope) -> str | None:
        for rule in self.rules:
            if rule.remaining <= 0 or rule.path != cell.path:
                continue
            if rule.message_type is not None and not isinstance(envelope.message, rule.message_type):
                continue
            if self.random.random() < rule.probability:
                rule.remaining -= 1
                return rule.action
        return None


class _Root(Actor):
    def __init__(self, strategy: Strategy):
        self.supervision = strategy


class ActorSystem:
    """Owns the actor tree, delivers messages, applies supervision and publishes events."""

    def __init__(self, seed: int = 0, root_strategy: Strategy | None = None):
        self.events = EventBus()
        self.faults = FaultInjector(seed)
        self._root_strategy = root_strategy or Strategy(max_restarts=3, within=10.0)
        self._tasks: dict[asyncio.Task, None] = {}
        self._message_ids = itertools.count(1)
        self._trace_ids = itertools.count(1)
        self.root: Cell | None = None

    async def start(self) -> "ActorSystem":
        self.root = Cell(self, lambda: _Root(self._root_strategy), "", None, "permanent", 0, "drop")
        self.root.start()
        await asyncio.sleep(0)
        return self

    def spawn(self, factory: Callable[[], Actor], name: str, *, restart: str = "permanent",
              mailbox_size: int = 0, overflow: str = "drop") -> ActorRef:
        """Starts a top-level actor under the root."""
        return self._spawn(self.root, factory, name, restart, mailbox_size, overflow)

    def address(self, path: str) -> Address:
        return Address(self, path)

    def find(self, path: str) -> ActorRef | None:
        cell = self._lookup(path)
        return cell.ref if cell else None

    def crash(self, target: ActorRef | Address | str, reason: str = "crashed by operator") -> bool:
        """Fails an actor at once, as if its process died, and lets its supervisor react."""
        cell = self._cell_of(target)
        if cell is None or cell is self.root or cell.status in ("stopped", "restarting"):
            return False
        if cell.task is not None and not cell.task.done() and cell.task is not asyncio.current_task():
            cell.task.cancel()
        self._failed(cell, ActorCrashed(reason))
        return True

    def stop(self, target: ActorRef | Address | str, reason: str = "stopped") -> None:
        cell = self._cell_of(target)
        if cell is None or cell.status == "stopped":
            return
        for child in list(cell.children.values()):
            self.stop(child.ref, "parent stopped")
        cell.status = "stopped"
        for task in list(cell.pipes):
            task.cancel()
        if cell.task is not None and not cell.task.done() and cell.task is not asyncio.current_task():
            cell.task.cancel()
        if cell.actor is not None:
            self._task(self._call_stopped(cell.actor), f"{cell.path}:stopped")
        error = ActorStopped(f"{cell.path} stopped ({reason})")
        if cell.current is not None and cell.current.reply is not None and not cell.current.reply.done():
            cell.current.reply.set_exception(error)
        cell.fail_waiting_callers(error)
        while not cell.mailbox.empty():
            envelope = cell.mailbox.get_nowait()
            self._publish("dead_letter", cell, type(envelope.message).__name__)
            if envelope.reply is not None and not envelope.reply.done():
                envelope.reply.set_exception(error)
        if cell.parent is not None and cell.parent.children.get(cell.name) is cell:
            del cell.parent.children[cell.name]
        for watcher in list(cell.watchers):
            if watcher.status != "stopped":
                watcher.ref.tell(Terminated(cell.ref, reason))
        self._publish("stopped", cell, reason)

    async def shutdown(self) -> None:
        if self.root is not None:
            self.stop(self.root.ref, "shutdown")
        pending = [task for task in self._tasks if task is not asyncio.current_task()]
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)

    def snapshot(self) -> list[dict]:
        """The actor tree as rows, for the console and for tests."""
        rows: list[dict] = []

        def walk(cell: Cell, depth: int) -> None:
            note = ""
            if cell.actor is not None:
                with suppress(Exception):
                    note = cell.actor.describe()
            rows.append({
                "path": cell.path, "name": cell.name or "/", "depth": depth,
                "parent": cell.parent.path if cell.parent else None, "status": cell.status,
                "incarnation": cell.incarnation, "restarts": cell.restarts,
                "mailbox": cell.mailbox.qsize(), "handled": cell.handled, "note": note,
            })
            for child in list(cell.children.values()):
                walk(child, depth + 1)

        if self.root is not None:
            walk(self.root, 0)
        return rows

    def _task(self, work: Awaitable[Any], name: str) -> asyncio.Task:
        task = asyncio.ensure_future(work)
        with suppress(AttributeError):
            task.set_name(name)
        self._tasks[task] = None
        task.add_done_callback(lambda done: self._tasks.pop(done, None))
        return task

    def _spawn(self, parent: Cell, factory: Callable[[], Actor], name: str, restart: str,
               mailbox_size: int, overflow: str) -> ActorRef:
        existing = parent.children.get(name)
        if existing is not None and existing.status != "stopped":
            raise ValueError(f"an actor named {name} already runs under {parent.path}")
        cell = Cell(self, factory, name, parent, restart, mailbox_size, overflow)
        parent.children[name] = cell
        cell.start()
        return cell.ref

    def _lookup(self, path: str) -> Cell | None:
        cell = self.root
        for part in [p for p in path.split("/") if p]:
            if cell is None:
                return None
            cell = cell.children.get(part)
        return cell if cell is not None and cell.status != "stopped" else None

    def _cell_of(self, target: ActorRef | Address | str) -> Cell | None:
        if isinstance(target, ActorRef):
            return target._cell
        return self._lookup(target.path if isinstance(target, Address) else target)

    def _publish(self, kind: str, cell: Cell, detail: str = "") -> None:
        self.events.publish(Event(kind, cell.path, detail, {"incarnation": cell.incarnation}, current_trace.get()))

    def _deliver(self, cell: Cell, envelope: Envelope) -> None:
        envelope.id = next(self._message_ids)
        if cell.status == "stopped":
            self._publish("dead_letter", cell, type(envelope.message).__name__)
            if envelope.reply is not None and not envelope.reply.done():
                envelope.reply.set_exception(ActorStopped(f"{cell.path} has stopped"))
            return
        try:
            cell.mailbox.put_nowait(envelope)
        except asyncio.QueueFull:
            self._publish("mailbox_full", cell, type(envelope.message).__name__)
            error = MailboxFull(f"the mailbox of {cell.path} is full")
            if envelope.reply is not None and not envelope.reply.done():
                envelope.reply.set_exception(error)
            if cell.overflow == "reject":
                raise error from None

    def _within_intensity(self, supervisor: Cell, strategy: Strategy) -> bool:
        at = now()
        times = supervisor.restart_times
        times.append(at)
        while times and at - times[0] > strategy.within:
            times.popleft()
        return len(times) <= strategy.max_restarts

    def _failed(self, cell: Cell, error: BaseException) -> None:
        if cell.status == "stopped":
            return
        cell.status = "failed"
        self._publish("failed", cell, f"{type(error).__name__}: {error}")
        parent = cell.parent
        if parent is None:
            self._publish("runtime_failed", cell, str(error))
            self.stop(cell.ref, "the root failed")
            return
        strategy = getattr(parent.actor, "supervision", None) or Strategy()
        directive = strategy.decide(error)
        if directive is Directive.RESTART and cell.restart_policy == "temporary":
            directive = Directive.STOP
        if directive is Directive.RESTART and not self._within_intensity(parent, strategy):
            self._publish("escalated", parent,
                          f"more than {strategy.max_restarts} restarts in {strategy.within:g}s under {parent.path}")
            directive = Directive.ESCALATE
        if directive is Directive.RESTART:
            siblings = [child for child in parent.children.values() if child.status != "stopped"]
            for target in strategy.targets(cell, siblings):
                self._restart(target)
        elif directive is Directive.STOP:
            self.stop(cell.ref, f"stopped after {type(error).__name__}")
        elif parent is self.root:
            self._publish("runtime_failed", parent, f"{cell.path} escalated {type(error).__name__}")
            self.stop(cell.ref, "escalated to the root")
        else:
            self.crash(parent.ref, f"escalated from {cell.path}: {error}")

    def _restart(self, cell: Cell) -> None:
        if cell.status in ("stopped", "restarting"):
            return
        old_task, old_actor = cell.task, cell.actor
        if old_task is not None and not old_task.done() and old_task is not asyncio.current_task():
            old_task.cancel()
        for task in list(cell.pipes):
            task.cancel()
        cell.pipes.clear()
        error = ActorCrashed(f"{cell.path} restarted before it replied")
        # The caller of the message in hand is waiting too, as are the callers whose replies were deferred.
        current = cell.current
        if current is not None and current.reply is not None and not current.reply.done():
            current.reply.set_exception(error)
        cell.fail_waiting_callers(error)
        for child in list(cell.children.values()):
            self.stop(child.ref, "parent restarting")
        cell.restarts += 1
        cell.status = "restarting"

        async def restart() -> None:
            if old_task is not None:
                await asyncio.gather(old_task, return_exceptions=True)
            if old_actor is not None:
                await self._call_stopped(old_actor)
            await cell._run(restarted=True)

        cell.task = self._task(restart(), cell.path)

    async def _call_stopped(self, actor: Actor) -> None:
        with suppress(Exception):
            await actor.stopped()
