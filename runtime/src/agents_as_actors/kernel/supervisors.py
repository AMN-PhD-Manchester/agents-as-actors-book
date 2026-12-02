"""Supervisors that start children, fixed or on request, and apply a restart strategy to them."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from .core import Actor
from .strategy import Strategy


@dataclass(frozen=True)
class ChildSpec:
    name: str
    factory: Callable[[], Actor]
    restart: str = "permanent"
    mailbox_size: int = 0
    overflow: str = "drop"


@dataclass(frozen=True)
class StartChild:
    """Asks a supervisor to start a child. Asking again for a running name returns the same child."""

    factory: Callable[[], Actor]
    name: str
    restart: str = "temporary"


@dataclass(frozen=True)
class StopChildren:
    reason: str = "stopped by supervisor"


class SpawnRefused(Exception):
    """A dynamic supervisor refused to start another child because its quota is used up."""


class Supervisor(Actor):
    """Starts a fixed list of children in order and supervises them with ``strategy``."""

    def __init__(self, children: list[ChildSpec] | tuple = (), strategy: Strategy | None = None):
        self.specs = list(children)
        self.supervision = strategy or Strategy()

    async def started(self) -> None:
        for spec in self.specs:
            self.ctx.spawn(spec.factory, spec.name, restart=spec.restart,
                           mailbox_size=spec.mailbox_size, overflow=spec.overflow)

    async def receive(self, message: Any) -> Any:
        if isinstance(message, StartChild):
            return self.ctx.child(message.name) or self.ctx.spawn(message.factory, message.name, restart=message.restart)
        if isinstance(message, StopChildren):
            for child in self.ctx.children:
                self.ctx.stop(child)
        return None

    def describe(self) -> str:
        return f"{self.supervision.kind}, {len(self.ctx.children)} children"


class DynamicSupervisor(Supervisor):
    """Starts children on request, up to ``max_children`` at a time, such as the sub-agents of one task."""

    def __init__(self, max_children: int = 4, strategy: Strategy | None = None):
        super().__init__((), strategy or Strategy(max_restarts=2, within=10.0))
        self.max_children = max_children

    async def receive(self, message: Any) -> Any:
        if isinstance(message, StartChild):
            existing = self.ctx.child(message.name)
            if existing is not None:
                return existing
            if len(self.ctx.children) >= self.max_children:
                self.ctx.publish("spawn_refused", f"{message.name} refused, {self.max_children} children already run")
                raise_later = self.ctx.defer()
                if raise_later is not None:
                    raise_later.set_exception(SpawnRefused(
                        f"cannot start {message.name}, the limit of {self.max_children} sub-agents is reached"))
                return None
            return self.ctx.spawn(message.factory, message.name, restart=message.restart)
        return await super().receive(message)

    def describe(self) -> str:
        return f"{len(self.ctx.children)} of {self.max_children} children"
