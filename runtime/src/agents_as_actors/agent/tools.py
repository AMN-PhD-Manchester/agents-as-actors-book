"""Tools as actors, each with an effect class that decides how a call may be repeated.

A tool also says whether its results can be trusted. Results from an untrusted source, such as a
third-party MCP server, come back marked as tainted, and a session that reads them is tainted too.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from enum import Enum
from typing import Any, Awaitable, Callable

from ..kernel import Actor
from .model import ToolCall, ToolSpec


class EffectClass(Enum):
    PURE = "pure"                  # leaves the world as it was, safe to repeat
    IDEMPOTENT = "idempotent"      # repeating it with the same input leaves the same result
    COMPENSABLE = "compensable"    # changes the world, and a later action can undo it
    IRREVERSIBLE = "irreversible"  # cannot be undone, so it must happen at most once per key


class ToolError(Exception):
    """An expected failure that goes back to the model as an error result."""


class OutcomeUnknown(Exception):
    """The tool may or may not have changed the world, as when an acknowledgement is lost."""


@dataclass
class Tool:
    name: str
    description: str
    input_schema: dict
    effect: EffectClass
    run: Callable[[dict, str], Awaitable[str]]
    lookup: Callable[[str], Awaitable[str | None]] | None = None
    key_scope: str = "call"
    key_by: tuple[str, ...] = ()
    timeout: float = 30.0
    strict: bool = True
    trusted: bool = True

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(self.name, self.description, self.input_schema, self.strict)


@dataclass(frozen=True)
class Invoke:
    call: ToolCall
    task: str


@dataclass(frozen=True)
class ToolOutcome:
    id: str
    content: str
    is_error: bool = False
    tainted: str = ""


class ToolActor(Actor):
    """Runs one tool, one call at a time, which also serialises calls that share its resource.

    Calls to compensable and irreversible tools go through the effect ledger under an idempotency
    key. With ``key_scope="call"`` the key comes from the task and the call id, and with
    ``key_scope="task"`` it comes from the task without the call id, which allows one such effect per task even
    when the model asks for it again under a new call id. ``key_by`` adds the named arguments to a task's key,
    which allows one effect per task and per value, such as one refund per order.
    """

    def __init__(self, tool: Tool, ledger):
        self.tool = tool
        self.ledger = ledger
        self.calls = 0

    async def receive(self, message: Any) -> Any:
        if not isinstance(message, Invoke):
            return None
        self.calls += 1
        tool, call = self.tool, message.call
        if tool.key_scope == "task":
            key = "/".join([message.task, tool.name, *(str(call.input.get(name, "")) for name in tool.key_by)])
        else:
            key = f"{message.task}/{call.id}"
        timeout = min(tool.timeout, self.ctx.remaining(tool.timeout))
        taint = "" if tool.trusted else tool.name
        try:
            if tool.effect in (EffectClass.COMPENSABLE, EffectClass.IRREVERSIBLE):
                content = await self.ledger.run(key, tool, call.input, notify=self.ctx.publish)
            else:
                content = await asyncio.wait_for(tool.run(call.input, key), timeout)
        except ToolError as error:
            return ToolOutcome(call.id, str(error), True, taint)
        except asyncio.TimeoutError:
            return ToolOutcome(call.id, f"{tool.name} did not finish within {timeout:.0f}s", True)
        return ToolOutcome(call.id, content, tainted=taint)

    def describe(self) -> str:
        trust = "" if self.tool.trusted else ", untrusted"
        return f"{self.tool.effect.value}{trust}, {self.calls} calls"
