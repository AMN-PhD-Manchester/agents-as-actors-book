"""Approval by a person, as an actor that stands in for the people who answer.

A session asks this actor before it runs a tool call that needs approval, and the actor holds the
request until someone decides through the console or the terminal, or answers at once when it runs
under the automatic policy. The automatic policy covers untainted calls alone, so a call from a
session that has read untrusted input always waits for a person. The session journals each
decision, so a session that restarts carries on with the answers it already has, and a request that
was waiting when the session crashed is asked again by the new incarnation.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass

from ..kernel import Actor
from .model import ToolCall, describe_call


@dataclass(frozen=True)
class ApprovalRequest:
    task: str
    agent: str
    call: ToolCall
    tainted: str = ""


@dataclass(frozen=True)
class Decide:
    call_id: str
    approved: bool
    note: str = ""


class Approvals(Actor):
    def __init__(self, automatic: bool = False):
        self.automatic = automatic

    async def started(self) -> None:
        self.waiting: dict[str, tuple[ApprovalRequest, asyncio.Future | None]] = {}

    async def receive(self, message):
        if isinstance(message, ApprovalRequest):
            return self._request(message)
        if isinstance(message, Decide):
            return self._decide(message)
        return None

    def describe(self) -> str:
        return "approves automatically" if self.automatic else f"{len(self.waiting)} waiting"

    def _request(self, request: ApprovalRequest) -> dict | None:
        call = request.call
        if self.automatic and not request.tainted:
            self.ctx.publish("approval_decided", f"{call.name} approved by policy", task=request.task,
                             call_id=call.id, tool=call.name, approved=True, by="policy")
            return {"approved": True, "note": "", "by": "policy"}
        self.waiting[call.id] = (request, self.ctx.defer())
        taint = f", and its session is tainted by {request.tainted}" if request.tainted else ""
        self.ctx.publish("approval_requested", f"{request.agent} wants to run {describe_call(call)}{taint}",
                         task=request.task, agent=request.agent, call_id=call.id, tool=call.name,
                         tainted=request.tainted)
        return None

    def _decide(self, decision: Decide) -> bool:
        entry = self.waiting.pop(decision.call_id, None)
        if entry is None:
            return False
        request, reply = entry
        if reply is not None and not reply.done():
            reply.set_result({"approved": decision.approved, "note": decision.note, "by": "operator"})
        verdict = "approved" if decision.approved else "declined"
        self.ctx.publish("approval_decided", f"{request.call.name} {verdict}", task=request.task,
                         call_id=decision.call_id, tool=request.call.name, approved=decision.approved, by="operator")
        return True
