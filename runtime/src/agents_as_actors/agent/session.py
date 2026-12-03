"""The agent session, which is the agent loop rebuilt as an actor.

Each step asks the model, asks a person to approve the tool calls that need it, runs the tool calls
the model asked for, or compacts the context, and all of these run as piped work, which leaves the
mailbox free for steering and cancellation while a call is in flight. Each decision is written to
the journal before the session acts on it, so a restarted session replays its journal and continues
from the last recorded step, with the approvals and the compacted context it had, and the effect
ledger stops side effects from happening twice.

A session is tainted once untrusted text enters its context, from a task written outside the team,
an untrusted tool or a tainted sub-agent, and from then on its calls with side effects wait for a
person. A task from outside the team goes to the quarantine first when there is one, and the session
starts from the checked fields that come back, which keeps it untainted.
"""
from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from typing import Any, Callable

from ..kernel import (Actor, ActorCrashed, DynamicSupervisor, PipeResult, SpawnRefused, StartChild, StopChildren,
                      Strategy)
from .approvals import ApprovalRequest
from .quarantine import Read
from .journal import Journal
from .model import (Complete, ModelError, ModelReply, ModelRequest, RetryableModelError, ToolCall, ToolSpec,
                    describe_call, estimate_tokens)
from .tools import Invoke, ToolOutcome

FINISHED = ("done", "failed", "stopped", "refused", "cancelled")

COMPACT_PROMPT = (
    "You summarize an agent's work on a task so that it can carry on with a shorter context. Keep the decisions it "
    "made, the files and facts it learned, the tool results that still matter and what remains to be done, in plain "
    "prose of at most 200 words."
)
SUMMARY_HEADER = "The earlier work on this task was compacted into this summary, and the journal keeps all of it."


@dataclass(frozen=True)
class RunTask:
    text: str
    trusted: bool = True
    source: str = "the task, written outside the team"


@dataclass(frozen=True)
class Steer:
    """New input for a running task, added to the transcript before the next model call."""

    text: str


@dataclass(frozen=True)
class Cancel:
    reason: str = "cancelled"


@dataclass(frozen=True)
class Step:
    pass


@dataclass
class SubAgent:
    """A tool that runs as a child agent. ``make`` builds the child's spec and first message from the tool input."""

    spec: ToolSpec
    make: Callable[[dict], tuple["AgentSpec", str]]


@dataclass
class AgentSpec:
    name: str
    system_prompt: str
    model: Any
    tools: dict[str, Any] = field(default_factory=dict)
    tool_specs: list[ToolSpec] = field(default_factory=list)
    subagents: dict[str, SubAgent] = field(default_factory=dict)
    title_model: Any = None
    max_steps: int = 20
    token_budget: int = 400_000
    step_timeout: float = 120.0
    max_subagents: int = 2
    compact_model: Any = None
    context_limit: int = 100_000
    keep_recent: int = 3
    approver: Any = None
    needs_approval: frozenset[str] = frozenset()
    approval_timeout: float = 600.0
    effectful: frozenset[str] = frozenset()
    quarantine: Any = None


class AgentSession(Actor):
    # Sub-agents are transient children of this session's dynamic supervisor, so a crashed one restarts and
    # resumes from its journal, and the supervisor's restart intensity stops one that keeps failing.
    supervision = Strategy(max_restarts=2, within=10.0)

    def __init__(self, spec: AgentSpec, journal: Journal, task_id: str):
        self.spec = spec
        self.journal = journal
        self.task_id = task_id

    async def started(self) -> None:
        self.transcript: list[dict] = []
        self.task_text = ""
        self.tainted = ""
        self.unread = ""
        self.source = ""
        self.decisions: dict[str, dict] = {}
        self.compactions = 0
        self.compact_after = 0
        self.status = "new"
        self.final = ""
        self.step = 0
        self.tokens = 0
        self.in_flight: str | None = None
        self.waiters: list[asyncio.Future] = []
        self.queued_steers: list[str] = []
        if self.spec.subagents:
            self.ctx.spawn(lambda: DynamicSupervisor(self.spec.max_subagents), "subagents")
        for kind, payload in self.journal.events(self.task_id):
            self._apply(kind, payload)
        if self.status == "running":
            self.ctx.publish("resumed", f"{self.task_id} resumes after step {self.step}",
                             task=self.task_id, step=self.step)
            self.ctx.self_ref.tell(Step())
        elif self.status == "reading":
            self._quarantine()

    async def receive(self, message: Any) -> Any:
        if isinstance(message, RunTask):
            self._run_task(message)
        elif isinstance(message, Step):
            self._step()
        elif isinstance(message, PipeResult):
            self._on_result(message)
        elif isinstance(message, Steer):
            return self._steer(message.text)
        elif isinstance(message, Cancel):
            self._cancel(message.reason)
        return None

    def describe(self) -> str:
        compacted = f", compacted {self.compactions}x" if self.compactions else ""
        tainted = ", tainted" if self.tainted else ""
        return f"{self.spec.name}, {self.status}{tainted}, step {self.step}, {self.tokens} tokens{compacted}"

    def _record(self, kind: str, payload: dict) -> None:
        self.journal.append(self.task_id, kind, payload)
        self._apply(kind, payload)

    def _apply(self, kind: str, payload: dict) -> None:
        if kind == "unread":
            self.status = "reading"
            self.unread, self.source = payload["text"], payload["source"]
        elif kind == "task":
            self.status = "running"
            self.task_text = payload["text"]
            self.tainted = payload.get("tainted", "")
            self.transcript.append({"role": "user", "text": payload["text"]})
        elif kind == "steer":
            self.transcript.append({"role": "user", "text": payload["text"]})
        elif kind == "model_reply":
            self.step += 1
            self.tokens += sum(payload.get("usage", {}).values())
            self.transcript.append({"role": "assistant", **payload})
        elif kind == "tool_result":
            self.tainted = self.tainted or payload.get("tainted", "")
            if not self.transcript or self.transcript[-1]["role"] != "tool":
                self.transcript.append({"role": "tool", "results": []})
            self.transcript[-1]["results"].append(payload)
        elif kind == "approval":
            self.decisions[payload["id"]] = payload
        elif kind == "compacted":
            self.compactions += 1
            self.tokens += sum(payload.get("usage", {}).values())
            summary = {"role": "user", "text": f"{self.task_text}\n\n{SUMMARY_HEADER}\n\n{payload['summary']}"}
            self.transcript = [summary] + self.transcript[payload["upto"]:]
        elif kind == "final":
            self.status = payload["status"]
            self.final = payload["text"]

    def _pending_calls(self) -> list[ToolCall]:
        for index in range(len(self.transcript) - 1, -1, -1):
            entry = self.transcript[index]
            if entry["role"] == "assistant":
                answered = {result["id"] for later in self.transcript[index + 1:] if later["role"] == "tool"
                            for result in later["results"]}
                return [ToolCall(**call) for call in entry.get("tool_calls", []) if call["id"] not in answered]
        return []

    def _run_task(self, message: RunTask) -> None:
        waiter = self.ctx.defer()
        if self.status in FINISHED:
            if waiter is not None:
                waiter.set_result({"status": self.status, "text": self.final, "tainted": self.tainted})
            return
        if waiter is not None:
            self.waiters.append(waiter)
        if self.status == "new" and not message.trusted and self.spec.quarantine is not None:
            self._record("unread", {"text": message.text, "source": message.source})
            self._quarantine()
        elif self.status == "new":
            self._start(message.text, "" if message.trusted else message.source)
        self.ctx.self_ref.tell(Step())

    def _start(self, text: str, tainted: str, title: str = "") -> None:
        self._record("task", {"text": text, "agent": self.spec.name, "tainted": tainted})
        self.ctx.publish("task_started", text, task=self.task_id, agent=self.spec.name)
        self.ctx.publish("message", text, task=self.task_id, agent=self.spec.name, role="user")
        if tainted:
            self._announce_taint()
        if title:
            self.ctx.publish("title", title, task=self.task_id)
        else:
            self._request_title(text)

    def _quarantine(self) -> None:
        self.in_flight = "quarantine"
        self.ctx.publish("message", f"{self.source}, sent to the quarantine unread",
                         task=self.task_id, agent=self.spec.name, role="user")
        self.ctx.pipe(self.spec.quarantine.ask(Read(self.unread, self.task_id), timeout=self.spec.step_timeout),
                      ("quarantine", self.step))

    def _announce_taint(self) -> None:
        self.ctx.publish("tainted", f"{self.task_id} is tainted by {self.tainted}, so its side effects wait for a "
                         "person", task=self.task_id, agent=self.spec.name, source=self.tainted)

    def _steer(self, text: str) -> str:
        if self.status != "running":
            return f"{self.task_id} is {self.status}"
        if self.in_flight == "tools" or self._pending_calls():
            self.queued_steers.append(text)
        else:
            self._record("steer", {"text": text})
        self.ctx.publish("message", text, task=self.task_id, agent=self.spec.name, role="user")
        return "added to the task"

    def _cancel(self, reason: str) -> None:
        self.ctx.cancel_pipes()
        self.in_flight = None
        subagents = self.ctx.child("subagents")
        if subagents is not None:
            subagents.tell(StopChildren(reason))
        if self.status == "running":
            self._finish("cancelled", f"Cancelled, {reason}.")

    def _step(self) -> None:
        if self.status != "running" or self.in_flight:
            return
        pending = self._pending_calls()
        waiting = [call for call in pending if call.id not in self.decisions and (
            call.name in self.spec.needs_approval or (self.tainted and call.name in self.spec.effectful))]
        if waiting and self.spec.approver is not None:
            self.in_flight = "approval"
            self.ctx.pipe(self._ask_approval(waiting), ("approval", self.step))
            return
        if pending:
            self.in_flight = "tools"
            for call in pending:
                self.ctx.publish("message", describe_call(call), task=self.task_id, agent=self.spec.name,
                                 role="tool_call", tool=call.name, call_id=call.id)
            self.ctx.pipe(self._run_tools(pending), ("tools", self.step))
            return
        if self.step >= self.spec.max_steps:
            self._finish("stopped", f"Stopped after {self.step} model calls, the step limit for this task.")
            return
        if self.tokens >= self.spec.token_budget:
            self._finish("stopped", f"Stopped after using {self.tokens} tokens, the budget for this task.")
            return
        cut = self._compaction_cut()
        if cut:
            self._compact(cut)
            return
        self.in_flight = "model"
        request = ModelRequest(agent=self.spec.name, system=self.spec.system_prompt, transcript=list(self.transcript),
                               tools=self.spec.tool_specs + [sub.spec for sub in self.spec.subagents.values()],
                               task=self.task_id)
        self.ctx.publish("model_call", f"step {self.step}", task=self.task_id, agent=self.spec.name, step=self.step)
        self.ctx.pipe(self.spec.model.ask(Complete(request), timeout=self.spec.step_timeout), ("model", self.step))

    def _on_result(self, result: PipeResult) -> None:
        kind = result.tag[0]
        if kind == "title":
            reply = result.value if result.error is None else ModelReply()
            self.ctx.publish("model_reply", reply.provider, task=self.task_id, agent="titler", step="title",
                             provider=reply.provider, usage=reply.usage, stop=reply.stop, tool_calls=0,
                             error=str(result.error) if result.error else "")
            if result.error is None and reply.text.strip():
                self.ctx.publish("title", reply.text.strip(), task=self.task_id)
            return
        if result.tag[1] != self.step or self.in_flight != kind:
            return  # a stale result from an earlier step
        self.in_flight = None
        if result.error is not None and kind == "compact":
            # A summary that fails leaves the context as it was, and the task goes on without it.
            self.ctx.publish("model_reply", "", task=self.task_id, agent="compactor", step="compact",
                             error=str(result.error))
            self.compact_after = self.step + 1
            self.ctx.self_ref.tell(Step())
            return
        if result.error is not None:
            if isinstance(result.error, ModelError) and not isinstance(result.error, RetryableModelError):
                self._finish("failed", f"The model request failed, {result.error}")
                return
            # Let it crash. The supervisor restarts the session, which resumes from its journal.
            raise result.error
        if kind == "model":
            self._on_reply(result.value)
        elif kind == "approval":
            self._on_decisions(result.value)
        elif kind == "quarantine":
            self._on_quarantined(result.value)
        elif kind == "compact":
            self._on_compacted(result.value, *result.tag[2:])
        else:
            self._on_outcomes(result.value)

    def _on_reply(self, reply: ModelReply) -> None:
        self.ctx.publish("model_reply", reply.provider, task=self.task_id, agent=self.spec.name, step=self.step,
                         provider=reply.provider, usage=reply.usage, stop=reply.stop, tool_calls=len(reply.tool_calls))
        self._record("model_reply", reply.to_dict())
        if reply.text:
            self.ctx.publish("message", reply.text, task=self.task_id, agent=self.spec.name, role="assistant")
        if reply.stop == "refusal":
            self._finish("refused", reply.text or "The model declined this request.")
        elif reply.tool_calls or reply.stop == "pause_turn":
            self.ctx.self_ref.tell(Step())
        else:
            self._finish("done", reply.text)

    def _on_quarantined(self, fields: dict) -> None:
        if fields["ok"]:
            self._start(fields["task"], "", title=fields["title"])
        else:
            self._start(self.unread, f"{self.source}, which the quarantine refused because {fields['reason']}")
        self.ctx.self_ref.tell(Step())

    def _on_outcomes(self, outcomes: list[ToolOutcome]) -> None:
        names = {call.id: call.name for call in self._pending_calls()}
        clean = not self.tainted
        for outcome in outcomes:
            self._record("tool_result", {"id": outcome.id, "content": outcome.content, "is_error": outcome.is_error,
                                         "tainted": outcome.tainted})
            first_line = outcome.content.strip().splitlines()[0] if outcome.content.strip() else ""
            self.ctx.publish("message", first_line[:160], task=self.task_id, agent=self.spec.name,
                             role="tool_error" if outcome.is_error else "tool_result", tool=names.get(outcome.id, ""),
                             call_id=outcome.id)
        if clean and self.tainted:
            self._announce_taint()
        self._flush_steers()
        self.ctx.self_ref.tell(Step())

    def _on_decisions(self, decisions: list[dict]) -> None:
        for decision in decisions:
            self._record("approval", decision)
            if not decision["approved"]:
                note = f" {decision['note']}" if decision.get("note") else ""
                self._record("tool_result", {"id": decision["id"], "is_error": True,
                                             "content": f"A person declined this call.{note}"})
                self.ctx.publish("message", f"declined{note}", task=self.task_id, agent=self.spec.name,
                                 role="tool_error", tool=decision["tool"], call_id=decision["id"])
        if not self._pending_calls():
            self._flush_steers()
        self.ctx.self_ref.tell(Step())

    def _on_compacted(self, reply: ModelReply, cut: int, before: int) -> None:
        self.ctx.publish("model_reply", reply.provider, task=self.task_id, agent="compactor", step="compact",
                         provider=reply.provider, usage=reply.usage, stop=reply.stop, tool_calls=0)
        summary = reply.text.strip()
        if not summary:
            self.compact_after = self.step + 1
        else:
            self._record("compacted", {"upto": cut, "summary": summary, "usage": reply.usage})
            after = self._context_size()
            self.ctx.publish("compacted", f"summarized {cut} earlier entries, about {before} tokens down to {after}",
                             task=self.task_id, agent=self.spec.name, entries=cut, before=before, after=after)
        self.ctx.self_ref.tell(Step())

    def _flush_steers(self) -> None:
        for text in self.queued_steers:
            self._record("steer", {"text": text})
        self.queued_steers.clear()

    def _finish(self, status: str, text: str) -> None:
        self._record("final", {"status": status, "text": text})
        self.ctx.publish("task_finished", text, task=self.task_id, agent=self.spec.name, status=status)
        for waiter in self.waiters:
            if not waiter.done():
                waiter.set_result({"status": status, "text": text, "tainted": self.tainted})
        self.waiters.clear()

    def _request_title(self, text: str) -> None:
        if self.spec.title_model is None:
            return
        request = ModelRequest(agent="titler", system="You write short titles for the tasks people give an agent.",
                               transcript=[{"role": "user", "text": f"Write a title of at most eight words for "
                                                                    f"this task.\n\n{text}"}],
                               max_tokens=200, task=self.task_id, stream=False)
        self.ctx.publish("model_call", "title", task=self.task_id, agent="titler", step="title")
        self.ctx.pipe(self.spec.title_model.ask(Complete(request), timeout=30), ("title",))

    def _context_size(self) -> int:
        return estimate_tokens(self.spec.system_prompt + json.dumps(self.transcript, default=str))

    def _compaction_cut(self) -> int:
        """Where to cut the transcript, keeping the last few model turns whole, or 0 to leave it as it is."""
        if self.step < self.compact_after or self._context_size() <= self.spec.context_limit:
            return 0
        turns = [index for index, entry in enumerate(self.transcript) if entry["role"] == "assistant"]
        if len(turns) <= self.spec.keep_recent or turns[-self.spec.keep_recent] < 2:
            return 0
        return turns[-self.spec.keep_recent]

    def _compact(self, cut: int) -> None:
        self.in_flight = "compact"
        request = ModelRequest(agent="compactor", system=COMPACT_PROMPT,
                               transcript=[{"role": "user", "text": _render(self.transcript[:cut])}],
                               max_tokens=1000, task=self.task_id, stream=False)
        self.ctx.publish("model_call", "compact", task=self.task_id, agent="compactor", step="compact")
        model = self.spec.compact_model or self.spec.model
        self.ctx.pipe(model.ask(Complete(request), timeout=self.spec.step_timeout),
                      ("compact", self.step, cut, self._context_size()))

    async def _ask_approval(self, calls: list[ToolCall]) -> list[dict]:
        async def ask(call: ToolCall) -> dict:
            try:
                request = ApprovalRequest(self.task_id, self.spec.name, call, self.tainted)
                answer = await self.spec.approver.ask(request, timeout=self.spec.approval_timeout)
            except asyncio.TimeoutError:
                answer = {"approved": False, "by": "timeout",
                          "note": f"No one answered within {self.spec.approval_timeout:.0f}s."}
            return {"id": call.id, "tool": call.name, **answer}

        return list(await asyncio.gather(*(ask(call) for call in calls)))

    async def _run_tools(self, calls: list[ToolCall]) -> list[ToolOutcome]:
        async def run(call: ToolCall) -> ToolOutcome:
            try:
                if call.name in self.spec.subagents:
                    return await self._run_subagent(call)
                tool = self.spec.tools.get(call.name)
                if tool is None:
                    return ToolOutcome(call.id, f"{call.name} is not available to the {self.spec.name} agent", True)
                return await tool.ask(Invoke(call, self.task_id), timeout=self.spec.step_timeout)
            except SpawnRefused as error:
                return ToolOutcome(call.id, str(error), True)
            except Exception as error:
                return ToolOutcome(call.id, f"{call.name} failed, {type(error).__name__}: {error}", True)

        return list(await asyncio.gather(*(run(call) for call in calls)))

    async def _run_subagent(self, call: ToolCall) -> ToolOutcome:
        child_spec, prompt = self.spec.subagents[call.name].make(call.input)
        child_task = f"{self.task_id}.{call.id}"
        supervisor = self.ctx.child("subagents")
        if supervisor is None:
            return ToolOutcome(call.id, "the sub-agent supervisor is not running", True)
        journal = self.journal
        child = await supervisor.ask(StartChild(lambda: AgentSession(child_spec, journal, child_task),
                                                f"{child_spec.name}-{call.id}", restart="transient"), timeout=5)
        try:
            for attempt in range(3):
                try:
                    task = RunTask(prompt, not self.tainted, f"its parent's context, tainted by {self.tainted}")
                    outcome = await child.ask(task, timeout=self.spec.step_timeout)
                    break
                except ActorCrashed:
                    # The sub-agent restarted and continues from its journal, so wait for the new incarnation.
                    if not child.alive or attempt == 2:
                        raise
        finally:
            self.ctx.system.stop(child, "sub-agent finished")
        tainted = outcome.get("tainted") and f"the {child_spec.name} sub-agent, tainted by {outcome['tainted']}"
        return ToolOutcome(call.id, outcome["text"], outcome["status"] != "done", tainted or "")


def _render(entries: list[dict]) -> str:
    """The part of a transcript being compacted, as plain text for the model that summarizes it."""
    names: dict[str, str] = {}
    lines = []
    for entry in entries:
        if entry["role"] == "user":
            lines.append(f"User: {_one_line(entry['text'], 2000)}")
        elif entry["role"] == "assistant":
            if entry.get("text"):
                lines.append(f"Agent: {_one_line(entry['text'], 2000)}")
            for call in entry.get("tool_calls", []):
                names[call["id"]] = call["name"]
                lines.append(f"Agent called {describe_call(ToolCall(**call))}")
        elif entry["role"] == "tool":
            for result in entry["results"]:
                outcome = "failed with" if result.get("is_error") else "returned"
                lines.append(f"{names.get(result['id'], 'A tool')} {outcome} {_one_line(result['content'], 600)}")
    return "\n".join(lines)


def _one_line(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit - 3] + "..."
