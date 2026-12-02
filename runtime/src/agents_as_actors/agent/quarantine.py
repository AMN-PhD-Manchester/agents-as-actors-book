"""A quarantined reader for untrusted text, after the dual-LLM pattern.

The quarantine is an actor whose one capability is a model that holds no tools. It reads text written by
someone outside the team, such as a ticket or a customer's email, and answers with a few fields,
which the actor checks before a field leaves it. A ``Reader`` says what to ask for and how to check
the answer, and the checks keep each field to a fixed set of values or to things that exist in the
world, which leaves an instruction hidden in the text nowhere to go. The session builds its task from
those checked fields and does not see the original text, which keeps it untainted. The title is free
text, so it is shown to people and kept out of the agent's context.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable

from ..kernel import Actor
from .model import Complete, ModelRequest


@dataclass(frozen=True)
class Reader:
    """What the quarantine asks its model for, and how it checks the answer.

    ``check`` receives the model's answer as a dict and returns the fields it keeps, or the reason it
    refuses the answer as a string. ``task`` builds the session's task from the kept fields and the
    task's id, and ``describe`` says in a few words what was kept, for the people watching.
    """

    prompt: str
    check: Callable[[dict], dict | str]
    task: Callable[[dict, str], str]
    describe: Callable[[dict], str] | None = None


@dataclass(frozen=True)
class Read:
    text: str
    task: str = ""


class Quarantine(Actor):
    def __init__(self, model, reader: Reader, timeout: float = 60.0):
        self.model = model
        self.reader = reader
        self.timeout = timeout
        self.read = 0
        self.rejected = 0

    async def receive(self, message: Any) -> Any:
        if not isinstance(message, Read):
            return None
        reply = self.ctx.defer()
        if reply is not None:
            work = self.ctx.background(self._read(message, reply))
            reply.add_done_callback(lambda done: work.cancel() if done.cancelled() else None)
        return None

    def describe(self) -> str:
        return f"no tools, read {self.read}, rejected {self.rejected}"

    async def _read(self, message: Read, reply) -> None:
        request = ModelRequest(agent="reader", system=self.reader.prompt,
                               transcript=[{"role": "user", "text": message.text}], max_tokens=300,
                               task=message.task, stream=False)
        try:
            answer = await self.model.ask(Complete(request), timeout=self.timeout)
            fields = check(answer.text, self.reader)
            if fields["ok"]:
                fields["task"] = self.reader.task(fields["fields"], message.task)
        except Exception as error:
            fields = {"ok": False, "reason": f"{type(error).__name__}: {error}"}
        self.read += 1
        self.rejected += not fields["ok"]
        self.ctx.publish("quarantined", self._summary(fields), task=message.task, ok=fields["ok"])
        if not reply.done():
            reply.set_result(fields)

    def _summary(self, fields: dict) -> str:
        if not fields["ok"]:
            return f"refused, {fields['reason']}"
        kept = fields["fields"]
        what = self.reader.describe(kept) if self.reader.describe else ", ".join(
            f"{name} {' and '.join(map(str, value)) if isinstance(value, list) else value}"
            for name, value in kept.items())
        return f"kept {what}, titled {fields['title']!r}, and dropped the rest"


def check(text: str, reader: Reader) -> dict:
    """The reader's answer reduced to fields that cannot hold instructions, or the reason it was refused."""
    try:
        answer = json.loads(text.strip().removeprefix("```json").removeprefix("```").removesuffix("```"))
    except json.JSONDecodeError:
        return {"ok": False, "reason": "the reader did not answer with JSON"}
    if not isinstance(answer, dict):
        return {"ok": False, "reason": "the reader did not answer with a JSON object"}
    kept = reader.check(answer)
    if isinstance(kept, str):
        return {"ok": False, "reason": kept}
    title = " ".join(str(answer.get("title", "")).split()[:8])
    return {"ok": True, "fields": kept, "title": title}
