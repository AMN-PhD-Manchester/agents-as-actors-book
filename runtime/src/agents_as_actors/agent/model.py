"""Model calls as an actor, with a provider interface behind it.

A provider turns a request into a reply for one model API. The model actor sits in front of one or
more providers and owns what a production harness needs around them, which is a concurrency limit,
timeouts that respect the caller's deadline, retries with backoff and jitter, and failover from one
provider to the next. Text that a provider streams goes out on the event bus as it arrives, so the
console can show a reply being written while the session waits for the whole of it.
"""
from __future__ import annotations

import asyncio
import json
import random
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Protocol

from ..kernel import Actor
from ..kernel.core import now


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    input_schema: dict
    strict: bool = True


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    input: dict


@dataclass
class ModelReply:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    stop: str = "end_turn"
    raw: list | None = None
    provider: str = ""
    usage: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"text": self.text, "tool_calls": [asdict(call) for call in self.tool_calls], "stop": self.stop,
                "raw": self.raw, "provider": self.provider, "usage": self.usage}


@dataclass
class ModelRequest:
    """What an agent sends to a model.

    ``transcript`` is provider-neutral. Its entries are ``{"role": "user", "text": ...}``,
    ``{"role": "assistant", "text": ..., "tool_calls": [...], "raw": ..., "provider": ...}`` and
    ``{"role": "tool", "results": [{"id": ..., "content": ..., "is_error": ...}]}``.
    """

    agent: str
    system: str
    transcript: list[dict]
    tools: list[ToolSpec] = field(default_factory=list)
    max_tokens: int | None = None
    task: str = ""
    stream: bool = True


class ModelError(Exception):
    """A model request failed in a way that repeating it will not fix, such as a malformed request."""


class RetryableModelError(ModelError):
    """A model request failed in a way that may pass on a later attempt, such as a rate limit."""

    def __init__(self, message: str, retry_after: float | None = None):
        super().__init__(message)
        self.retry_after = retry_after


class ModelProvider(Protocol):
    name: str

    async def complete(self, request: ModelRequest, timeout: float,
                       on_text: Callable[[str], None] | None = None) -> ModelReply: ...


@dataclass(frozen=True)
class Complete:
    request: ModelRequest


class ModelActor(Actor):
    """Serves model requests from many agents through a bounded number of concurrent calls."""

    def __init__(self, providers: list[ModelProvider], *, max_retries: int = 2, base_delay: float = 0.25,
                 call_timeout: float = 120.0, concurrency: int = 2, seed: int = 0):
        self.providers = list(providers)
        self.max_retries = max_retries
        self.base_delay = base_delay
        self.call_timeout = call_timeout
        self.concurrency = concurrency
        self.seed = seed

    async def started(self) -> None:
        self.slots = asyncio.Semaphore(self.concurrency)
        self.random = random.Random(self.seed)
        self.in_flight = 0
        self.waiting = 0

    async def receive(self, message: Any) -> Any:
        if isinstance(message, Complete):
            reply = self.ctx.defer()
            work = self.ctx.background(self._serve(message.request, reply, self.ctx.deadline))
            if reply is not None:
                # A caller that gives up or dies cancels the call it was waiting for, which frees the slot.
                reply.add_done_callback(lambda done: work.cancel() if done.cancelled() else None)
        return None

    async def _serve(self, request: ModelRequest, reply: asyncio.Future | None, deadline: float | None) -> None:
        try:
            result = await self._complete(request, deadline)
        except Exception as error:
            if reply is not None and not reply.done():
                reply.set_exception(error)
            return
        if reply is not None and not reply.done():
            reply.set_result(result)

    async def _complete(self, request: ModelRequest, deadline: float | None) -> ModelReply:
        self.waiting += 1
        try:
            await self.slots.acquire()
        finally:
            self.waiting -= 1
        self.in_flight += 1
        try:
            return await self._with_failover(request, deadline)
        finally:
            self.in_flight -= 1
            self.slots.release()

    async def _with_failover(self, request: ModelRequest, deadline: float | None) -> ModelReply:
        last_error: ModelError = ModelError("no model provider is configured")
        for index, provider in enumerate(self.providers):
            for attempt in range(self.max_retries + 1):
                budget = self.call_timeout if deadline is None else min(self.call_timeout, deadline - now())
                if budget <= 0:
                    raise RetryableModelError("the deadline passed before the model answered")
                delay = None
                stream = _TextStream(self.ctx, request) if request.stream else None
                try:
                    return await asyncio.wait_for(
                        provider.complete(request, budget, stream.write if stream else None), budget)
                except RetryableModelError as error:
                    last_error, delay = error, error.retry_after
                except asyncio.TimeoutError:
                    last_error = RetryableModelError(f"{provider.name} gave no answer within {budget:.1f}s")
                finally:
                    if stream is not None:
                        stream.flush()
                if attempt == self.max_retries:
                    break
                if delay is None:
                    delay = self.base_delay * 2 ** attempt * (0.5 + self.random.random())
                self.ctx.publish("model_retry", f"{provider.name}, {last_error}, retrying in {delay:.2f}s",
                                 provider=provider.name, attempt=attempt + 1, task=request.task)
                await asyncio.sleep(delay)
            if index + 1 < len(self.providers):
                self.ctx.publish("model_failover", f"{provider.name} failed, trying {self.providers[index + 1].name}",
                                 task=request.task)
        raise last_error

    def describe(self) -> str:
        names = ", ".join(provider.name for provider in self.providers)
        return f"{self.in_flight} in flight, {self.waiting} waiting, {names}"


class _TextStream:
    """Gathers streamed text and publishes it a few times a second, which keeps the event bus quiet."""

    def __init__(self, ctx, request: ModelRequest, interval: float = 0.1):
        self.ctx = ctx
        self.request = request
        self.interval = interval
        self.parts: list[str] = []
        self.last = now()

    def write(self, text: str) -> None:
        self.parts.append(text)
        if now() - self.last >= self.interval:
            self.flush()

    def flush(self) -> None:
        if self.parts:
            self.ctx.publish("model_text", "".join(self.parts), task=self.request.task, agent=self.request.agent)
            self.parts.clear()
        self.last = now()


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def describe_call(call: ToolCall) -> str:
    shown = ", ".join(f"{key}={_short(value)}" for key, value in call.input.items())
    return f"{call.name}({shown})"


def _short(value: Any) -> str:
    text = str(value).replace("\n", " ")
    return repr(text if len(text) <= 40 else text[:37] + "...")


class ScriptedModel:
    """A deterministic stand-in for a model, driven by a policy function.

    It makes the labs and tests repeatable, and ``fail_next`` and ``extra_latency`` let a test or the
    console make it overloaded or slow. It streams its text a word at a time, ``word_delay`` apart.
    """

    def __init__(self, policy: Callable[[ModelRequest], ModelReply], name: str = "scripted",
                 latency: tuple[float, float] = (0.0, 0.0), seed: int = 0, word_delay: float = 0.0):
        self.policy = policy
        self.name = name
        self.latency = latency
        self.word_delay = word_delay
        self.random = random.Random(seed)
        self.calls = 0
        self.fail_next = 0
        self.extra_latency = 0.0

    async def complete(self, request: ModelRequest, timeout: float,
                       on_text: Callable[[str], None] | None = None) -> ModelReply:
        self.calls += 1
        await asyncio.sleep(self.random.uniform(*self.latency) + self.extra_latency)
        if self.fail_next > 0:
            self.fail_next -= 1
            raise RetryableModelError(f"{self.name} is overloaded")
        reply = self.policy(request)
        reply.provider = self.name
        if on_text is not None:
            for word in re.findall(r"\S+\s*", reply.text):
                on_text(word)
                await asyncio.sleep(self.word_delay)
        if not reply.usage:
            prompt = request.system + json.dumps(request.transcript, default=str)
            reply.usage = {"input_tokens": estimate_tokens(prompt),
                           "output_tokens": estimate_tokens(reply.text) + 30 * len(reply.tool_calls)}
        return reply
