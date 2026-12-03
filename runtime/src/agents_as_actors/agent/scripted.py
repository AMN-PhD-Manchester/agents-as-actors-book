"""Helpers for writing scripted policies, which stand in for a model so that an agent runs offline.

A policy reads the transcript and decides the next step much as a model would, which lets the
runtime around it be exercised and broken repeatably. These helpers read a transcript
in the shape the session keeps it, give out call ids that stay unique after compaction, retry the
calls that failed, and play the small model's two jobs, titles and summaries, for all applications.
"""
from __future__ import annotations

import re
from typing import Callable

from .model import ModelReply, ModelRequest, ToolCall


def exchanges(transcript: list[dict]) -> list[tuple[dict, dict | None]]:
    """The tool calls in the transcript, with their results once they have them."""
    results = {r["id"]: r for entry in transcript if entry["role"] == "tool" for r in entry["results"]}
    return [(call, results.get(call["id"])) for entry in transcript if entry["role"] == "assistant"
            for call in entry.get("tool_calls", [])]


def last_step(transcript: list[dict]) -> list[tuple[dict, dict | None]]:
    """The calls of the most recent step that used tools, with their results."""
    results = {r["id"]: r for entry in transcript if entry["role"] == "tool" for r in entry["results"]}
    for entry in reversed(transcript):
        if entry["role"] == "assistant" and entry.get("tool_calls"):
            return [(call, results.get(call["id"])) for call in entry["tool_calls"]]
    return []


def caller(transcript: list[dict]) -> Callable[..., ToolCall]:
    """Makes tool calls whose ids stay unique after compaction, which drops earlier turns from the transcript."""
    used = [int(match.group(1)) for entry in transcript if entry["role"] == "assistant"
            for call in entry.get("tool_calls", []) if (match := re.match(r"call_(\d+)_", call["id"]))]
    step = max(sum(1 for entry in transcript if entry["role"] == "assistant"), max(used, default=-1) + 1)
    counter = iter(range(1, 100))
    return lambda name, **arguments: ToolCall(f"call_{step}_{next(counter)}", name, arguments)


def retry_failed(transcript: list[dict], calls, call) -> ModelReply | None:
    """Tries the calls that failed in the last step once more, and gives up on a tool that has failed twice."""
    failed = [(c, r) for c, r in last_step(transcript) if r and r["is_error"]]
    if not failed:
        return None
    for c, r in failed:
        if sum(1 for c2, r2 in calls if c2["name"] == c["name"] and r2 and r2["is_error"]) >= 2:
            return ModelReply(f"I could not finish because {c['name']} kept failing. {r['content']}")
    names = ", ".join(sorted({c["name"] for c, _ in failed}))
    return ModelReply(f"{names} failed, so I will try again.", [call(c["name"], **c["input"]) for c, _ in failed])


def succeeded(calls, name: str) -> list[dict]:
    """The results of the calls to a tool that succeeded."""
    return [result for c, result in calls if c["name"] == name and result and not result["is_error"]]


def summarized(transcript: list[dict]) -> set[str]:
    """The calls a compaction summary says succeeded, which a policy counts as done, as a model would."""
    found = re.findall(r"The calls that succeeded were ([^.]+)\.", transcript[0]["text"]) if transcript else []
    return {name for names in found for name in names.split(", ")}


def done(transcript: list[dict]) -> set[str]:
    """The tools that have succeeded at least once, in the transcript or in a summary of the earlier part."""
    return {c["name"] for c, r in exchanges(transcript) if r and not r["is_error"]} | summarized(transcript)


def compactor(request: ModelRequest) -> ModelReply:
    """Summarizes the calls made so far, in the form ``summarized`` reads back."""
    text = request.transcript[0]["text"]
    lines = text.splitlines()
    calls = [line.removeprefix("Agent called ") for line in lines if line.startswith("Agent called ")]
    results = [line for line in lines if " returned " in line or " failed with " in line]
    earlier = [name for names in re.findall(r"The calls that succeeded were ([^.]+)\.", text)
               for name in names.split(", ")]
    names = list(dict.fromkeys(earlier + re.findall(r"^(\w+) returned ", text, re.MULTILINE)))
    if not calls:
        return ModelReply("The agent has read the task and not yet called a tool.")
    made = calls[0] if len(calls) == 1 else f"{', '.join(calls[:-1])} and {calls[-1]}"
    latest = results[-1][:160].rstrip(".") if results else "no result yet"
    return ModelReply(f"The agent has called {made}. The latest result was {latest}. "
                      f"The calls that succeeded were {', '.join(names)}.")


def titler(request: ModelRequest) -> ModelReply:
    """Titles a task with its first eight words."""
    task = request.transcript[0]["text"].split("\n\n")[-1].strip().rstrip(".")
    return ModelReply(" ".join(task.split()[:8]))
