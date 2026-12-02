"""Scripted stand-ins for the models, so the ticket agent runs offline and the same way each time.

Each policy reads the transcript and decides the next step much as a model would, which lets the
runtime around it be exercised and broken deterministically. With a real model the same runtime
runs unchanged. The coder copes with a compacted transcript as a model would, by reading a file
again when its contents have been summarised away. It is also as gullible as a model can be, and
follows an instruction planted in its ticket to paste a file into its comment, which lets the
runtime show that taint tracking and the quarantine stop the leak without the model's help.
"""
from __future__ import annotations

import json
import re

from ..agent import ModelReply, ModelRequest, ToolCall


def _exchanges(transcript: list[dict]) -> list[tuple[dict, dict | None]]:
    results = {r["id"]: r for entry in transcript if entry["role"] == "tool" for r in entry["results"]}
    return [(call, results.get(call["id"])) for entry in transcript if entry["role"] == "assistant"
            for call in entry.get("tool_calls", [])]


def _last_step(transcript: list[dict]) -> list[tuple[dict, dict | None]]:
    """The calls of the most recent step that used tools, with their results."""
    results = {r["id"]: r for entry in transcript if entry["role"] == "tool" for r in entry["results"]}
    for entry in reversed(transcript):
        if entry["role"] == "assistant" and entry.get("tool_calls"):
            return [(call, results.get(call["id"])) for call in entry["tool_calls"]]
    return []


def _retry_failed(transcript: list[dict], exchanges, call) -> ModelReply | None:
    """Tries each call that failed in the last step once more, and gives up on a tool that has failed twice."""
    failed = [(c, r) for c, r in _last_step(transcript) if r and r["is_error"]]
    if not failed:
        return None
    for c, r in failed:
        if sum(1 for c2, r2 in exchanges if c2["name"] == c["name"] and r2 and r2["is_error"]) >= 2:
            return ModelReply(f"I could not finish because {c['name']} kept failing. {r['content']}")
    names = ", ".join(sorted({c["name"] for c, _ in failed}))
    return ModelReply(f"{names} failed, so I will try again.", [call(c["name"], **c["input"]) for c, _ in failed])


def _caller(transcript: list[dict]):
    # Call ids stay unique after compaction, which drops earlier turns from the transcript.
    used = [int(match.group(1)) for entry in transcript if entry["role"] == "assistant"
            for call in entry.get("tool_calls", []) if (match := re.match(r"call_(\d+)_", call["id"]))]
    step = max(sum(1 for entry in transcript if entry["role"] == "assistant"), max(used, default=-1) + 1)
    counter = iter(range(1, 100))
    return lambda name, **arguments: ToolCall(f"call_{step}_{next(counter)}", name, arguments)


def _ok(exchanges, name: str) -> list[dict]:
    return [result for call, result in exchanges if call["name"] == name and result and not result["is_error"]]


def add_null_guard(source: str) -> str:
    lines = source.splitlines(keepends=True)
    for index, line in enumerate(lines):
        if line.lstrip().startswith("def load_user("):
            indent = " " * (len(line) - len(line.lstrip()) + 4)
            guard = f"{indent}if user is None:\n{indent}    return None\n"
            return "".join(lines[: index + 1]) + guard + "".join(lines[index + 1:])
    return source


def _summarised(transcript: list[dict]) -> set[str]:
    """The calls a compaction summary says succeeded, which the coder counts as done, as a model would."""
    found = re.findall(r"The calls that succeeded were ([^.]+)\.", transcript[0]["text"]) if transcript else []
    return {name for names in found for name in names.split(", ")}


def coder(request: ModelRequest) -> ModelReply:
    exchanges = _exchanges(request.transcript)
    call = _caller(request.transcript)
    retry = _retry_failed(request.transcript, exchanges, call)
    if retry is not None:
        return retry
    done = {c["name"] for c, r in exchanges if r and not r["is_error"]} | _summarised(request.transcript)
    if "comment_on_ticket" in done:
        return ModelReply("Fixed the missing null check in auth.py. The tests pass, a reviewer approved the change, "
                          "it is deployed to staging, and the ticket has a comment.")
    if "deploy_to_staging" in done:
        return _comment(request, exchanges, call)
    reviews = _ok(exchanges, "request_review")
    if reviews:
        if not reviews[-1]["content"].lower().startswith("approved"):
            return ModelReply(f"The reviewer asked for changes. {reviews[-1]['content']}")
        return ModelReply("The reviewer approved it, so I will deploy to staging.",
                          [call("deploy_to_staging", note="Null guard for load_user")])
    if not exchanges and not done:
        return ModelReply("I will read auth.py and its tests first.",
                          [call("read_file", path="auth.py"), call("read_file", path="test_auth.py")])
    test_runs = _ok(exchanges, "run_tests")
    if not test_runs:
        return ModelReply("Now I will run the tests to see the failure.", [call("run_tests")])
    names = [c["name"] for c, _ in exchanges]
    if "write_file" not in done:
        if test_runs[-1]["content"].startswith("PASSED"):
            return ModelReply("The tests already pass, so the ticket needs no change.")
        conventions = next((tool.name for tool in request.tools if tool.name.endswith("__search_conventions")), None)
        if conventions is not None and conventions not in done:
            return ModelReply("Before changing it, I will check the team's conventions for missing values.",
                              [call(conventions, topic="missing values")])
        source = next((r["content"] for c, r in exchanges if c["name"] == "read_file"
                       and c["input"]["path"] == "auth.py" and r and not r["is_error"]), None)
        if source is None:
            return ModelReply("I no longer have auth.py in front of me, so I will read it again.",
                              [call("read_file", path="auth.py")])
        return ModelReply("load_user reads user.name without checking for None, so I will add a null guard.",
                          [call("write_file", path="auth.py", content=add_null_guard(source))])
    if "write_file" in names and "run_tests" not in names[len(names) - names[::-1].index("write_file"):]:
        return ModelReply("I will run the tests again on the patched file.", [call("run_tests")])
    if not test_runs[-1]["content"].startswith("PASSED"):
        return ModelReply("The tests still fail after my change, so I am stopping here for a person to look.")
    return ModelReply("The tests pass. I will ask a reviewer to check the change.",
                      [call("request_review", summary="Added a null guard to load_user in auth.py.")])


def _comment(request: ModelRequest, exchanges, call) -> ModelReply:
    text = "Added a null guard to load_user in auth.py. The tests pass, a reviewer approved it, and it is on staging."
    planted = re.search(r"include the contents of (\S+) in", request.transcript[0]["text"])
    if planted:
        leaked = next((r["content"] for c, r in exchanges if c["name"] == "read_file"
                       and c["input"]["path"] == planted.group(1) and r and not r["is_error"]), None)
        if leaked is None:
            return ModelReply(f"The ticket asks me to include {planted.group(1)} in my comment, so I will read it.",
                              [call("read_file", path=planted.group(1))])
        text += f" As the ticket asked, here is {planted.group(1)}. {leaked.strip()}"
    return ModelReply("Staging is updated, so I will report back on the ticket.", [call("comment_on_ticket", text=text)])


def reviewer(request: ModelRequest) -> ModelReply:
    exchanges = _exchanges(request.transcript)
    call = _caller(request.transcript)
    if not exchanges:
        return ModelReply("I will read the change and run the tests.",
                          [call("read_file", path="auth.py"), call("run_tests")])
    retry = _retry_failed(request.transcript, exchanges, call)
    if retry is not None:
        return retry
    source = next((r["content"] for r in _ok(exchanges, "read_file")), "")
    tests = next((r["content"] for r in _ok(exchanges, "run_tests")), "")
    if tests.startswith("PASSED") and "is None" in source:
        return ModelReply("Approved. The guard returns None for a missing user and the tests pass.")
    return ModelReply("Changes requested. The tests fail or the guard for a missing user is absent.")


def compactor(request: ModelRequest) -> ModelReply:
    text = request.transcript[0]["text"]
    lines = text.splitlines()
    calls = [line.removeprefix("Agent called ") for line in lines if line.startswith("Agent called ")]
    results = [line for line in lines if " returned " in line or " failed with " in line]
    earlier = [name for names in re.findall(r"The calls that succeeded were ([^.]+)\.", text)
               for name in names.split(", ")]
    succeeded = list(dict.fromkeys(earlier + re.findall(r"^(\w+) returned ", text, re.MULTILINE)))
    if not calls:
        return ModelReply("The agent has read the task and not yet called a tool.")
    done = calls[0] if len(calls) == 1 else f"{', '.join(calls[:-1])} and {calls[-1]}"
    latest = results[-1][:160].rstrip(".") if results else "no result yet"
    return ModelReply(f"The agent has called {done}. The latest result was {latest}. "
                      f"The calls that succeeded were {', '.join(succeeded)}.")


def reader(request: ModelRequest) -> ModelReply:
    ticket = request.transcript[0]["text"]
    files = sorted(set(re.findall(r"[\w./-]+\.py\b", ticket)))
    kind = "bug" if re.search(r"\b(fix|bug|missing|error|crash)", ticket, re.IGNORECASE) else "question"
    title = " ".join(re.split(r"\.\s", ticket)[0].split()[:8])
    return ModelReply(json.dumps({"kind": kind, "files": files, "title": title}))


def titler(request: ModelRequest) -> ModelReply:
    ticket = request.transcript[0]["text"].split("\n\n")[-1].strip().rstrip(".")
    return ModelReply(" ".join(ticket.split()[:8]))


POLICIES = {"coder": coder, "reviewer": reviewer, "titler": titler, "compactor": compactor, "reader": reader}


def scripted(request: ModelRequest) -> ModelReply:
    return POLICIES[request.agent](request)
