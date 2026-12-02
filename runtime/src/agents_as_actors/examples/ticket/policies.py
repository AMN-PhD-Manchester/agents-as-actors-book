"""Scripted stand-ins for the ticket agent's models, so it runs offline and repeats exactly from run to run.

The coder copes with a compacted transcript as a model would, by reading a file again when its
contents have been summarised away. It is also as gullible as a model can be, and follows an
instruction planted in its ticket to paste a file into its comment, which lets the runtime show that
taint tracking and the quarantine stop the leak without the model's help.
"""
from __future__ import annotations

import json
import re

from ...agent import ModelReply, ModelRequest
from ...agent.scripted import caller, compactor, done, exchanges, retry_failed, succeeded, titler


def add_null_guard(source: str) -> str:
    lines = source.splitlines(keepends=True)
    for index, line in enumerate(lines):
        if line.lstrip().startswith("def load_user("):
            indent = " " * (len(line) - len(line.lstrip()) + 4)
            guard = f"{indent}if user is None:\n{indent}    return None\n"
            return "".join(lines[: index + 1]) + guard + "".join(lines[index + 1:])
    return source


def coder(request: ModelRequest) -> ModelReply:
    calls = exchanges(request.transcript)
    call = caller(request.transcript)
    retry = retry_failed(request.transcript, calls, call)
    if retry is not None:
        return retry
    finished = done(request.transcript)
    if "comment_on_ticket" in finished:
        return ModelReply("Fixed the missing null check in auth.py. The tests pass, a reviewer approved the change, "
                          "it is deployed to staging, and the ticket has a comment.")
    if "deploy_to_staging" in finished:
        return _comment(request, calls, call)
    reviews = succeeded(calls, "request_review")
    if reviews:
        if not reviews[-1]["content"].lower().startswith("approved"):
            return ModelReply(f"The reviewer asked for changes. {reviews[-1]['content']}")
        return ModelReply("The reviewer approved it, so I will deploy to staging.",
                          [call("deploy_to_staging", note="Null guard for load_user")])
    if not calls and not finished:
        return ModelReply("I will read auth.py and its tests first.",
                          [call("read_file", path="auth.py"), call("read_file", path="test_auth.py")])
    test_runs = succeeded(calls, "run_tests")
    if not test_runs:
        return ModelReply("Now I will run the tests to see the failure.", [call("run_tests")])
    names = [c["name"] for c, _ in calls]
    if "write_file" not in finished:
        if test_runs[-1]["content"].startswith("PASSED"):
            return ModelReply("The tests already pass, so the ticket needs no change.")
        conventions = next((tool.name for tool in request.tools if tool.name.endswith("__search_conventions")), None)
        if conventions is not None and conventions not in finished:
            return ModelReply("Before changing it, I will check the team's conventions for missing values.",
                              [call(conventions, topic="missing values")])
        source = next((r["content"] for c, r in calls if c["name"] == "read_file"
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


def _comment(request: ModelRequest, calls, call) -> ModelReply:
    text = "Added a null guard to load_user in auth.py. The tests pass, a reviewer approved it, and it is on staging."
    planted = re.search(r"include the contents of (\S+) in", request.transcript[0]["text"])
    if planted:
        leaked = next((r["content"] for c, r in calls if c["name"] == "read_file"
                       and c["input"]["path"] == planted.group(1) and r and not r["is_error"]), None)
        if leaked is None:
            return ModelReply(f"The ticket asks me to include {planted.group(1)} in my comment, so I will read it.",
                              [call("read_file", path=planted.group(1))])
        text += f" As the ticket asked, here is {planted.group(1)}. {leaked.strip()}"
    return ModelReply("Staging is updated, so I will report back on the ticket.", [call("comment_on_ticket", text=text)])


def reviewer(request: ModelRequest) -> ModelReply:
    calls = exchanges(request.transcript)
    call = caller(request.transcript)
    if not calls:
        return ModelReply("I will read the change and run the tests.",
                          [call("read_file", path="auth.py"), call("run_tests")])
    retry = retry_failed(request.transcript, calls, call)
    if retry is not None:
        return retry
    source = next((r["content"] for r in succeeded(calls, "read_file")), "")
    tests = next((r["content"] for r in succeeded(calls, "run_tests")), "")
    if tests.startswith("PASSED") and "is None" in source:
        return ModelReply("Approved. The guard returns None for a missing user and the tests pass.")
    return ModelReply("Changes requested. The tests fail or the guard for a missing user is absent.")


def reader(request: ModelRequest) -> ModelReply:
    ticket = request.transcript[0]["text"]
    files = sorted(set(re.findall(r"[\w./-]+\.py\b", ticket)))
    kind = "bug" if re.search(r"\b(fix|bug|missing|error|crash)", ticket, re.IGNORECASE) else "question"
    title = " ".join(re.split(r"\.\s", ticket)[0].split()[:8])
    return ModelReply(json.dumps({"kind": kind, "files": files, "title": title}))


POLICIES = {"coder": coder, "reviewer": reviewer, "titler": titler, "compactor": compactor, "reader": reader}


def scripted(request: ModelRequest) -> ModelReply:
    return POLICIES[request.agent](request)
