"""A coding agent for a repository you point it at, which runs on a real model.

    agents-as-actors run "Add type hints to utils.py" --workspace ~/code/project --model anthropic

The agent lists, searches, reads and writes the files under the workspace, runs the tests in the
sandbox with the command you give it, and asks a reviewer sub-agent to check its change before it
finishes. Tools from MCP servers join these, with approvals, taint tracking and the effect ledger
applied to them as they are to the examples. The journal lives in the state directory, so a crashed
or interrupted task resumes with ``--resume``.
"""
from __future__ import annotations

from pathlib import Path

from .agent import AgentSpec, SubAgent, Tool, ToolSpec
from .runtime import App, Runtime
from .workspace import workspace_tools

CODER_PROMPT = (
    "You are a coding agent working in a repository. Complete the task you are given. Explore the repository with "
    "list_files and search_files, read the files that matter, make the smallest change that does the task with "
    "write_file, and run the tests with run_tests. When the tests pass, ask for a review with request_review and "
    "address what the reviewer says. Finish with a short summary of what you changed and why."
)
REVIEWER_PROMPT = (
    "You review a proposed change in a repository. Read the changed files and run the tests. Start your answer with "
    "Approved or Changes requested, followed by the reasons."
)


class CodingAgent(App):
    name = "code"
    default_model = "anthropic"

    def __init__(self, workspace: Path, test_command: str | None = None, scripted=None):
        self.workspace = Path(workspace).expanduser().resolve()
        self.test_command = test_command
        self.policy = scripted

    def tools(self, runtime: Runtime) -> list[Tool]:
        if not self.workspace.is_dir():
            raise FileNotFoundError(f"{self.workspace} is not a directory")
        return workspace_tools(self.workspace, runtime.config.tests, self.test_command, browse=True)

    def agent(self, runtime: Runtime) -> AgentSpec:
        review = SubAgent(
            ToolSpec("request_review", "Ask a reviewer agent to check the change. It reads the code and runs the "
                     "tests.",
                     {"type": "object", "properties": {"summary": {"type": "string"}}, "required": ["summary"],
                      "additionalProperties": False}),
            lambda arguments: (runtime.agent_spec("reviewer", REVIEWER_PROMPT, ("list_files", "search_files",
                                                                                "read_file", "run_tests"),
                                                  max_steps=12),
                               f"Please review this change. {arguments['summary']}"))
        tools = ("list_files", "search_files", "read_file", "write_file", "run_tests", *runtime.mcp_tools())
        return runtime.agent_spec("coder", CODER_PROMPT, tools, subagents={"request_review": review}, top=True,
                                  max_steps=60, token_budget=2_000_000, step_timeout=300.0)

    def scripted(self, request):
        if self.policy is None:
            return super().scripted(request)
        return self.policy(request)

    @property
    def has_script(self) -> bool:
        return self.policy is not None
