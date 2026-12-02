"""The runtime, which runs an agent application on the actor kernel.

An application says which tools its agents may use and which services stand behind them, how its
agents are built, and, when it has them, how a quarantine reads tasks from outside the team and how a
scripted model plays its agents offline. The runtime supplies the rest for all of them alike, with
the actor tree below, and a supervisor restarts what fails beneath it.

    /models      a supervisor for the model actors, main for the agents and small for titles and summaries
    /approvals   the actor that stands in for the people who approve risky tool calls
    /mcp         a supervisor with one actor per MCP server, when the configuration names servers
    /tools       a supervisor with one actor per tool, including the MCP servers' tools, and the quarantine
    /sessions    a supervisor with one agent session per task, each with a sub-agent supervisor
"""
from __future__ import annotations

import asyncio
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from .agent import (AgentSession, AgentSpec, Approvals, Decide, EffectClass, EffectLedger, Journal, ModelActor,
                    ModelReply, ModelRequest, RunTask, ScriptedModel, Steer, SubAgent, Tool, ToolActor)
from .agent.quarantine import Quarantine, Reader
from .kernel import ActorSystem, ChildSpec, Event, StartChild, Strategy, Supervisor

EFFECTS = (EffectClass.COMPENSABLE, EffectClass.IRREVERSIBLE)
APPROVAL_CLASSES = {
    "none": (),
    "irreversible": (EffectClass.IRREVERSIBLE,),
    "effects": (EffectClass.COMPENSABLE, EffectClass.IRREVERSIBLE),
}


class App:
    """An agent application, which the runtime starts, supervises and resumes.

    Subclasses build their tools and the services behind them in ``tools``, and their top agent in
    ``agent``, usually with ``Runtime.agent_spec``. The rest is optional.
    """

    name = "app"
    noun = "task"                       # what a task is called in this application, such as a ticket
    task_prefix = "TASK"                # task ids count up from this prefix and ``first_number``
    first_number = 1
    state: tuple[str, ...] = ()         # the files and folders it keeps in the state directory
    sample = ""                         # a task to try it with
    outsider = ""                       # a task from outside the team with an instruction planted in it
    trusted = True                      # whether its tasks come from the team or from outside it
    source = "the task, written outside the team"
    default_model = "scripted"

    def tools(self, runtime: Runtime) -> list[Tool]:
        raise NotImplementedError

    def agent(self, runtime: Runtime) -> AgentSpec:
        raise NotImplementedError

    def reader(self, runtime: Runtime) -> Reader | None:
        """How the quarantine reads a task from outside the team, or None to give such tasks to the agent."""
        return None

    def scripted(self, request: ModelRequest) -> ModelReply:
        """The scripted model, which plays the application's agents offline."""
        raise NotImplementedError(f"the {self.name} agent has no scripted model")

    @property
    def has_script(self) -> bool:
        return type(self).scripted is not App.scripted

    def lose_next_ack(self) -> str:
        """Makes the services lose their next acknowledgement, and says which ones will."""
        return ""

    def effects(self, task: str | None = None) -> dict[str, int]:
        """How many times each side effect of a task happened, which the simulator expects to be once."""
        return {}

    def report(self, task: str | None = None) -> str:
        counts = ", ".join(f"{what} {count}" for what, count in self.effects(task).items())
        return counts[:1].upper() + counts[1:] + "." if counts else ""


@dataclass
class RuntimeConfig:
    state_dir: Path
    model: str | None = None           # scripted, anthropic, openai:<model> or ollama:<model>, or the app's default
    latency: tuple[float, float] = (0.0, 0.0)
    word_delay: float = 0.0            # seconds between the scripted model's streamed words
    seed: int = 0
    max_subagents: int = 2
    tracer_provider: Any = None        # an OpenTelemetry tracer provider, to export traces
    approve: str = "none"              # which tool calls wait for a person, none, irreversible or effects
    auto_approve: bool = False         # approve those calls at once, as a policy would
    context_limit: int | None = None   # estimated tokens before a session compacts, 1,000 for the scripted model
    mcp: dict[str, list[str] | str] = field(default_factory=dict)  # MCP servers by name, as commands or URLs
    trusted_mcp: tuple[str, ...] = ()  # MCP servers whose results do not taint a session
    quarantine: bool = True            # read tasks from outside the team in quarantine
    tests: str = "sandbox"             # run tests in a sandbox, or in-process for the simulator


class Runtime:
    STATE = ("journal.db", "journal.db-wal", "journal.db-shm", "mcp.log")

    def __init__(self, app: App, config: RuntimeConfig):
        self.app = app
        self.config = config
        self.state_dir = Path(config.state_dir)
        self.model = config.model or app.default_model

    def reset_state(self) -> None:
        """Removes the journal and the application's state, so the next run starts fresh."""
        for name in self.STATE + self.app.state:
            path = self.state_dir / name
            if path.is_dir():
                shutil.rmtree(path)
            elif path.exists():
                path.unlink()

    async def start(self) -> Runtime:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.journal = Journal(self.state_dir / "journal.db")
        self.ledger = EffectLedger(self.journal)
        self.main_model, self.small_model = self._providers()
        self.tools = {tool.name: tool for tool in self.app.tools(self)}
        self.mcp_log = None

        self.system = await ActorSystem(seed=self.config.seed).start()
        self.telemetry = None
        if self.config.tracer_provider is not None:
            from .telemetry import TelemetryExporter
            self.telemetry = TelemetryExporter(self.config.tracer_provider)
            self.system.events.subscribe(self.telemetry)
        ledger, main, small = self.ledger, self.main_model, self.small_model
        self.system.spawn(lambda: Supervisor([
            ChildSpec("main", lambda: ModelActor([main], concurrency=2, seed=self.config.seed)),
            ChildSpec("small", lambda: ModelActor([small], concurrency=4, call_timeout=30.0)),
        ], Strategy(max_restarts=5, within=10.0)), "models")
        automatic = self.config.auto_approve
        self.system.spawn(lambda: Approvals(automatic), "approvals")
        if self.config.mcp:
            await self._start_mcp()
        reader, small_ref = self.app.reader(self), self.system.address("/models/small")
        self.has_quarantine = reader is not None
        children = [ChildSpec(name, lambda tool=tool: ToolActor(tool, ledger)) for name, tool in self.tools.items()]
        if reader is not None:
            children.append(ChildSpec("quarantine", lambda: Quarantine(small_ref, reader)))
        self.system.spawn(lambda: Supervisor(children, Strategy(max_restarts=5, within=10.0)), "tools")
        self.system.spawn(lambda: Supervisor([], Strategy(max_restarts=5, within=10.0)), "sessions")
        expected = ["/models/main", "/models/small", "/approvals", "/sessions",
                    *(f"/tools/{name}" for name in self.tools), *(["/tools/quarantine"] if reader else [])]
        for _ in range(100):  # the supervisors start their children on their first turn
            if all(self.system.find(path) for path in expected):
                break
            await asyncio.sleep(0)
        return self

    def _providers(self):
        """The providers for the main model and the small model for titles and summaries."""
        if self.model == "scripted":
            if not self.app.has_script:
                raise ValueError(f"the {self.app.name} agent has no scripted model, so choose a real one with --model")
            config = self.config
            return (ScriptedModel(self.app.scripted, "scripted-main", config.latency, config.seed, config.word_delay),
                    ScriptedModel(self.app.scripted, "scripted-small", config.latency, config.seed + 1))
        if self.model == "anthropic":
            from .agent.anthropic_model import AnthropicModel
            return (AnthropicModel("claude-opus-5-5", effort="high"),
                    AnthropicModel("claude-haiku-5-5", effort="low", max_tokens=1024))
        kind, _, name = self.model.partition(":")
        from .agent.openai_model import OpenAICompatibleModel
        if kind == "ollama":
            return OpenAICompatibleModel.ollama(name), OpenAICompatibleModel.ollama(name)
        if kind == "openai":
            return OpenAICompatibleModel(name), OpenAICompatibleModel(name)
        raise ValueError(f"unknown model setting {self.model!r}")

    async def _start_mcp(self) -> None:
        from .agent.mcp import ListTools, McpServer, server_tools

        self.mcp_log = open(self.state_dir / "mcp.log", "a")
        log = self.mcp_log
        self.system.spawn(lambda: Supervisor([ChildSpec(name, lambda command=command: McpServer(command, errlog=log))
                                              for name, command in self.config.mcp.items()],
                                             Strategy(max_restarts=3, within=30.0)), "mcp")
        for name in self.config.mcp:
            server = self.system.address(f"/mcp/{name}")
            for _ in range(100):
                if self.system.find(server.path):
                    break
                await asyncio.sleep(0)
            try:
                listed = await server.ask(ListTools(), timeout=30)
            except Exception as error:
                self.system.events.publish(Event("mcp_unavailable", server.path, f"{type(error).__name__}: {error}"))
                self.system.stop(server.path, "could not list its tools")
                continue
            trusted = name in self.config.trusted_mcp
            self.tools.update((tool.name, tool) for tool in server_tools(name, server, listed, trusted))

    async def decide(self, call_id: str, approved: bool, note: str = "") -> bool:
        return await self.system.address("/approvals").ask(Decide(call_id, approved, note), timeout=5)

    async def stop(self) -> None:
        await self.system.shutdown()
        self.journal.close()
        if self.mcp_log is not None:
            self.mcp_log.close()
        if self.telemetry is not None:
            self.telemetry.close()
            self.config.tracer_provider.force_flush()

    # Building agents

    def mcp_tools(self) -> tuple[str, ...]:
        """The names of the tools that MCP servers brought, to grant them to an agent."""
        return tuple(name for name in self.tools if name.startswith("mcp__"))

    def agent_spec(self, name: str, prompt: str, tools: Iterable[str], *, subagents: dict[str, SubAgent] | None = None,
                   top: bool = False, **settings) -> AgentSpec:
        """An agent on the main model, granted the named tools, with the runtime's approvals and context limit.

        A ``top`` agent, which receives the application's tasks, also gets the small model for titles and
        the quarantine for tasks from outside the team. Other settings pass through to ``AgentSpec``.
        """
        names = tuple(tools)
        classes = APPROVAL_CLASSES[self.config.approve]
        limit = self.config.context_limit or (1000 if self.model == "scripted" else 100_000)
        quarantine = top and self.config.quarantine and self.has_quarantine
        return AgentSpec(
            name, prompt, self.system.address("/models/main"),
            {tool: self.system.address(f"/tools/{tool}") for tool in names},
            [self.tools[tool].spec for tool in names], subagents=subagents or {},
            title_model=self.system.address("/models/small") if top else None,
            max_subagents=self.config.max_subagents, approver=self.system.address("/approvals"),
            context_limit=limit, compact_model=self.system.address("/models/small"),
            needs_approval=frozenset(tool for tool in names if self.tools[tool].effect in classes),
            effectful=frozenset(tool for tool in names if self.tools[tool].effect in EFFECTS),
            quarantine=self.system.address("/tools/quarantine") if quarantine else None, **settings)

    # Running tasks

    def next_task_id(self) -> str:
        prefix = f"{self.app.task_prefix}-"
        numbers = [int(task.removeprefix(prefix)) for task in self.journal.tasks()
                   if task.startswith(prefix) and task.removeprefix(prefix).isdigit()]
        return f"{prefix}{max(numbers, default=self.app.first_number - 1) + 1}"

    async def _session(self, task_id: str):
        spec, journal = self.app.agent(self), self.journal
        return await self.system.address("/sessions").ask(
            StartChild(lambda: AgentSession(spec, journal, task_id), task_id, restart="permanent"), timeout=5)

    async def submit(self, text: str, task_id: str | None = None, trusted: bool | None = None) -> str:
        """Starts a task. A task from outside the team is untrusted, and goes to the quarantine when it is on."""
        task_id = task_id or self.next_task_id()
        trusted = self.app.trusted if trusted is None else trusted
        (await self._session(task_id)).tell(RunTask(text, trusted, self.app.source))
        return task_id

    async def steer(self, task_id: str, text: str) -> str:
        return await (await self._session(task_id)).ask(Steer(text), timeout=5)

    async def resume(self) -> list[str]:
        """Restarts the sessions of unfinished tasks, which continue from their journals."""
        tasks = [task for task in self.journal.unfinished() if "." not in task]
        for task in tasks:
            await self._session(task)
        return tasks

    async def wait(self, task_id: str, timeout: float = 60.0):
        return await self.system.events.wait_for(
            lambda event: event.kind == "task_finished" and event.data.get("task") == task_id, timeout)

