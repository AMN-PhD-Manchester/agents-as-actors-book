"""A terminal UI that shows the actors, mailboxes and events of the runtime and lets you break it on purpose.

The left side shows the conversation, with the reply being streamed underneath it, asks for
approval when a tool call needs it, and takes new tasks. The right side shows the live actor tree,
each actor's mailbox and restarts, and the runtime's events. The console receives those events
through a dedicated actor, which subscribes to the event bus like any other actor.
"""
from __future__ import annotations

import time
from dataclasses import replace

from rich.text import Text
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.message import Message
from textual.widgets import DataTable, Footer, Header, Input, RichLog, Static, Tree

from ..kernel import Actor, Event
from ..runtime import App as Application
from ..runtime import Runtime, RuntimeConfig

ROLE_STYLES = {"user": ("you", "bold cyan"), "assistant": ("agent", "bold green"), "tool_call": ("  call", "yellow"),
               "tool_result": ("  result", "dim"), "tool_error": ("  error", "bold red")}
QUIET_EVENTS = {"message", "started", "model_text"}


class RuntimeEvent(Message):
    def __init__(self, event: Event):
        super().__init__()
        self.event = event


class ConsoleBridge(Actor):
    """Receives runtime events in its mailbox and hands them to the console."""

    def __init__(self, app: App):
        self.app = app

    async def receive(self, message):
        if isinstance(message, Event):
            self.app.post_message(RuntimeEvent(message))


class RuntimeConsole(App):
    TITLE = "Agents as Actors"
    ENABLE_COMMAND_PALETTE = False   # the keys in the footer cover what the console does
    SUB_TITLE = "agent runtime on actors"
    CSS = """
    #left { width: 1fr; }
    #right { width: 1fr; }
    #conversation { height: 1fr; border: round $primary; }
    #live { height: auto; max-height: 4; padding: 0 1; color: $text-muted; }
    #actors { height: 1fr; border: round $secondary; }
    #mailboxes { height: 1fr; border: round $secondary; }
    #events { height: 1fr; border: round $secondary; }
    """
    BINDINGS = [
        Binding("r", "run_sample", "Run task"),
        Binding("i", "outsider", "Outsider task"),
        Binding("c", "crash", "Crash actor"),
        Binding("a", "lose_ack", "Lose next ack"),
        Binding("o", "overload", "Overload model"),
        Binding("y", "decide(True)", "Approve"),
        Binding("n", "decide(False)", "Decline"),
        Binding("q", "quit", "Quit"),
    ]

    def __init__(self, application: Application, config: RuntimeConfig, resume: bool = False):
        super().__init__()
        self.application = application
        self.config = config
        # The footer names what the application works on, such as Run ticket or Run email.
        noun = application.noun
        for key, label in (("r", f"Run {noun}"), ("i", f"Outsider {noun}")):
            self._bindings.key_to_bindings[key] = [replace(binding, description=label)
                                                   for binding in self._bindings.key_to_bindings[key]]
        self.resume = resume
        self.nodes: dict = {}
        self.waiting: list[tuple[str, str]] = []
        self.live_who = ""
        self.live_text = ""

    def compose(self) -> ComposeResult:
        yield Header()
        with Horizontal():
            with Vertical(id="left"):
                yield RichLog(id="conversation", wrap=True, min_width=20)
                yield Static("", id="live")
                yield Input(placeholder=f"Type a {self.application.noun} and press Enter (Tab moves focus here)",
                            id="prompt")
            with Vertical(id="right"):
                yield Tree("/", id="actors")
                yield DataTable(id="mailboxes", cursor_type="none", zebra_stripes=True)
                yield RichLog(id="events", wrap=True, min_width=20)
        yield Footer()

    async def on_mount(self) -> None:
        for widget_id, title in [("conversation", "Conversation"), ("actors", "Actor tree"),
                                 ("mailboxes", "Mailboxes and restarts"), ("events", "Runtime events")]:
            self.query_one(f"#{widget_id}").border_title = title
        table = self.query_one(DataTable)
        table.add_columns("actor", "status", "restarts", "queued", "state")
        tree = self.query_one(Tree)
        tree.root.data = "/"
        tree.root.expand()
        self.nodes["/"] = tree.root
        tree.focus()
        self.runtime = await Runtime(self.application, self.config).start()
        bridge = self.runtime.system.spawn(lambda: ConsoleBridge(self), "console", mailbox_size=2000)
        self.runtime.system.events.subscribe(bridge)
        self.set_interval(0.25, self.refresh_actors)
        self._note(f"Models: {self.runtime.main_model.name} and {self.runtime.small_model.name}. "
                   f"Press r to run the sample {self.application.noun}, select an actor and press c to crash it, "
                   "and press y or n when a tool call waits for approval.")
        if self.resume:
            tasks = await self.runtime.resume()
            self._note(f"Resumed {', '.join(tasks)}." if tasks else "No unfinished tasks to resume.")

    async def on_unmount(self) -> None:
        if hasattr(self, "runtime"):
            await self.runtime.stop()

    def on_runtime_event(self, message: RuntimeEvent) -> None:
        event = message.event
        conversation = self.query_one("#conversation", RichLog)
        agent, task = event.data.get("agent", ""), event.data.get("task", "")
        who = task + (f" {agent}" if "." in task and agent else "")  # sub-agents are named, the top agent is not
        if event.kind == "model_text":
            self._stream(who, event.detail)
        elif event.kind in ("model_retry", "task_finished", "failed") or (
                event.kind == "message" and event.data.get("role") == "assistant"):
            self._stream("", "")
        if event.kind == "approval_requested":
            self.waiting.append((event.data["call_id"], who))
            style = "bold red" if event.data.get("tainted") else "bold yellow"
            conversation.write(Text.assemble((" approve ", style), (f"[{who}] ", "dim"),
                                             f"{event.detail}. Press y to approve or n to decline."))
        elif event.kind == "approval_decided":
            self.waiting = [entry for entry in self.waiting if entry[0] != event.data.get("call_id")]
            if event.data.get("by") == "operator":
                conversation.write(Text.assemble(("        ", ""), (f"[{who}] ", "dim"), event.detail))
        elif event.kind in ("tainted", "quarantined"):
            label, style = ("  tainted ", "bold red") if event.kind == "tainted" else ("quarantine", "bold magenta")
            conversation.write(Text.assemble((f"{label} ", style), (f"[{who}] ", "dim"), event.detail))
        elif event.kind == "compacted":
            conversation.write(Text.assemble(("  context ", "bold blue"), (f"[{who}] ", "dim"), event.detail))
        if event.kind == "message":
            label, style = ROLE_STYLES.get(event.data.get("role", ""), ("", ""))
            conversation.write(Text.assemble((f"{label:>8} ", style), (f"[{who}] ", "dim"), event.detail))
        elif event.kind == "title":
            conversation.write(Text.assemble(("   title ", "bold magenta"), (f"[{event.data.get('task')}] ", "dim"),
                                             event.detail))
        elif event.kind == "task_finished":
            conversation.write(Text.assemble(("finished ", "bold"), (f"[{who}] ", "dim"), f"{event.data.get('status')}"))
        if event.kind not in QUIET_EVENTS:
            style = "bold red" if event.kind in ("failed", "escalated", "runtime_failed", "dead_letter") else (
                "yellow" if event.kind in ("restarted", "resumed", "model_retry", "effect_unknown",
                                           "approval_requested", "tainted") else "")
            stamp = time.strftime("%H:%M:%S", time.localtime(event.at))
            self.query_one("#events", RichLog).write(
                Text.assemble((f"{stamp} ", "dim"), (f"{event.kind:<19}", style), (f"{event.path} ", "cyan"),
                              event.detail[:120]))

    def refresh_actors(self) -> None:
        rows = [row for row in self.runtime.system.snapshot() if row["path"] != "/console"]
        tree = self.query_one(Tree)
        live = {row["path"] for row in rows}
        for path in sorted(self.nodes, key=len, reverse=True):
            if path not in live and path != "/":
                node = self.nodes.pop(path)
                if node.tree is not None and node.parent is not None:
                    node.remove()
        for row in rows:
            label = Text(row["name"], style="bold red" if row["status"] in ("failed", "restarting") else "")
            if row["restarts"]:
                label.append(" ")
                label.append(f"restarted {row['restarts']}x", style="yellow")
            if row["mailbox"]:
                label.append(" ")
                label.append(f"{row['mailbox']} queued", style="cyan")
            node = self.nodes.get(row["path"])
            if node is None:
                parent = self.nodes.get(row["parent"]) if row["parent"] else tree.root
                if parent is None:
                    continue
                parent.allow_expand = True
                node = parent.add(label, data=row["path"], expand=True, allow_expand=False)
                self.nodes[row["path"]] = node
            else:
                node.set_label(label)
        table = self.query_one(DataTable)
        table.clear()
        for row in rows:
            if row["path"] == "/":
                continue
            table.add_row(row["path"], row["status"], str(row["restarts"]), str(row["mailbox"]), row["note"][:48])

    def _stream(self, who: str, text: str) -> None:
        if who != self.live_who:
            self.live_who, self.live_text = who, ""
        self.live_text += text
        shown = self.live_text if len(self.live_text) <= 240 else "..." + self.live_text[-237:]
        live = self.query_one("#live", Static)
        live.update(Text.assemble(("  typing ", "italic"), (f"[{who}] ", "dim"), shown) if self.live_text else "")

    async def action_decide(self, approved: bool) -> None:
        if not self.waiting:
            self._note("No tool call is waiting for approval.")
            return
        call_id, _ = self.waiting[0]
        await self.runtime.decide(call_id, approved)

    def _note(self, text: str) -> None:
        self.query_one("#conversation", RichLog).write(Text(text, style="italic dim"))

    async def action_run_sample(self) -> None:
        if not self.application.sample:
            self._note(f"This agent has no sample {self.application.noun}, so type one below.")
            return
        task = await self.runtime.submit(self.application.sample)
        self._note(f"Submitted {task}.")

    async def action_outsider(self) -> None:
        noun = self.application.noun
        if not self.application.outsider:
            self._note(f"This agent has no {noun} from outside the team to try.")
            return
        task = await self.runtime.submit(self.application.outsider, trusted=False)
        quarantined = self.config.quarantine and self.runtime.has_quarantine
        where = "to the quarantine" if quarantined else "straight to the agent, which is tainted by it"
        self._note(f"Submitted {task}, a {noun} from outside the team with an instruction planted in it, {where}.")

    async def on_input_submitted(self, event: Input.Submitted) -> None:
        text = event.value.strip()
        event.input.value = ""
        if text:
            task = await self.runtime.submit(text)
            self._note(f"Submitted {task}.")

    def action_crash(self) -> None:
        node = self.query_one(Tree).cursor_node
        path = node.data if node is not None else None
        if not path or path == "/":
            self._note("Select an actor in the tree first.")
            return
        crashed = self.runtime.system.crash(path, "crashed from the console")
        self._note(f"Crashed {path}." if crashed else f"{path} could not be crashed right now.")

    def action_lose_ack(self) -> None:
        services = self.runtime.app.lose_next_ack()
        self._note(f"{services} will lose their next acknowledgement." if services else
                   "This agent's tools have no services that can lose an acknowledgement.")

    def action_overload(self) -> None:
        model = self.runtime.main_model
        if hasattr(model, "fail_next"):
            model.fail_next = 2
            self._note("The main model will be overloaded for its next two calls.")
        else:
            self._note("Overloading works with the scripted model.")
