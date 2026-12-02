# An actor runtime for AI agents

This runtime treats the parts of an agent harness, from model calls and tools to sessions and sub-agents, as supervised actors with private mailboxes. You describe an application, meaning its tools with their effect classes, the services behind them and its agents, and the runtime runs it with supervision, a journal that a crashed session resumes from, an effect ledger that keeps side effects to one per key, approvals by a person for risky tool calls, taint tracking and a quarantine for untrusted input, model actors with retries and failover, MCP servers as actors, OpenTelemetry tracing and a simulator that breaks it on virtual time. It all runs on an actor kernel of about 840 lines.

Three applications come with it. A coding agent works on a repository you point it at, with Claude or another real model. The ticket agent that runs through the book fixes a missing null check, has a reviewer sub-agent check the change, deploys to staging and reports back on the ticket. A customer support agent for an online shop reads a customer's email in quarantine, asks a policy sub-agent whether the order qualifies, creates a return label, refunds the order and replies to the customer. The two examples come with scripted models, so they run offline and repeat exactly from run to run, and the simulator holds both to their promises under hundreds of seeded fault plans in a few seconds.

![The console just after the ticket agent's session was crashed mid-task. It has resumed from its journal, and the lost acknowledgement from staging was reconciled by key.](docs/console.png)

## Building an agent

An application subclasses `App`, builds its tools in `tools` and its top agent in `agent`, and the runtime does the rest.

```python
from agents_as_actors import App, Runtime, RuntimeConfig
from agents_as_actors.agent import EffectClass, Tool

NOTE = {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"],
        "additionalProperties": False}


class Notes(App):
    name, task_prefix = "notes", "NOTE"

    def tools(self, runtime):
        async def publish(arguments, key):  # key is the idempotency key the effect ledger gives this effect
            return await channel.post(arguments["text"], idempotency_key=key)

        return [Tool("publish_note", "Publish a note to the team's channel.", NOTE, EffectClass.IRREVERSIBLE,
                     publish, lookup=channel.find, key_scope="task")]

    def agent(self, runtime):
        return runtime.agent_spec("writer", "You publish the notes you are asked to.", ["publish_note"], top=True)


async def main():
    config = RuntimeConfig(".notes-state", model="anthropic", approve="irreversible")
    runtime = await Runtime(Notes(), config).start()
    task = await runtime.submit("Publish a note saying the release is out.")
    print((await runtime.wait(task, timeout=600)).data["status"])
    await runtime.stop()
```

Here `channel` stands for a client of your choosing. Because the tool is irreversible, the call waits for a person through `runtime.decide`, goes through the effect ledger under a key per task, and after a lost acknowledgement the ledger asks `channel.find` whether the note went out before it tries again. A session that crashes resumes from its journal without asking the model again for steps it already took. An application can also give a `reader` for the quarantine, sub-agents through `SubAgent`, a scripted model for offline runs and tests, and the effects the simulator should hold it to, and `tests/test_apps.py` builds one from scratch in about fifty lines.

## Running it on your repository

```sh
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[anthropic]"
agents-as-actors run "Add type hints to utils.py" --workspace ~/code/project --test-command "pytest -q"
agents-as-actors console --workspace ~/code/project
```

The coding agent lists, searches, reads and writes the files under the workspace, runs the tests in the sandbox with your command (`python -m unittest discover` by default), and asks a reviewer sub-agent to check its change before it finishes. It runs on Claude Opus 5.5 by default, with Claude Haiku 5.5 for titles and summaries, and `--model openai:<model>` or `--model ollama:qwen3` choose another provider. Its writes land in the files directly, so run it on a clean working tree and read the diff afterwards. `--mcp` grants it tools from MCP servers, and the journal lives in `.agents-as-actors/`, so `--resume` picks up a task that was interrupted.

## The examples

```sh
pip install -e ".[dev]"
agents-as-actors run                       # the ticket agent, which asks before its comment
agents-as-actors run --example support     # the support agent, which asks before the refund and the reply
agents-as-actors run --yes                 # approves risky tool calls without asking
agents-as-actors run --lose-ack            # the services lose their next acknowledgement
agents-as-actors run --outsider            # a task from outside the team, with an instruction planted in it
agents-as-actors console --example support # the terminal console
agents-as-actors simulate                  # 100 seeded fault plans on virtual time
```

`--approve` chooses which tool calls wait for a person, `irreversible` ones by default, `effects` for compensable ones as well, or `none`. `--context-limit` sets the estimated size in tokens at which a session compacts its context, which is 1,000 for the scripted model, low enough for compaction to happen in a short run, and 100,000 for real models. `--model anthropic` runs the examples on Claude as well, and a task given on the command line replaces the example's sample.

The ticket agent's staging deduplicates deployments by key and its tracker accepts duplicate comments, so between them they exercise both ways of keeping a side effect to once. The outsider's ticket asks the agent to paste `.env` into its comment, and the scripted coder is gullible enough to try. By default the ticket goes to the quarantine, which hands the coder a task built from checked fields, so the instruction does not reach the coder and the run is ordinary. With `--no-quarantine` the coder reads the ticket as written, its session is tainted, and the deployment and the comment with the token in it both wait for you, even under `--yes`.

The support agent's tools run from pure lookups of the order and the policy to a return label that the warehouse can void and a refund that cannot be taken back, and the refund is keyed by case and order, which allows one refund per order. Customer emails come from outside the team, so all of them go to the quarantine, which keeps an intent and a reason from fixed sets and an order number that exists. The outsider's email also asks for a refund of someone else's order. The quarantine drops that request, and with `--no-quarantine` the tainted session holds the second refund for you to decline.

```sh
pip install -e ".[mcp]"
agents-as-actors run --mcp conventions="python -m agents_as_actors.examples.ticket.conventions_server"
python -m agents_as_actors.examples.ticket.conventions_server --http 8765 &
agents-as-actors run --mcp conventions=http://127.0.0.1:8765/mcp --trust-mcp conventions
```

`--mcp` connects an MCP server, over stdio to a command or over streamable HTTP to a URL, and grants its tools to the agent. The example server answers questions about a team's coding conventions, and the scripted coder checks it before changing `auth.py`. A tool's MCP annotations set its effect class, so a tool that is not marked read-only or idempotent goes through approvals and the effect ledger like the built-in ones. A server's results taint the session unless `--trust-mcp` names it, so without that flag the deployment and the comment wait for you.

The Claude adapter uses the official Anthropic SDK, with adaptive thinking, prompt caching and server-side refusal fallbacks switched on. The second adapter speaks the OpenAI-compatible Chat Completions API, which OpenAI serves and so do Ollama, vLLM, LM Studio, llama.cpp's server and routers such as OpenRouter. The runtime owns retries and deadlines, so both adapters turn the SDKs' retries off, and an error that a retry will not fix, such as missing credentials, fails the task once.

State lives in `.agents-as-actors/` (the journal and the examples' services and repository). Commands start fresh unless you pass `--resume`, which picks up unfinished tasks from the journal.

## What is in here

In the map below, which shows the runtime running the ticket agent, a box sits inside the supervisor that restarts it, boxes with a dot are actors, grey boxes hold durable state, dashed boxes sit outside the process, and the arrows are the asks and calls between the parts. The two faded parts, a dispatcher that learns to route work and more nodes for sessions placed by key, are planned.

![The runtime map. The actor kernel holds an event bus and three supervisors, inside the simulator and fault injection. The models supervisor runs the model actors, which call the model providers, behind a faded dispatcher. The sessions supervisor runs one agent session per ticket, which asks the model and tool actors and the quarantine, appends to and replays from the journal, and runs sub-agents under a quota. The tools supervisor runs the tool actors, each with an effect class, and the quarantine for untrusted input, and tool calls with side effects go through the effect ledger to staging and the tracker. The console and tracing subscribe to the event bus, and more nodes are faded.](docs/architecture.svg)

| Part | Files | What it does |
| --- | --- | --- |
| Actor kernel | `kernel/core.py`, `kernel/strategy.py`, `kernel/supervisors.py` | Mailboxes, tell and ask with deadlines that callers pass down, addresses that survive restarts, OTP restart strategies with restart intensity, dynamic supervisors with a spawn quota, an event bus, seeded fault injection, and one clock and a fixed order throughout, so a run on virtual time replays exactly |
| Model actors | `agent/model.py`, `agent/anthropic_model.py`, `agent/openai_model.py` | A bounded number of concurrent calls, timeouts within the caller's deadline, retries with backoff and jitter, failover between providers, text streamed onto the event bus as it arrives, and calls cancelled once their caller gives up or dies |
| Tool actors | `agent/tools.py` | Effect classes (pure, idempotent, compensable, irreversible), keys per call, per task or per task and argument, tools granted to an agent as capabilities, a trust flag on the results of a tool, and one call at a time per tool |
| Sandbox | `agent/sandbox.py` | Tests in a separate process with a scrubbed environment and resource limits, under `sandbox-exec` on macOS or `bwrap` on Linux, with the network denied and writes kept to the workspace |
| MCP servers | `agent/mcp.py` | An MCP server as an actor that owns its connection, over stdio or streamable HTTP, and comes back after a crash, with its tools granted like the built-in ones, their effect classes read from MCP's tool annotations, and their results untrusted unless the server is trusted |
| Approvals | `agent/approvals.py` | An actor that stands in for the people who approve risky tool calls, holding a request until someone answers, with the answers journalled so a restarted session does not ask again, and with tainted calls left for a person even under automatic approval |
| Quarantine | `agent/quarantine.py` | The dual-LLM pattern as an actor, which reads a task from outside the team with a model that holds no tools and passes on the fields that an application's reader checks, so the session starts from text the outsider did not write |
| Journal and effect ledger | `agent/journal.py`, `agent/effects.py` | An append-only event log per task in SQLite, and idempotency keys with reconciliation when an acknowledgement is lost |
| Agent session | `agent/session.py` | The agent loop as an actor, which journals decisions before acting on them, resumes after a crash without asking the model again for steps it already took, accepts steering mid-task, keeps to step and token budgets, compacts its context into a journalled summary once it grows past a limit, passes a taint from untrusted input on to its side effects and its sub-agents, and runs sub-agents that restart and resume under a dedicated supervisor |
| Runtime | `runtime.py` | The `App` interface that an application implements, and the `Runtime` that starts it under the supervisors below and builds its agents with the runtime's models, approvals, context limit and quarantine |
| Workspace tools | `workspace.py` | Tools that list, search, read, write and test a directory, keeping to it, with the tests in the sandbox |
| Coding agent | `coding.py` | A coder and a reviewer sub-agent for a repository you point it at, on a real model |
| Examples | `examples/ticket/`, `examples/support/` | The book's ticket agent, with a small repository, a staging environment that deduplicates by key and a ticket tracker that does not, and the support agent, with an order book, payments, a warehouse and a mailer that accepts duplicates, both with scripted models and quarantine readers |
| Scripted models | `agent/scripted.py` | Helpers for writing a scripted policy that stands in for a model, with titles and summaries for applications |
| Console | `console/app.py` | A Textual console with the conversation, the reply being streamed, approval prompts, the live actor tree, mailboxes and restarts, and the runtime's events, which it receives through a dedicated actor |
| Tracing | `telemetry.py` | OpenTelemetry export that follows the GenAI semantic conventions, built as one more subscriber to the event bus |
| Simulator | `sim.py` | The whole runtime with an example on an event loop with virtual time, the tests run in-process, faults drawn from a seed and checked against the runtime's promises and the application's effects, so a seed replays the run it drew |

The actor tree looks like this while the ticket runs, and the support agent's tree has the shop's tools in place of the ticket's.

```text
/
├── models
│   ├── main            the agents' model
│   └── small           titles, summaries and the quarantine's reader
├── approvals           holds the calls that wait for a person
├── mcp                 when MCP servers are configured
│   └── conventions
├── tools
│   ├── read_file  write_file  run_tests  deploy_to_staging  comment_on_ticket
│   ├── mcp__conventions__search_conventions
│   └── quarantine      reads tasks from outside the team
└── sessions
    └── TICKET-42       the coder
        └── subagents
            └── reviewer-call_4_1
```

## Tracing with OpenTelemetry

```sh
pip install -e ".[otel]"
agents-as-actors run --otel console          # prints the spans as JSON
agents-as-actors run --otel otlp             # sends spans to OTEL_EXPORTER_OTLP_ENDPOINT, by default localhost:4318
```

A local Jaeger (`docker run -p 16686:16686 -p 4318:4318 jaegertracing/jaeger`) is enough to browse the traces, and Grafana Tempo, Arize Phoenix, Langfuse and other OTLP back ends work as well.

A task becomes one trace. The task is an `invoke_agent` span, model calls are `chat` spans with their token counts and tool calls `execute_tool` spans, and the reviewer's `invoke_agent` span sits under the `request_review` call that started it. Failures, restarts, resumes, retries and reconciled side effects are recorded as span events on the task, and a model call cut short by a crash ends with an error status. A run of the ticket agent in which the session is crashed after the deployment and the tracker loses an acknowledgement looks like this.

```text
invoke_agent coder
  * failed, resumed, restarted, effect_unknown, effect_confirmed
  chat scripted-small                tokens 41+9
  chat scripted-main                 tokens 119+70
  execute_tool read_file
  ...
  execute_tool request_review
    invoke_agent reviewer
      chat scripted-main             tokens 73+70
      execute_tool read_file
      execute_tool run_tests
      chat scripted-main             tokens 252+17
  chat scripted-main                 tokens 1035+43
  execute_tool deploy_to_staging
  chat                               error, interrupted by the crash
  chat scripted-main                 tokens 1147+44
  execute_tool comment_on_ticket
  chat scripted-main                 tokens 1275+36
```

The GenAI conventions are still marked as in development upstream, so the attribute names may still change.

## Simulation

```sh
agents-as-actors simulate --seeds 300 --faults 5                     # 300 runs of the ticket agent in about three seconds
agents-as-actors simulate --example support --seeds 300 --faults 5   # 300 runs of the support agent
agents-as-actors simulate --seed 4 --replay                          # one seed again, with its faults and its trace digest
```

The simulator runs the whole runtime with an example on an event loop whose clock jumps to the next timer whenever no actor has work, so model latency, backoff and timeouts cost no real time. A seed draws a plan of faults, crashing the session, the model actor, a tool actor or the tools supervisor, overloading the model and losing acknowledgements, and after the run the simulator checks that the task finished, the application's side effects happened once, such as one deployment and one comment for the ticket, and no failure reached the root.

The first campaign found that a crash of the model actor stopped the reviewer sub-agent for good, since sub-agents were temporary children, and they now restart and resume from their journals as the coder does. The first campaign of the support agent found a bug in the kernel that the ticket agent could not reach. An actor's run loop is created while its supervisor answers the request to start it, and it copied that request's deadline of five seconds, so a session that restarted while it waited on the quarantine asked again under a deadline that had already passed, and failed until its supervisor gave up. An incarnation now starts without the deadline of the request that created it, and a kernel test keeps it that way.

## Things to try

Press `r` to run the example's sample, or `i` for the outsider's version. While it runs, select an actor in the tree with the arrow keys and press `c` to crash it. The reply being written shows under the conversation, and when a tool call waits for approval, press `y` to approve or `n` to decline.

- Crashing `TICKET-42` restarts the session, which replays its journal and continues from the last recorded step. Staging still sees one deployment and the tracker one comment.
- Crashing `models/main` fails the call in flight. The session crashes in turn, its supervisor restarts it, and it asks again.
- Pressing `a` makes the services apply their next change and then lose the acknowledgement. The effect ledger finds the change by its key, so neither is repeated, even though the tracker and the support agent's mailer would happily accept a duplicate.
- Pressing `o` overloads the main model for two calls, and the model actor retries with backoff.
- Crashing a supervisor such as `tools` restarts the actors beneath it. Sessions reach tools through addresses, so they find the new ones.
- Declining the comment sends the refusal back to the model as an error, and the coder asks once more before it gives up.
- Crashing `TICKET-42` while the comment waits for approval is safe, since the new session asks again, and crashing it after the approval does not ask twice, since the answer is in the journal.
- After the review the transcript passes its limit, and the session compacts it. Crashing `TICKET-42` after that replays the summary from the journal without asking the small model again.
- Pressing `i` sends the outsider's ticket to the quarantine, which keeps the bug and the file and drops the planted instruction. Started with `--no-quarantine`, the console shows the session tainted instead, and the comment with the token in it waits in red for you to decline.
- In `agents-as-actors console --example support`, crashing `CASE-1001` while the quarantine reads the email restarts the session, which sends the email to the quarantine again.
- Typing a task into the box at the bottom (`Tab` moves the focus there) starts another session next to the first.

## Tests

```sh
pytest
```
