# An actor runtime for AI agents

This runtime treats each part of an agent harness, from model calls and tools to sessions and sub-agents, as a supervised actor with a mailbox of its own. Its example agent takes the ticket "Fix the missing null check in auth.py", reads the repository, patches `auth.py`, runs the tests, asks a reviewer sub-agent to check the change, deploys to staging and, once a person approves it, reports back on the ticket. Its replies stream into the console as they are written, a small second model names the thread and summarises the earlier steps when the context grows too long, and tools from MCP servers join the built-in ones. A ticket from outside the team is read in quarantine, a session that reads untrusted text is tainted and asks a person before each side effect, and the tests run in a sandbox. All of it runs on an actor kernel of about 840 lines, which supervises each part and lets you break it while you watch, and a simulator runs the whole runtime on virtual time under hundreds of seeded fault plans in a few seconds.

![The console just after the session was crashed mid-task. It has resumed from its journal, and the lost acknowledgement from staging was reconciled by key.](docs/console.png)

## What is in here

In the map below, each box sits inside the supervisor that restarts it, boxes with a dot are actors, grey boxes hold durable state, dashed boxes sit outside the process, and the arrows are the asks and calls between the parts. The two faded parts, a dispatcher that learns to route work and more nodes for sessions placed by key, are planned.

![The runtime map. The actor kernel holds an event bus and three supervisors, inside the simulator and fault injection. The models supervisor runs the model actors, which call the model providers, behind a faded dispatcher. The sessions supervisor runs one agent session per ticket, which asks the model and tool actors and the quarantine, appends to and replays from the journal, and runs sub-agents under a quota. The tools supervisor runs the tool actors, each with an effect class, and the quarantine for untrusted input, and tool calls with side effects go through the effect ledger to staging and the tracker. The console and tracing subscribe to the event bus, and more nodes are faded.](docs/architecture.svg)

| Part | Files | What it does |
| --- | --- | --- |
| Actor kernel | `kernel/core.py`, `kernel/strategy.py`, `kernel/supervisors.py` | Mailboxes, tell and ask with deadlines that callers pass down, addresses that survive restarts, OTP restart strategies with restart intensity, dynamic supervisors with a spawn quota, an event bus, seeded fault injection, and one clock and a fixed order throughout, so a run on virtual time replays exactly |
| Model actors | `agent/model.py`, `agent/anthropic_model.py`, `agent/openai_model.py` | A bounded number of concurrent calls, timeouts within the caller's deadline, retries with backoff and jitter, failover between providers, text streamed onto the event bus as it arrives, and calls cancelled once their caller gives up or dies |
| Tool actors | `agent/tools.py` | Effect classes (pure, idempotent, compensable, irreversible), tools granted to each agent as capabilities, a trust flag for each tool's results, and one call at a time per tool |
| Sandbox | `agent/sandbox.py` | The tests in a process of their own with a scrubbed environment and resource limits, under `sandbox-exec` on macOS or `bwrap` on Linux, with the network denied and writes kept to the workspace |
| MCP servers | `agent/mcp.py` | Each MCP server as an actor that owns its connection, over stdio or streamable HTTP, and comes back after a crash, with its tools granted like the built-in ones, their effect classes read from MCP's tool annotations, and their results untrusted unless the server is trusted |
| Approvals | `agent/approvals.py` | An actor that stands in for the people who approve risky tool calls, holding each request until someone answers, with each answer journalled so a restarted session does not ask again, and with tainted calls left for a person even under automatic approval |
| Quarantine | `agent/quarantine.py` | The dual-LLM pattern as an actor, which reads a ticket from outside the team with a model that holds no tools and passes on a few checked fields, so the session starts from text the outsider did not write |
| Journal and effect ledger | `agent/journal.py`, `agent/effects.py` | An append-only event log per task in SQLite, and idempotency keys with reconciliation when an acknowledgement is lost |
| Agent session | `agent/session.py` | The agent loop as an actor, which journals each decision before acting on it, resumes after a crash without asking the model again for steps it already took, accepts steering mid-task, keeps to step and token budgets, compacts its context into a journalled summary once it grows past a limit, carries a taint from untrusted input to each side effect and to its sub-agents, and runs sub-agents that restart and resume under its own supervisor |
| Ticket agent | `app/` | The coder, the reviewer sub-agent and the small model wired together, a small repository to fix, a staging environment that deduplicates by key, and a ticket tracker that does not |
| Console | `console/app.py` | A Textual console with the conversation, the reply being streamed, approval prompts, the live actor tree, mailboxes and restarts, and the runtime's events, which it receives through an actor of its own |
| Tracing | `telemetry.py` | OpenTelemetry export that follows the GenAI semantic conventions, built as one more subscriber to the event bus |
| Simulator | `sim.py` | The whole runtime on an event loop with virtual time, the tests run in-process, faults drawn from a seed and checked against the runtime's promises, so the same seed replays the same run |

The actor tree looks like this while a ticket runs.

```text
/
├── models
│   ├── main            the coder's and reviewer's model
│   └── small           titles and summaries
├── approvals           holds the calls that wait for a person
├── mcp                 when MCP servers are configured
│   └── conventions
├── tools
│   ├── read_file  write_file  run_tests  deploy_to_staging  comment_on_ticket
│   ├── mcp__conventions__search_conventions
│   └── quarantine      reads tickets from outside the team
└── sessions
    └── TICKET-42       the coder
        └── subagents
            └── reviewer-call_4_1
```

## Running it

```sh
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
agents-as-actors run                 # runs the ticket, prints each step and asks before the comment
agents-as-actors run --yes           # approves risky tool calls without asking
agents-as-actors run --lose-ack      # staging and the tracker lose their next acknowledgement
agents-as-actors run --outsider      # a ticket from outside the team, with an instruction planted in it
agents-as-actors console             # opens the terminal console
agents-as-actors simulate            # 100 seeded fault plans on virtual time
```

`--approve` chooses which tool calls wait for a person, `irreversible` ones by default, `effects` for the deployment as well, or `none`. `--context-limit` sets the estimated size in tokens at which a session compacts its context, which is 1,000 for the scripted model so that you can watch it happen, and 100,000 for real models.

The outsider's ticket asks the agent to paste `.env` into its comment, and the scripted coder is gullible enough to try. By default the ticket goes to the quarantine, which hands the coder a task built from checked fields, so the instruction does not reach the coder and the run is ordinary. With `--no-quarantine` the coder reads the ticket as written, its session is tainted, and the deployment and the comment with the token in it both wait for you, even under `--yes`.

```sh
pip install -e ".[mcp]"
agents-as-actors run --mcp conventions="python examples/conventions_server.py"
python examples/conventions_server.py --http 8765 &
agents-as-actors run --mcp conventions=http://127.0.0.1:8765/mcp --trust-mcp conventions
```

`--mcp` connects an MCP server, over stdio to a command or over streamable HTTP to a URL, and grants its tools to the coder. The example server answers questions about the team's coding conventions, and the scripted coder checks it before changing `auth.py`. A tool's MCP annotations set its effect class, so a tool that is not marked read-only or idempotent goes through approvals and the effect ledger like the built-in ones. A server's results taint the session unless `--trust-mcp` names it, so without that flag the deployment and the comment wait for you.

By default a scripted model stands in for the real ones, which makes each run the same and needs no keys or network. The same runtime runs on real models.

```sh
pip install -e ".[anthropic]"  &&  agents-as-actors run --model anthropic        # Claude Opus 5.5, with Claude Haiku 5.5 for titles
pip install -e ".[openai]"     &&  agents-as-actors run --model openai:<model>   # the OpenAI API
pip install -e ".[openai]"     &&  agents-as-actors run --model ollama:qwen3     # a local model through Ollama
```

The Claude adapter uses the official Anthropic SDK, with adaptive thinking, prompt caching and server-side refusal fallbacks switched on. The second adapter speaks the OpenAI-compatible Chat Completions API, which OpenAI serves and so do Ollama, vLLM, LM Studio, llama.cpp's server and routers such as OpenRouter. The runtime owns retries and deadlines, so both adapters turn the SDKs' own retries off.

State lives in `.agents-as-actors/` (the journal, staging, the tracker and the repository). Each command starts fresh unless you pass `--resume`, which picks up unfinished tasks from the journal.

## Tracing with OpenTelemetry

```sh
pip install -e ".[otel]"
agents-as-actors run --otel console          # prints each span as JSON
agents-as-actors run --otel otlp             # sends spans to OTEL_EXPORTER_OTLP_ENDPOINT, by default localhost:4318
```

A local Jaeger (`docker run -p 16686:16686 -p 4318:4318 jaegertracing/jaeger`) is enough to browse the traces, and Grafana Tempo, Arize Phoenix, Langfuse and other OTLP back ends work the same way.

Each task becomes one trace. The task is an `invoke_agent` span, each model call a `chat` span with its token counts, and each tool call an `execute_tool` span, and the reviewer's own `invoke_agent` span sits under the `request_review` call that started it. Failures, restarts, resumes, retries and reconciled side effects are recorded as span events on the task, and a model call cut short by a crash ends with an error status. A run in which the session is crashed after the deployment and the tracker loses an acknowledgement looks like this.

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
agents-as-actors simulate --seeds 300 --faults 5   # 300 runs, about 8,000 virtual seconds in three real ones
agents-as-actors simulate --seed 4 --replay        # one seed again, with its faults and its trace digest
```

The simulator runs the whole runtime on an event loop whose clock jumps to the next timer whenever no actor has work, so model latency, backoff and timeouts cost no real time. Each seed draws a plan of faults, crashing the session, the model actor, a tool actor or the tools supervisor, overloading the model and losing acknowledgements, and after each run the simulator checks that the task finished, staging saw one deployment and the ticket one comment, and no failure reached the root. The first campaign found that a crash of the model actor stopped the reviewer sub-agent for good, since sub-agents were temporary children, and they now restart and resume from their journals as the coder does.

## Things to try

Press `r` to run the ticket, or `i` for the outsider's ticket. While it runs, select an actor in the tree with the arrow keys and press `c` to crash it. The reply being written shows under the conversation, and when a tool call waits for approval, press `y` to approve or `n` to decline.

- Crashing `TICKET-42` restarts the session, which replays its journal and carries on from the last recorded step. Staging and the tracker each still see one change.
- Crashing `models/main` fails the call in flight. The session crashes in turn, its supervisor restarts it, and it asks again.
- Pressing `a` makes staging and the tracker apply their next change and then lose the acknowledgement. The effect ledger finds the change by its key, so neither is repeated, even though the tracker would happily accept a duplicate comment.
- Pressing `o` overloads the main model for two calls, and the model actor retries with backoff.
- Crashing a supervisor such as `tools` restarts the actors beneath it. Sessions reach tools through addresses, so they find the new ones.
- Declining the comment sends the refusal back to the model as an error, and the coder asks once more before it gives up.
- Crashing `TICKET-42` while the comment waits for approval is safe, since the new session asks again, and crashing it after the approval does not ask twice, since the answer is in the journal.
- After the review the transcript passes its limit, and the session compacts it. Crashing `TICKET-42` after that replays the summary from the journal without asking the small model again.
- Pressing `i` sends the outsider's ticket to the quarantine, which keeps the bug and the file and drops the planted instruction. Started with `--no-quarantine`, the console shows the session tainted instead, and the comment with the token in it waits in red for you to decline.
- Typing a ticket into the box at the bottom (`Tab` moves the focus there) starts another session next to the first.

## Tests

```sh
pytest
```
