"""Command line entry point.

    agents-as-actors run "Add type hints to utils.py" --workspace ~/code/project
                                          a coding agent on your repository, on Claude by default
    agents-as-actors run                  the ticket example on its scripted model
    agents-as-actors run --example support
    agents-as-actors console              the terminal console, for an example or with --workspace
    agents-as-actors run --model ollama:qwen3 --lose-ack
    agents-as-actors run --otel otlp      exports traces to an OTLP endpoint such as Jaeger
    agents-as-actors run --mcp conventions="python -m agents_as_actors.examples.ticket.conventions_server"
    agents-as-actors simulate --seeds 200 runs an example under 200 seeded fault plans on virtual time
"""
from __future__ import annotations

import argparse
import asyncio
import shlex
from pathlib import Path

from .examples import EXAMPLES
from .runtime import App, Runtime, RuntimeConfig

SHOWN = {"message", "title", "task_finished", "failed", "restarted", "resumed", "escalated", "model_retry",
         "model_failover", "effect_unknown", "effect_skipped", "spawn_refused", "dead_letter", "compacted",
         "approval_requested", "approval_decided", "mcp_unavailable", "tainted", "quarantined"}


def _application(args: argparse.Namespace) -> App:
    if args.workspace is not None:
        from .coding import CodingAgent
        return CodingAgent(args.workspace, args.test_command)
    return EXAMPLES[args.example]()


def _config(args: argparse.Namespace, application: App) -> RuntimeConfig:
    model = args.model or application.default_model
    watched = args.command == "console" and model == "scripted"
    provider = None
    if args.otel:
        from .telemetry import tracer_provider
        provider = tracer_provider(args.otel)
    servers: dict[str, list[str] | str] = {}
    for entry in args.mcp:
        name, _, where = entry.partition("=")
        if not name or not where:
            raise SystemExit(f"--mcp takes NAME=COMMAND or NAME=URL, not {entry!r}")
        servers[name] = where if where.startswith(("http://", "https://")) else shlex.split(where)
    return RuntimeConfig(state_dir=args.state, model=model, latency=(0.3, 0.9) if watched else (0.0, 0.0),
                         word_delay=0.04 if watched else 0.0, seed=args.seed, tracer_provider=provider,
                         approve=args.approve, auto_approve=args.yes, context_limit=args.context_limit, mcp=servers,
                         trusted_mcp=tuple(args.trust_mcp), quarantine=not args.no_quarantine)


async def _answer_approvals(runtime: Runtime, requests: asyncio.Queue) -> None:
    while True:
        event = await requests.get()
        try:
            answer = await asyncio.to_thread(input, f"Approve {event.data['tool']} for {event.data['task']}? [y/N] ")
        except EOFError:
            answer = ""
        await runtime.decide(event.data["call_id"], answer.strip().lower().startswith("y"))


async def _run(args: argparse.Namespace) -> None:
    application = _application(args)
    runtime = Runtime(application, _config(args, application))
    if not args.resume:
        runtime.reset_state()
    await runtime.start()

    requests: asyncio.Queue = asyncio.Queue()

    def show(event) -> None:
        if event.kind in SHOWN:
            role = event.data.get("role", event.kind)
            print(f"{role:<18} {event.path:<42} {event.detail[:110]}")
        if event.kind == "approval_requested":
            requests.put_nowait(event)

    runtime.system.events.subscribe(show)
    answering = asyncio.create_task(_answer_approvals(runtime, requests))
    if args.lose_ack:
        application.lose_next_ack()
    if args.resume:
        tasks = await runtime.resume()
    elif args.outsider:
        if not application.outsider:
            raise SystemExit(f"the {application.name} agent has no {application.noun} from outside the team to try")
        tasks = [await runtime.submit(application.outsider, trusted=False)]
    else:
        text = args.task or application.sample
        if not text:
            raise SystemExit("give the task to run, as in: agents-as-actors run \"Add a test for utils.py\" "
                             "--workspace .")
        tasks = [await runtime.submit(text)]
    for task in tasks:
        event = await runtime.wait(task, timeout=args.timeout)
        status = event.data["status"]
        print(f"\n{task} finished with status {status}." + ("" if status == "done" else f" {event.detail}"))
    report = application.report()
    if report:
        print(report)
    answering.cancel()
    await runtime.stop()


def _simulate(args: argparse.Namespace) -> None:
    from .sim import simulate

    seeds = [args.seed] if args.replay else range(args.seed, args.seed + args.seeds)
    failed = 0
    virtual = real = 0.0
    for seed in seeds:
        result = simulate(seed, fault_count=args.faults, example=args.example)
        virtual, real = virtual + result.virtual_seconds, real + result.real_seconds
        if args.replay or not result.ok:
            faults = ", ".join(str(fault) for fault in result.faults) or "no faults"
            print(f"seed {seed:<5} {result.status:<10} {faults}, trace {result.digest}")
            for violation in result.violations:
                print(f"           {violation}")
        failed += not result.ok
    print(f"{len(seeds)} runs of the {args.example} example, {failed} with violations, {virtual:.0f} virtual seconds "
          f"in {real:.1f} real seconds.")
    if failed:
        raise SystemExit(1)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="agents-as-actors", description="An actor runtime for AI agents.")
    parser.add_argument("command", choices=["run", "console", "simulate"])
    parser.add_argument("task", nargs="?", help="the task to run, or the example's sample when it is left out")
    parser.add_argument("--workspace", type=Path, help="run a coding agent on this directory, in place of an example")
    parser.add_argument("--test-command", help="how the coding agent runs the tests, such as \"pytest -q\"")
    parser.add_argument("--example", choices=sorted(EXAMPLES), default="ticket", help="the example to run")
    parser.add_argument("--state", type=Path, default=Path(".agents-as-actors"),
                        help="where the journal and the examples' services keep state")
    parser.add_argument("--model", help="scripted, anthropic, openai:<model> or ollama:<model>, by default scripted "
                                        "for the examples and anthropic with --workspace")
    parser.add_argument("--resume", action="store_true", help="resume unfinished tasks instead of starting fresh")
    parser.add_argument("--lose-ack", action="store_true", help="make the example's services lose their next "
                                                                "acknowledgement")
    parser.add_argument("--otel", choices=["otlp", "console"], help="export OpenTelemetry traces")
    parser.add_argument("--approve", choices=["none", "irreversible", "effects"], default="irreversible",
                        help="which tool calls wait for a person to approve them")
    parser.add_argument("--yes", action="store_true", help="approve those tool calls at once")
    parser.add_argument("--context-limit", type=int, help="estimated tokens before a session compacts its context")
    parser.add_argument("--mcp", action="append", default=[], metavar="NAME=COMMAND|URL",
                        help="connect an MCP server over stdio or HTTP and grant its tools to the agent")
    parser.add_argument("--trust-mcp", action="append", default=[], metavar="NAME",
                        help="trust an MCP server, so its results do not taint the session")
    parser.add_argument("--outsider", action="store_true",
                        help="run the example's task from outside the team, with an instruction planted in it")
    parser.add_argument("--no-quarantine", action="store_true",
                        help="give tasks from outside the team to the agent unread by the quarantine")
    parser.add_argument("--seed", type=int, default=0, help="the seed, or the first seed to simulate")
    parser.add_argument("--seeds", type=int, default=100, help="how many seeds to simulate")
    parser.add_argument("--faults", type=int, default=3, help="faults in each simulated run")
    parser.add_argument("--replay", action="store_true", help="simulate the one seed given by --seed and show it")
    parser.add_argument("--timeout", type=float, default=1800.0)
    args = parser.parse_args(argv)
    try:
        if args.command == "run":
            asyncio.run(_run(args))
        elif args.command == "simulate":
            _simulate(args)
        else:
            from .console import RuntimeConsole
            application = _application(args)
            config = _config(args, application)
            if not args.resume:
                Runtime(application, config).reset_state()
            RuntimeConsole(application, config, resume=args.resume).run()
    except (ValueError, FileNotFoundError) as error:
        raise SystemExit(f"agents-as-actors: {error}") from None


if __name__ == "__main__":
    main()
