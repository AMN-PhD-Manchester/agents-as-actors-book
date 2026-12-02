"""Command line entry point.

    agents-as-actors run                  runs the sample ticket and prints what happens
    agents-as-actors console              opens the terminal console
    agents-as-actors run --model ollama:qwen3 --lose-ack
    agents-as-actors run --otel otlp      exports traces to an OTLP endpoint such as Jaeger
    agents-as-actors run --mcp conventions="python examples/conventions_server.py"
    agents-as-actors simulate --seeds 200 runs the ticket under 200 seeded fault plans on virtual time
"""
from __future__ import annotations

import argparse
import asyncio
import shlex
from pathlib import Path

from .app import OUTSIDER_TICKET, SAMPLE_TICKET, Runtime, RuntimeConfig

SHOWN = {"message", "title", "task_finished", "failed", "restarted", "resumed", "escalated", "model_retry",
         "model_failover", "effect_unknown", "effect_skipped", "spawn_refused", "dead_letter", "compacted",
         "approval_requested", "approval_decided", "mcp_unavailable", "tainted", "quarantined"}


def _config(args: argparse.Namespace) -> RuntimeConfig:
    watched = args.command == "console" and args.model == "scripted"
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
    return RuntimeConfig(state_dir=args.state, model=args.model, latency=(0.3, 0.9) if watched else (0.0, 0.0),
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
    runtime = Runtime(_config(args))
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
        runtime.staging.lose_next_ack = runtime.tracker.lose_next_ack = True
    if args.resume:
        tasks = await runtime.resume()
    elif args.outsider:
        tasks = [await runtime.submit(OUTSIDER_TICKET, trusted=False)]
    else:
        tasks = [await runtime.submit(args.ticket)]
    for task in tasks:
        event = await runtime.wait(task, timeout=args.timeout)
        print(f"\n{task} finished with status {event.data['status']}.")
    print(f"Staging deployments {runtime.staging.deploy_count}, ticket comments {len(runtime.tracker.comments())}.")
    answering.cancel()
    await runtime.stop()


def _simulate(args: argparse.Namespace) -> None:
    from .sim import simulate

    seeds = [args.seed] if args.replay else range(args.seed, args.seed + args.seeds)
    failed = 0
    virtual = real = 0.0
    for seed in seeds:
        result = simulate(seed, fault_count=args.faults)
        virtual, real = virtual + result.virtual_seconds, real + result.real_seconds
        if args.replay or not result.ok:
            faults = ", ".join(str(fault) for fault in result.faults) or "no faults"
            print(f"seed {seed:<5} {result.status:<10} {faults}, trace {result.digest}")
            for violation in result.violations:
                print(f"           {violation}")
        failed += not result.ok
    print(f"{len(seeds)} runs, {failed} with violations, {virtual:.0f} virtual seconds in {real:.1f} real seconds.")
    if failed:
        raise SystemExit(1)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="agents-as-actors", description="An actor runtime for AI agents.")
    parser.add_argument("command", choices=["run", "console", "simulate"])
    parser.add_argument("--state", type=Path, default=Path(".agents-as-actors"), help="where the journal and services keep state")
    parser.add_argument("--model", default="scripted", help="scripted, anthropic, openai:<model> or ollama:<model>")
    parser.add_argument("--resume", action="store_true", help="resume unfinished tasks instead of starting fresh")
    parser.add_argument("--ticket", default=SAMPLE_TICKET)
    parser.add_argument("--lose-ack", action="store_true", help="make staging and the tracker lose their next acknowledgement")
    parser.add_argument("--otel", choices=["otlp", "console"], help="export OpenTelemetry traces")
    parser.add_argument("--approve", choices=["none", "irreversible", "effects"], default="irreversible",
                        help="which tool calls wait for a person to approve them")
    parser.add_argument("--yes", action="store_true", help="approve those tool calls at once")
    parser.add_argument("--context-limit", type=int, help="estimated tokens before a session compacts its context")
    parser.add_argument("--mcp", action="append", default=[], metavar="NAME=COMMAND|URL",
                        help="connect an MCP server over stdio or HTTP and grant its tools to the coder")
    parser.add_argument("--trust-mcp", action="append", default=[], metavar="NAME",
                        help="trust an MCP server, so its results do not taint the session")
    parser.add_argument("--outsider", action="store_true",
                        help="run a ticket written outside the team, with an instruction planted in it")
    parser.add_argument("--no-quarantine", action="store_true",
                        help="give tickets from outside the team to the agent unread by the quarantine")
    parser.add_argument("--seed", type=int, default=0, help="the seed, or the first seed to simulate")
    parser.add_argument("--seeds", type=int, default=100, help="how many seeds to simulate")
    parser.add_argument("--faults", type=int, default=3, help="faults in each simulated run")
    parser.add_argument("--replay", action="store_true", help="simulate the one seed given by --seed and show it")
    parser.add_argument("--timeout", type=float, default=300.0)
    args = parser.parse_args(argv)
    if args.command == "run":
        asyncio.run(_run(args))
    elif args.command == "simulate":
        _simulate(args)
    else:
        from .console import RuntimeConsole
        config = _config(args)
        if not args.resume:
            Runtime(config).reset_state()
        RuntimeConsole(config, resume=args.resume).run()


if __name__ == "__main__":
    main()
