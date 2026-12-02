"""MCP servers as actors, and their tools as tools of the runtime.

Each server runs as an actor that owns its connection, over stdio to a process the actor starts or
over streamable HTTP to a server that runs elsewhere, so a connection that fails takes the actor
down with it and the supervisor connects again. The server's tools become ordinary tools, each with an
effect class read from the annotations that MCP defines, which puts them under the same capabilities,
approvals, effect ledger and tracing as the built-in tools. The annotations are hints from whoever
wrote the server, so they deserve as much trust as the server and no more.

Install the extra with ``pip install -e ".[mcp]"``.
"""
from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from typing import Any, TextIO

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client

from ..kernel import Actor, PipeResult
from .tools import EffectClass, OutcomeUnknown, Tool, ToolError


@dataclass(frozen=True)
class ListTools:
    pass


@dataclass(frozen=True)
class CallTool:
    name: str
    arguments: dict


class McpServer(Actor):
    """Connects to one MCP server and serves its tool calls one at a time.

    ``server`` is a command, which runs over stdio, or an ``http://`` or ``https://`` URL.
    """

    def __init__(self, server: list[str] | str, env: dict[str, str] | None = None, errlog: TextIO | None = None):
        self.url = server if isinstance(server, str) else None
        self.command = [] if isinstance(server, str) else list(server)
        self.env = env
        self.errlog = errlog

    async def started(self) -> None:
        self.listed: asyncio.Future = asyncio.get_running_loop().create_future()
        self.calls: asyncio.Queue = asyncio.Queue()
        self.served = 0
        self.ctx.pipe(self._connect(), "connection")

    async def receive(self, message: Any) -> Any:
        if isinstance(message, ListTools):
            reply = self.ctx.defer()
            if reply is not None:
                self.listed.add_done_callback(lambda listed: _copy(listed, reply))
        elif isinstance(message, CallTool):
            self.calls.put_nowait((message, self.ctx.defer()))
        elif isinstance(message, PipeResult):
            raise ConnectionError(f"the MCP server {self._where()} closed the connection") from message.error
        return None

    def describe(self) -> str:
        return f"{self._where()}, {self.served} calls"

    def _where(self) -> str:
        return self.url or " ".join(self.command)

    def _streams(self):
        if self.url:
            return streamable_http_client(self.url)
        params = StdioServerParameters(command=self.command[0], args=self.command[1:], env=self.env)
        return stdio_client(params) if self.errlog is None else stdio_client(params, errlog=self.errlog)

    async def _connect(self) -> None:
        streams = self._streams()
        try:
            async with streams as (read, write), ClientSession(read, write) as session:
                await session.initialize()
                self.listed.set_result((await session.list_tools()).tools)
                while True:
                    call, reply = await self.calls.get()
                    try:
                        result = await session.call_tool(call.name, call.arguments)
                    except Exception as error:
                        if reply is not None and not reply.done():
                            reply.set_exception(error)
                        raise
                    self.served += 1
                    if reply is not None and not reply.done():
                        reply.set_result(result)
        except BaseException as error:
            if not self.listed.done():
                self.listed.set_exception(error if isinstance(error, Exception) else ConnectionError("cancelled"))
            raise


def effect_class(annotations) -> EffectClass:
    """Maps MCP's tool annotations onto effect classes, taking MCP's defaults when a hint is missing."""
    if annotations is None:
        return EffectClass.IRREVERSIBLE
    if annotations.read_only_hint:
        return EffectClass.PURE
    if annotations.idempotent_hint:
        return EffectClass.IDEMPOTENT
    if annotations.destructive_hint is False:
        return EffectClass.COMPENSABLE
    return EffectClass.IRREVERSIBLE


def server_tools(server: str, address, listed: list, trusted: bool = False) -> list[Tool]:
    """The tools of one server, named ``mcp__<server>__<tool>`` and run through the server's actor.

    A server's results taint the session that reads them unless the server is ``trusted``.
    """
    tools = []
    for spec in listed:
        effect = effect_class(spec.annotations)
        tools.append(Tool(f"mcp__{server}__{spec.name}", spec.description or spec.title or spec.name,
                          spec.input_schema or {"type": "object"}, effect, _runner(address, spec.name, effect),
                          strict=False, trusted=trusted))
    return tools


def _runner(server, name: str, effect: EffectClass):
    async def run(arguments: dict, key: str) -> str:
        try:
            result = await server.ask(CallTool(name, arguments))
        except Exception as error:
            if effect in (EffectClass.PURE, EffectClass.IDEMPOTENT):
                raise ToolError(f"{name} failed, {type(error).__name__}: {error}") from error
            raise OutcomeUnknown(f"{name} may or may not have run, {type(error).__name__}: {error}") from error
        if result.is_error:
            raise ToolError(_text(result))
        return _text(result)

    return run


def _text(result) -> str:
    parts = [block.text if block.type == "text" else f"[{block.type} content]" for block in result.content]
    if not parts and result.structured_content is not None:
        parts.append(json.dumps(result.structured_content))
    return "\n".join(parts)


def _copy(source: asyncio.Future, target: asyncio.Future) -> None:
    if target.done():
        return
    if source.cancelled():
        target.cancel()
    elif source.exception() is not None:
        target.set_exception(source.exception())
    else:
        target.set_result(source.result())
