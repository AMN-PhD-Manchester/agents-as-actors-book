"""Tools that read, edit, search and test a directory of code, for agents that work on a repository.

The tools keep to the directory they are given and refuse paths that lead out of it. The tests run in
a sandboxed process, since they run code the agent wrote, with ``python -m unittest`` by default or a
command of your choosing. The simulator runs the default tests in the runtime's process instead,
which keeps a simulated run free of real I/O and real time.
"""
from __future__ import annotations

import importlib
import io
import re
import shlex
import sys
import unittest
from pathlib import Path

from .agent import EffectClass, Tool, ToolError
from .agent.sandbox import Sandbox

SKIPPED = {".git", ".hg", ".venv", "venv", "node_modules", "__pycache__", ".agents-as-actors", ".pytest_cache",
           ".mypy_cache", ".ruff_cache", "dist", "build"}


def _schema(properties: dict) -> dict:
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


def workspace_tools(root: Path, tests: str = "sandbox", test_command: str | None = None,
                    browse: bool = False) -> list[Tool]:
    """Tools for the directory at ``root``, with the tests run in a ``sandbox`` or ``in-process``.

    ``test_command`` replaces the default ``python -m unittest discover``, and ``browse`` adds tools that
    list and search the files, which an agent needs on a repository it has not seen before.
    """
    base = Path(root).resolve()
    sandbox = Sandbox(base)
    command = shlex.split(test_command) if test_command else [sys.executable, "-E", "-s", "-m", "unittest",
                                                               "discover", "-q"]

    def resolve(relative: str) -> Path:
        path = (base / relative).resolve()
        if path != base and base not in path.parents:
            raise ToolError(f"{relative} is outside the repository")
        return path

    def files(under: Path):
        for path in sorted(under.rglob("*")):
            if path.is_file() and not SKIPPED & set(path.relative_to(base).parts):
                yield path

    async def read_file(arguments: dict, key: str) -> str:
        path = resolve(arguments["path"])
        if not path.is_file():
            raise ToolError(f"{arguments['path']} does not exist")
        return path.read_text(errors="replace")

    async def write_file(arguments: dict, key: str) -> str:
        path = resolve(arguments["path"])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(arguments["content"])
        return f"Wrote {len(arguments['content'])} characters to {arguments['path']}."

    async def list_files(arguments: dict, key: str) -> str:
        under = resolve(arguments["path"] or ".")
        found = [str(path.relative_to(base)) for path in files(under)]
        shown = "\n".join(found[:400])
        return shown + (f"\n... and {len(found) - 400} more" if len(found) > 400 else "") if found else "No files."

    async def search_files(arguments: dict, key: str) -> str:
        try:
            pattern = re.compile(arguments["pattern"])
        except re.error as error:
            raise ToolError(f"{arguments['pattern']!r} is not a valid regular expression, {error}") from error
        hits = []
        for path in files(base):
            try:
                lines = path.read_text(errors="strict").splitlines()
            except (UnicodeDecodeError, OSError):
                continue
            hits += [f"{path.relative_to(base)}:{number}: {line.strip()[:200]}"
                     for number, line in enumerate(lines, 1) if pattern.search(line)]
            if len(hits) >= 200:
                break
        return "\n".join(hits[:200]) or f"No line matches {arguments['pattern']!r}."

    async def run_tests(arguments: dict, key: str) -> str:
        if tests == "in-process" and test_command is None:
            passed, text = _run_here(base)
        else:
            result = await sandbox.run(command)
            passed, text = result.code == 0, result.output
        return ("PASSED" if passed else "FAILED") + "\n" + text.strip()[-1500:]

    path_property = {"path": {"type": "string", "description": "Path relative to the repository root"}}
    tools = [
        Tool("read_file", "Read a file from the repository.", _schema(path_property), EffectClass.PURE, read_file),
        Tool("write_file", "Replace the whole content of a file in the repository, or create it.",
             _schema({**path_property, "content": {"type": "string", "description": "The complete new file content"}}),
             EffectClass.IDEMPOTENT, write_file),
        Tool("run_tests", "Run the repository's tests. The output starts with PASSED or FAILED.", _schema({}),
             EffectClass.PURE, run_tests, timeout=300.0 if test_command else 60.0),
    ]
    if browse:
        tools[1:1] = [
            Tool("list_files", "List the files under a directory of the repository, skipping version control and "
                 "build folders.", _schema({"path": {"type": "string", "description": "A directory relative to "
                                                     "the repository root, or an empty string for the root"}}),
                 EffectClass.PURE, list_files),
            Tool("search_files", "Search the repository's text files for lines matching a regular expression.",
                 _schema({"pattern": {"type": "string", "description": "A Python regular expression"}}),
                 EffectClass.PURE, search_files),
        ]
    return tools


def _run_here(base: Path) -> tuple[bool, str]:
    modules = [path.stem for path in base.glob("*.py")]
    for name in modules:
        sys.modules.pop(name, None)
    importlib.invalidate_caches()
    sys.path.insert(0, str(base))
    writes, sys.dont_write_bytecode = sys.dont_write_bytecode, True
    try:
        suite = unittest.TestLoader().discover(str(base), top_level_dir=str(base))
        stream = io.StringIO()
        result = unittest.TextTestRunner(stream=stream, verbosity=0).run(suite)
    finally:
        sys.dont_write_bytecode = writes
        sys.path.remove(str(base))
        for name in modules:
            sys.modules.pop(name, None)
    return result.wasSuccessful(), stream.getvalue()
