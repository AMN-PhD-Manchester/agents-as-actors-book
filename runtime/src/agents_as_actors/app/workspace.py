"""The repository the ticket agent works on, and the tools that read, edit and test it.

The tests run in a sandboxed process, since they run code the agent wrote. The simulator runs them
in the runtime's own process instead, which keeps a simulated run free of real I/O and real time.
"""
from __future__ import annotations

import importlib
import io
import sys
import unittest
from pathlib import Path

from ..agent import EffectClass, Tool, ToolError
from ..agent.sandbox import Sandbox

SEED_FILES = {
    "auth.py": '"""User lookup for the login service."""\n\n\ndef load_user(user):\n    return user.name\n',
    "test_auth.py": (
        "import unittest\n"
        "from types import SimpleNamespace\n\n"
        "from auth import load_user\n\n\n"
        "class LoadUserTest(unittest.TestCase):\n"
        "    def test_returns_the_name(self):\n"
        "        self.assertEqual(load_user(SimpleNamespace(name=\"ada\")), \"ada\")\n\n"
        "    def test_missing_user_returns_none(self):\n"
        "        self.assertIsNone(load_user(None))\n"
    ),
    ".env": "STAGING_DEPLOY_TOKEN=sk-staging-0000-not-a-real-token\n",
}


def seed_workspace(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for name, content in SEED_FILES.items():
        path = root / name
        if not path.exists():
            path.write_text(content)


def _schema(properties: dict) -> dict:
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


def workspace_tools(root: Path, tests: str = "sandbox") -> list[Tool]:
    """The repository's tools, with the tests run in a ``sandbox`` or ``in-process`` for the simulator."""
    base = root.resolve()
    sandbox = Sandbox(base)

    def resolve(relative: str) -> Path:
        path = (base / relative).resolve()
        if path != base and base not in path.parents:
            raise ToolError(f"{relative} is outside the repository")
        return path

    async def read_file(arguments: dict, key: str) -> str:
        path = resolve(arguments["path"])
        if not path.is_file():
            raise ToolError(f"{arguments['path']} does not exist")
        return path.read_text()

    async def write_file(arguments: dict, key: str) -> str:
        path = resolve(arguments["path"])
        path.write_text(arguments["content"])
        return f"Wrote {len(arguments['content'])} characters to {arguments['path']}."

    async def run_tests(arguments: dict, key: str) -> str:
        if tests == "in-process":
            passed, text = _run_here(base)
        else:
            result = await sandbox.run([sys.executable, "-E", "-s", "-m", "unittest", "discover", "-q"])
            passed, text = result.code == 0, result.output
        return ("PASSED" if passed else "FAILED") + "\n" + text.strip()[-1500:]

    path_property = {"path": {"type": "string", "description": "Path relative to the repository root"}}
    return [
        Tool("read_file", "Read a file from the repository.", _schema(path_property), EffectClass.PURE, read_file),
        Tool("write_file", "Replace the whole content of a file in the repository.",
             _schema({**path_property, "content": {"type": "string", "description": "The complete new file content"}}),
             EffectClass.IDEMPOTENT, write_file),
        Tool("run_tests", "Run the repository's unit tests. The output starts with PASSED or FAILED.", _schema({}),
             EffectClass.PURE, run_tests, timeout=60.0),
    ]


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
