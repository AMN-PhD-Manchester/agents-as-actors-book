"""Sandboxed processes for tools that run code the agent wrote.

Each command runs in a separate process with a scrubbed environment, so API keys and tokens in the
runtime's environment stay out of reach, and with limits on CPU time, file size and open files. On
macOS the process also runs under ``sandbox-exec`` with a profile that denies the network and
allows writes inside the workspace and a temporary directory that belongs to the sandbox, and on Linux it
runs under ``bwrap`` with the network unshared and the filesystem read-only outside those two, when
bwrap is installed and allowed to create namespaces. ``level`` says which of these the machine
supports, and a cancelled or
timed-out call kills the whole process group.
"""
from __future__ import annotations

import asyncio
import os
import shutil
import signal
import subprocess
import sys
import tempfile
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

_PROFILE = """(version 1)
(allow default)
(deny network*)
(deny file-write*)
(allow file-write* (subpath "{workspace}") (subpath "{scratch}") (literal "/dev/null") (literal "/dev/stdout")
       (literal "/dev/stderr"))
"""


@dataclass(frozen=True)
class SandboxResult:
    code: int
    output: str


class Sandbox:
    def __init__(self, workspace: Path, cpu_seconds: int = 30, max_file_bytes: int = 10_000_000):
        self.workspace = Path(workspace).resolve()
        self.scratch = Path(tempfile.mkdtemp(prefix="agents-as-actors-sandbox-")).resolve()
        self.cpu_seconds = cpu_seconds
        self.max_file_bytes = max_file_bytes
        if sys.platform == "darwin" and shutil.which("sandbox-exec"):
            self.level = "sandbox-exec"
        elif sys.platform.startswith("linux") and _bwrap_works():
            self.level = "bwrap"
        else:
            self.level = "limits"

    def command(self, argv: list[str]) -> list[str]:
        if self.level == "sandbox-exec":
            return ["sandbox-exec", "-p", _PROFILE.format(workspace=self.workspace, scratch=self.scratch), *argv]
        if self.level == "bwrap":
            # Later mounts cover earlier ones, so the writable binds come after the read-only root.
            return ["bwrap", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc",
                    "--bind", str(self.workspace), str(self.workspace), "--bind", str(self.scratch), str(self.scratch),
                    "--unshare-net", "--die-with-parent", "--chdir", str(self.workspace), *argv]
        return list(argv)

    def environment(self) -> dict[str, str]:
        keep = {name: os.environ[name] for name in ("PATH", "LANG", "LC_ALL", "SYSTEMROOT") if name in os.environ}
        return {**keep, "HOME": str(self.workspace), "TMPDIR": str(self.scratch), "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONNOUSERSITE": "1"}

    def _limit(self) -> None:
        import resource

        for limit, value in ((resource.RLIMIT_CPU, self.cpu_seconds), (resource.RLIMIT_FSIZE, self.max_file_bytes),
                             (resource.RLIMIT_NOFILE, 256)):
            try:
                resource.setrlimit(limit, (value, value))
            except (ValueError, OSError):
                pass

    async def run(self, argv: list[str]) -> SandboxResult:
        process = await asyncio.create_subprocess_exec(
            *self.command(argv), cwd=self.workspace, env=self.environment(), stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT, start_new_session=True,
            preexec_fn=self._limit if os.name == "posix" else None)
        try:
            output, _ = await process.communicate()
        except asyncio.CancelledError:
            # A cancelled or timed-out call takes everything the command started down with it.
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            await process.wait()
            raise
        return SandboxResult(process.returncode, output.decode(errors="replace"))


def _bwrap_works() -> bool:
    """Whether bwrap is installed and can create namespaces, which some hosts forbid."""
    if not shutil.which("bwrap"):
        return False
    try:
        probe = subprocess.run(["bwrap", "--ro-bind", "/", "/", "--unshare-net", "true"], capture_output=True,
                               timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return probe.returncode == 0
