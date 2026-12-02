import asyncio
import sys

from agents_as_actors.agent.sandbox import Sandbox

PROBE = """
import os, socket
print("key", os.environ.get("ANTHROPIC_API_KEY"))
try:
    socket.create_connection(("1.1.1.1", 80), timeout=3)
    print("network open")
except OSError:
    print("network closed")
for path in ("inside.txt", os.path.join(os.path.dirname(os.getcwd()), "outside.txt")):
    try:
        open(path, "w").write("x")
        print("wrote", os.path.basename(path))
    except OSError:
        print("refused", os.path.basename(path))
"""


def test_a_sandboxed_command_keeps_to_its_workspace(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "a-secret")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    sandbox = Sandbox(workspace)
    result = asyncio.run(sandbox.run([sys.executable, "-c", PROBE]))
    assert "key None" in result.output
    assert "wrote inside.txt" in result.output
    if sandbox.level != "limits":
        assert "network closed" in result.output
        assert "refused outside.txt" in result.output
        assert not (tmp_path / "outside.txt").exists()
