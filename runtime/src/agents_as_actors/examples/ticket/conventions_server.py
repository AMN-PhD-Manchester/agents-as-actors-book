"""A small MCP server with a team's coding conventions, for trying MCP tools with the ticket agent.

    agents-as-actors run --mcp conventions="python -m agents_as_actors.examples.ticket.conventions_server"
    python -m agents_as_actors.examples.ticket.conventions_server --http 8765 &
    agents-as-actors run --mcp conventions=http://127.0.0.1:8765/mcp

Its one tool is marked read-only, so the runtime treats it as pure, and the scripted coder looks up
the convention for missing values before it changes auth.py.
"""
from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

CONVENTIONS = {
    "missing values": "Functions that look up a record return None when the record is missing, and they check "
                      "their input for None before reading from it.",
    "tests": "Each fix comes with a test that failed before the fix, and the whole suite passes before review.",
    "deploys": "A change reaches staging once a reviewer approves it, with one deployment for each ticket.",
}

server = MCPServer("conventions")


@server.tool(annotations=ToolAnnotations(read_only_hint=True))
def search_conventions(topic: str) -> str:
    """Look up the team's coding conventions on a topic, such as missing values, tests or deploys."""
    words = set(topic.lower().split())
    found = [text for name, text in CONVENTIONS.items() if words & set(name.split())]
    return "\n".join(found) or f"No convention covers {topic}. The topics are {', '.join(CONVENTIONS)}."


if __name__ == "__main__":
    import sys

    if "--http" in sys.argv:
        server.run("streamable-http", port=int(sys.argv[sys.argv.index("--http") + 1]))
    else:
        server.run()
