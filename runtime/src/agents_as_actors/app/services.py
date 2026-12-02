"""The systems the ticket agent changes, which outlive the agent process.

Staging deduplicates deployments by idempotency key, the way payment APIs do. The ticket tracker
accepts duplicate comments, so the runtime has to make sure a comment is posted once. Both keep
their state in a JSON file, which survives a crash of the agent, and both can lose the next
acknowledgement on purpose, applying the change and then failing to say so.
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

from ..agent import OutcomeUnknown


class LostAcknowledgement(OutcomeUnknown):
    pass


class _Stored:
    def __init__(self, path: Path, initial: dict):
        self.path = Path(path)
        self.state = json.loads(self.path.read_text()) if self.path.exists() else initial
        self.lose_next_ack = False

    def _save(self) -> None:
        self.path.write_text(json.dumps(self.state, indent=2))

    def _acknowledge(self, what: str) -> None:
        if self.lose_next_ack:
            self.lose_next_ack = False
            raise LostAcknowledgement(f"{what} happened, but the acknowledgement was lost")


class Staging(_Stored):
    def __init__(self, path: Path):
        super().__init__(path, {"version": "v41", "history": ["v41"], "deployments": {}})

    async def deploy(self, version: str, key: str) -> str:
        await asyncio.sleep(0.01)
        if key in self.state["deployments"]:
            return self.state["deployments"][key]
        previous = self.state["version"]
        self.state["version"] = version
        self.state["history"].append(version)
        result = f"Deployed {version} to staging, replacing {previous}."
        self.state["deployments"][key] = result
        self._save()
        self._acknowledge("the deployment")
        return result

    async def find(self, key: str) -> str | None:
        return self.state["deployments"].get(key)

    @property
    def deploy_count(self) -> int:
        return len(self.state["history"]) - 1


class Tracker(_Stored):
    def __init__(self, path: Path):
        super().__init__(path, {"comments": []})

    async def comment(self, ticket: str, text: str, key: str) -> str:
        await asyncio.sleep(0.01)
        self.state["comments"].append({"ticket": ticket, "text": text, "key": key})
        self._save()
        self._acknowledge("the comment")
        return f"Posted a comment on {ticket}."

    async def find(self, key: str) -> str | None:
        for comment in self.state["comments"]:
            if comment["key"] == key:
                return f"Posted a comment on {comment['ticket']}."
        return None

    def comments(self, ticket: str | None = None) -> list[dict]:
        return [c for c in self.state["comments"] if ticket is None or c["ticket"] == ticket]
