"""A base for the stand-in services the examples change, which outlive the agent process.

Each service keeps its state in a JSON file, which survives a crash of the agent, and can lose the
next acknowledgement on purpose, applying the change and then failing to say so, which is the case
the effect ledger exists for.
"""
from __future__ import annotations

import json
from pathlib import Path

from ..agent import OutcomeUnknown


class LostAcknowledgement(OutcomeUnknown):
    pass


class StoredService:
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
