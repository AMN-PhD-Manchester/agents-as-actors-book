"""The effect ledger, which makes side effects happen effectively once.

Before a compensable or irreversible tool runs, the ledger records its key as pending. A confirmed
result is returned again without running the tool, and when the outcome is unknown (a lost
acknowledgement, a timeout, or a crash between the effect and the record of it) the ledger asks the
tool's lookup whether the effect happened before it retries under the same key. A tool without a
lookup is not retried after an uncertain outcome, and its key waits for a person to reconcile it.
"""
from __future__ import annotations

import asyncio
from typing import Callable

from .journal import Journal
from .tools import OutcomeUnknown, Tool, ToolError


class EffectLedger:
    def __init__(self, journal: Journal, max_attempts: int = 3):
        self.journal = journal
        self.max_attempts = max_attempts

    async def run(self, key: str, tool: Tool, arguments: dict, notify: Callable[..., None] | None = None) -> str:
        notify = notify or (lambda *args, **kwargs: None)
        record = self.journal.effect(key)
        if record and record["status"] == "confirmed":
            notify("effect_skipped", f"{key} is already confirmed, so it is not repeated", key=key)
            return record["result"]
        if record:
            found = await self._lookup(key, tool)
            if found is not None:
                return self._confirm(key, found, notify, "found during reconciliation")
        for attempt in range(1, self.max_attempts + 1):
            self.journal.record_effect(key, "pending")
            try:
                result = await asyncio.wait_for(tool.run(arguments, key), tool.timeout)
            except (OutcomeUnknown, asyncio.TimeoutError) as error:
                self.journal.record_effect(key, "unknown")
                notify("effect_unknown", f"{key} attempt {attempt}, {str(error) or 'timed out'}", key=key)
                found = await self._lookup(key, tool)
                if found is not None:
                    return self._confirm(key, found, notify, "found by lookup after a lost acknowledgement")
                continue
            return self._confirm(key, result, notify, "confirmed")
        raise ToolError(f"the outcome of {tool.name} is unknown after {self.max_attempts} attempts, "
                        f"and {key} needs reconciliation")

    async def _lookup(self, key: str, tool: Tool) -> str | None:
        if tool.lookup is None:
            raise ToolError(f"{key} may or may not have taken effect, and {tool.name} has no lookup to check, "
                            "so it needs reconciliation before it runs again")
        return await tool.lookup(key)

    def _confirm(self, key: str, result: str, notify: Callable[..., None], how: str) -> str:
        self.journal.record_effect(key, "confirmed", result)
        notify("effect_confirmed", f"{key} {how}", key=key)
        return result
