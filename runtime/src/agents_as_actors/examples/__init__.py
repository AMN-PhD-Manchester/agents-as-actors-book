"""Example applications built on the runtime.

The ticket agent is the running example of the book. The support agent works in another domain on
the runtime the ticket agent uses, with the shop's tools, services, sub-agent and quarantine reader.
"""
from __future__ import annotations

from .support import SupportAgent
from .ticket import TicketAgent

EXAMPLES = {"ticket": TicketAgent, "support": SupportAgent}

__all__ = ["EXAMPLES", "SupportAgent", "TicketAgent"]
