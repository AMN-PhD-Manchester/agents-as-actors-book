"""The reference runtime from Agents as Actors, by Adrian Mircea Nenu and Mingfei Sun.

An application describes its tools, services and agents, and the runtime runs it on supervised
actors with a journal, an effect ledger, approvals, a quarantine and model actors. The ticket agent
of the book and a customer support agent are in ``examples``, and ``coding`` holds a coding agent for
a repository you point it at.
"""
from .runtime import App, Runtime, RuntimeConfig

__version__ = "0.1.0"
__all__ = ["App", "Runtime", "RuntimeConfig"]
