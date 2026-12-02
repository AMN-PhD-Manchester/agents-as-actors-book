"""Supervision strategies, in the style of Erlang/OTP."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Callable


class Directive(Enum):
    RESTART = "restart"
    STOP = "stop"
    ESCALATE = "escalate"


def always_restart(error: BaseException) -> Directive:
    return Directive.RESTART


@dataclass(frozen=True)
class Strategy:
    """How a parent treats a failing child.

    ``kind`` decides which children restart together. With ``one_for_one`` the failed child
    restarts and its siblings carry on, with ``one_for_all`` all of the parent's children restart, and with
    ``rest_for_one`` the failed child restarts along with the children started after it.
    More than ``max_restarts`` restarts within ``within`` seconds escalate the failure to the
    supervisor above the parent, which stops a crash loop from spinning forever.
    """

    kind: str = "one_for_one"
    max_restarts: int = 3
    within: float = 5.0
    decider: Callable[[BaseException], Directive] = always_restart

    def decide(self, error: BaseException) -> Directive:
        return self.decider(error)

    def targets(self, failed, children: list) -> list:
        if self.kind == "one_for_all":
            return list(children)
        if self.kind == "rest_for_one" and failed in children:
            return children[children.index(failed):]
        return [failed]
