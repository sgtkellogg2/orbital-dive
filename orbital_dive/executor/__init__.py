"""Reflex executor: maps (screen state, subgoal) to input events.

Fast micro-patterns (find element by accessibility name, click, wait for
state change) run without an LLM round trip; the planner intervenes only
on surprises. Backend order: UIA first, DOM+CDP for browsers, pixels last.
Every action passes the safety gate; dry-run logs without executing.
"""

from .cdp import CDPError, CDPEndpoint, list_targets
from .reflex import ActionResult, ReflexExecutor, Subgoal
from .send_input import SendInputLayer
from .uia import ElementInfo, UIABackend

__all__ = [
    "ActionResult",
    "CDPError",
    "CDPEndpoint",
    "ElementInfo",
    "ReflexExecutor",
    "SendInputLayer",
    "Subgoal",
    "UIABackend",
    "list_targets",
]

