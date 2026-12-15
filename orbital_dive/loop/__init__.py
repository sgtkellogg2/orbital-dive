"""Closed loop (T-1548): perception -> planner -> executor -> re-observe.

The MVP orchestrator: consumes screen-delta events, perception summaries
and voice events, maintains the rolling planner context, asks the
StrataPlanner for structured steps, runs them through the safety gate in
the reflex executor, re-observes to verify the effect, and logs every
step to a JSONL session log. Budgets (steps-per-turn, wall clock) and a
sticky emergency stop bound every turn.
"""

from .context import PlannerContext, StepRecord, TurnRecord
from .loop import ClosedLoop, TurnResult
from .session_log import SessionLog, iter_session, read_session, replay_summary
from .stop import EmergencyStop

__all__ = [
    "ClosedLoop",
    "TurnResult",
    "PlannerContext",
    "StepRecord",
    "TurnRecord",
    "SessionLog",
    "read_session",
    "iter_session",
    "replay_summary",
    "EmergencyStop",
]
