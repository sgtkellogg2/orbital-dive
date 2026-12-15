"""Planner client for the two-PC split.

Everything on the perception side is local; only text crosses the
network. Screen state arrives as summaries plus screen-delta events;
control turns need near-instant responses, so planner calls run with
reasoning off by default.
"""

import httpx

from ..config import PlannerConfig


class StrataPlanner:
    def __init__(self, cfg: PlannerConfig):
        self.cfg = cfg
        self._client = httpx.Client(base_url=cfg.endpoint, timeout=30.0)

    def decide(self, context: str) -> str:
        """Send text context, get the next plan/subgoals as text."""
        raise NotImplementedError("Phase 2: chat-completions call, no reasoning")
