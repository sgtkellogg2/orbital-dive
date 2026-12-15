"""The reflex executor: one subgoal in, input events out.

Chooses the backend by the control-surface hierarchy and keeps actions
as separate micro-steps so a cancel between them takes effect.
"""

from dataclasses import dataclass


@dataclass
class Subgoal:
    verb: str          # click | type | scroll | wait | read
    target: str        # accessibility name, selector, or region
    value: str = ""


class ReflexExecutor:
    """Backend choice + micro-step loop with the Phase 5 safety gate wired in.

    ``gate`` is a DangerousActionGate (or None for ungated use in tests).
    Every subgoal passes through ``gate.run()`` before any backend call;
    the micro-step loop checks the gate's input-priority hook between
    slices so human input pauses the agent and cancels take effect
    between micro-steps. The backend implementations themselves are
    Phase 3 work; this class owns the safety envelope around them.
    """

    def __init__(self, uia=None, cdp=None, input_layer=None, gate=None):
        self.uia = uia
        self.cdp = cdp
        self.input_layer = input_layer
        self.gate = gate

    def execute(self, subgoal: Subgoal) -> bool:
        """Run one subgoal; True only when it completed without cancel/kill."""
        if self.gate is None:
            return self._run_micro_steps(subgoal)
        outcome = self.gate.run(subgoal, self._run_micro_steps)
        return outcome.executed and not outcome.cancelled and not outcome.killed

    def _run_micro_steps(self, subgoal: Subgoal) -> bool:
        steps = self.plan_micro_steps(subgoal)
        if self.gate is not None and self.gate.cfg.cancel_between_micro_actions:
            from ..safety.gate import gated_micro_steps

            return gated_micro_steps(self.gate.hook, steps, self._run_one)
        for step in steps:
            if not self._run_one(step):
                return False
        return True

    def plan_micro_steps(self, subgoal: Subgoal) -> list[Subgoal]:
        """Split a subgoal into cancellable slices.

        Typing splits into small chunks so a cancel mid-text stops the
        rest; everything else is a single slice for now. Phase 3 backends
        may refine this (e.g. move-then-click as two slices).
        """
        if subgoal.verb == "type" and len(subgoal.value) > 16:
            chunks = [subgoal.value[i:i + 16] for i in range(0, len(subgoal.value), 16)]
            return [Subgoal("type", subgoal.target, chunk) for chunk in chunks]
        return [subgoal]

    def _run_one(self, step: Subgoal) -> bool:
        raise NotImplementedError("Phase 3: backend choice + input events")
