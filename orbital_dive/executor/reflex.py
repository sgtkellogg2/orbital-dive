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
    def __init__(self, uia=None, cdp=None, input_layer=None):
        self.uia = uia
        self.cdp = cdp
        self.input_layer = input_layer

    def execute(self, subgoal: Subgoal) -> bool:
        raise NotImplementedError("Phase 3: backend choice + micro-step loop")
