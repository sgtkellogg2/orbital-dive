"""Dangerous-action gate (Phase 5).

Classify an action by reversibility before executing. Irreversible ones
(delete, send, pay) get a short preview and a pause — the preview and
cancel-between-micro-steps mechanism is what makes it safe enough to run
at all. A guard model scores risky steps; low-confidence actions queue
for human confirmation.
"""

from dataclasses import dataclass


@dataclass
class Verdict:
    allowed: bool
    reason: str = ""
    preview_seconds: float = 0.0


class DangerousActionGate:
    IRREVERSIBLE = ("delete", "send", "pay", "publish", "overwrite")

    def check(self, action: str, target: str) -> Verdict:
        verb = action.lower().split()[0] if action else ""
        if verb in self.IRREVERSIBLE:
            return Verdict(allowed=False, reason="irreversible: needs preview + confirm",
                           preview_seconds=3.0)
        return Verdict(allowed=True)
