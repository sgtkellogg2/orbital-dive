"""Dangerous-action gate (Phase 5).

Classify every action by reversibility before the executor runs it.
Irreversible ones (delete, send, pay, install, ...) get a short preview
bubble on the overlay plus a pause; any human input or cancel during the
pause aborts the action between micro-steps. A guard model scores risky
steps; low-confidence actions queue for explicit human confirmation.

Two entry points:

* ``check(action, target)`` — pure classification, no waiting. The
  executor calls this before every micro-step.
* ``run(subgoal, run_step)`` — the full gated flow: classify, guard-score,
  preview bubble + cancellable pause (or human-confirmation queue), then
  run the step with user-input priority and kill checks between slices.

Everything except the Windows input hook is platform-free and unit-tested
anywhere; time/sleep are injectable so tests never wait in real time.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable

from ..config import SafetyConfig
from .guard import GuardScorer, HeuristicGuardScorer
from .input_priority import InputPriorityHook

if TYPE_CHECKING:  # avoid the reflex <-> gate import cycle at runtime
    from ..executor.reflex import Subgoal

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Verdict:
    """Classification of one action before execution."""

    allowed: bool
    reason: str = ""
    preview_seconds: float = 0.0
    needs_confirmation: bool = False
    risk: float = 0.0


@dataclass
class GateOutcome:
    """Result of a fully gated ``run()``."""

    executed: bool
    verdict: Verdict
    cancelled: bool = False
    killed: bool = False
    timed_out: bool = False
    detail: str = ""


@dataclass
class _PendingConfirmation:
    subgoal: Subgoal
    verdict: Verdict
    event: threading.Event = field(default_factory=threading.Event)
    approved: bool = False


def describe(subgoal: Subgoal) -> str:
    """Human-readable one-liner for captions and preview bubbles."""
    text = f"{subgoal.verb} {subgoal.target}".strip()
    if subgoal.value:
        shown = subgoal.value if len(subgoal.value) <= 60 else subgoal.value[:57] + "..."
        text += f" ({shown})"
    return text


class DangerousActionGate:
    """Reversibility gate + guard scoring + cancellable preview pause.

    ``overlay`` is anything with ``preview(text, seconds)``,
    ``clear_preview()`` and ``caption(text)`` (the Phase 4 OverlayLayer);
    ``None`` disables visuals but keeps every safety check. ``hook`` is
    the user-input priority hook; when omitted a fresh one is created but
    NOT installed — call ``gate.hook.install()`` (Windows) to activate it.
    """

    IRREVERSIBLE = ("delete", "send", "pay", "publish", "overwrite", "install")
    # Aliases that mean the same irreversible thing.
    ALIASES = {
        "remove": "delete", "erase": "delete", "trash": "delete",
        "uninstall": "install", "submit": "send", "post": "publish",
        "purchase": "pay", "transfer": "pay", "wire": "pay",
    }

    def __init__(
        self,
        cfg: SafetyConfig | None = None,
        *,
        overlay=None,
        hook: InputPriorityHook | None = None,
        guard: GuardScorer | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        poll_interval: float = 0.05,
    ):
        self.cfg = cfg if cfg is not None else SafetyConfig()
        self.overlay = overlay
        self.hook = hook if hook is not None else InputPriorityHook(
            idle_seconds=self.cfg.user_idle_seconds, clock=clock)
        self.guard = guard if guard is not None else HeuristicGuardScorer()
        self._clock = clock
        self._sleep = sleep
        self.poll_interval = poll_interval
        self._pending: list[_PendingConfirmation] = []
        self._pending_lock = threading.Lock()

    # -- classification ------------------------------------------------------

    @classmethod
    def _verb(cls, action: str) -> str:
        verb = action.lower().split()[0] if action else ""
        return cls.ALIASES.get(verb, verb)

    def classify(self, action: str, target: str = "") -> tuple[str, float]:
        """Return (category, base_risk): irreversible | risky | reversible."""
        verb = self._verb(action)
        text = f"{action} {target}".lower()
        if verb in self.IRREVERSIBLE:
            return "irreversible", 1.0
        if any(word in text for word in self.IRREVERSIBLE):
            # e.g. click on a button named "Delete account".
            return "risky", 0.7
        return "reversible", 0.1

    def check(self, action: str, target: str = "") -> Verdict:
        """Pure pre-execution classification (no guard call, no waiting).

        Irreversible verbs are blocked until they go through the preview
        pause in ``run()``; risky-looking targets are flagged for guard
        scoring there. Reversible actions pass straight through.
        """
        category, risk = self.classify(action, target)
        if category == "irreversible":
            return Verdict(allowed=False,
                           reason="irreversible: needs preview + confirm",
                           preview_seconds=self.cfg.gate_pause_seconds,
                           risk=risk)
        if category == "risky":
            return Verdict(allowed=True, reason="risky target: guard-scored at run",
                           risk=risk)
        return Verdict(allowed=True, risk=risk)

    # -- human confirmation queue ---------------------------------------------

    def pending_confirmations(self) -> list[Subgoal]:
        with self._pending_lock:
            return [p.subgoal for p in self._pending]

    def approve_next(self) -> Subgoal | None:
        """Approve the oldest queued action (FIFO). Returns it, or None."""
        with self._pending_lock:
            if not self._pending:
                return None
            pending = self._pending.pop(0)
        pending.approved = True
        pending.event.set()
        return pending.subgoal

    def reject_next(self) -> Subgoal | None:
        """Reject the oldest queued action; its run() returns cancelled."""
        with self._pending_lock:
            if not self._pending:
                return None
            pending = self._pending.pop(0)
        pending.approved = False
        pending.event.set()
        return pending.subgoal

    def _wait_for_confirmation(self, subgoal: Subgoal, verdict: Verdict) -> GateOutcome:
        pending = _PendingConfirmation(subgoal, verdict)
        with self._pending_lock:
            self._pending.append(pending)
        if self.overlay is not None:
            self.overlay.caption(f"Waiting for your OK: {describe(subgoal)}")
        deadline = self._clock() + self.cfg.confirm_timeout_seconds
        try:
            while True:
                if self.hook.killed:
                    return GateOutcome(False, verdict, killed=True,
                                       detail="kill hotkey while queued")
                if pending.event.wait(self.poll_interval):
                    if pending.approved:
                        return GateOutcome(True, verdict, detail="human approved")
                    return GateOutcome(False, verdict, cancelled=True,
                                       detail="human rejected")
                if self._clock() >= deadline:
                    return GateOutcome(False, verdict, cancelled=True, timed_out=True,
                                       detail="confirmation timed out")
        finally:
            with self._pending_lock:
                if pending in self._pending:
                    self._pending.remove(pending)
            if self.overlay is not None:
                self.overlay.clear_caption()

    # -- preview pause ----------------------------------------------------------

    def _preview_pause(self, subgoal: Subgoal, verdict: Verdict) -> GateOutcome:
        """Show the bubble, wait out the countdown, abort on any interruption.

        Human keyboard/mouse input during the pause cancels the action
        (user-input priority); the kill hotkey stops it outright. With no
        interruption the action proceeds when the countdown elapses.
        """
        seconds = verdict.preview_seconds
        text = f"{describe(subgoal)}? This cannot be undone."
        if self.overlay is not None:
            self.overlay.preview(text, seconds)
        start = self._clock()
        try:
            while True:
                if self.hook.killed:
                    return GateOutcome(False, verdict, killed=True,
                                       detail="kill hotkey during preview")
                if self.cfg.cancel_on_user_input and self.hook.user_is_active():
                    return GateOutcome(False, verdict, cancelled=True,
                                       detail="user input during preview")
                remaining = seconds - (self._clock() - start)
                if remaining <= 0:
                    return GateOutcome(True, verdict, detail="preview elapsed")
                self._sleep(min(self.poll_interval, remaining))
        finally:
            if self.overlay is not None:
                self.overlay.clear_preview()

    # -- gated execution ----------------------------------------------------------

    def run(self, subgoal: Subgoal,
            run_step: Callable[[Subgoal], bool]) -> GateOutcome:
        """Run one subgoal through the full safety flow.

        ``run_step`` performs the actual work (the executor's micro-step
        loop); it must itself honour ``gate.hook`` between micro-steps.
        Returns a GateOutcome; ``executed`` is True only when the step ran
        to completion without cancel/kill.
        """
        action = f"{subgoal.verb} {subgoal.value}".strip()
        verdict = self.check(action, subgoal.target)
        if self.hook.killed:
            return GateOutcome(False, verdict, killed=True, detail="killed before start")

        category, _ = self.classify(action, subgoal.target)
        if category != "reversible" or self.cfg.guard_all_actions:
            score = self.guard.score(subgoal)
            verdict = Verdict(
                allowed=verdict.allowed, reason=verdict.reason,
                preview_seconds=verdict.preview_seconds,
                needs_confirmation=score < self.cfg.guard_min_confidence,
                risk=max(verdict.risk, 1.0 - score),
            )
            if verdict.needs_confirmation:
                outcome = self._wait_for_confirmation(subgoal, verdict)
                if not outcome.executed:
                    return outcome
            elif category == "irreversible":
                outcome = self._preview_pause(subgoal, verdict)
                if not outcome.executed:
                    return outcome

        # User-input priority: yield the desktop while the human is active.
        if self.cfg.pause_on_user_input:
            while self.hook.user_is_active() and not self.hook.killed:
                self._sleep(self.poll_interval)
        if self.hook.killed:
            return GateOutcome(False, verdict, killed=True, detail="killed before step")

        if self.overlay is not None:
            self.overlay.caption(describe(subgoal))
        try:
            ok = bool(run_step(subgoal))
        finally:
            if self.overlay is not None:
                self.overlay.clear_caption()
        if self.hook.killed:
            return GateOutcome(ok, verdict, killed=True, detail="killed mid-step")
        if not ok:
            return GateOutcome(False, verdict, cancelled=True, detail="step cancelled")
        return GateOutcome(True, verdict, detail="executed")


def gated_micro_steps(hook: InputPriorityHook, steps, run_one,
                      *, sleep: Callable[[float], None] = time.sleep,
                      poll_interval: float = 0.05) -> bool:
    """Run micro-steps with cancel-between-micro-steps semantics.

    Before each slice: kill wins immediately; while the human is actively
    using keyboard/mouse the loop pauses (user-input priority) and resumes
    when they stop. Returns False if killed or cancelled mid-sequence.
    ``run_one(step)`` returns False to cancel the rest of the sequence.
    """
    for step in steps:
        if hook.killed:
            return False
        while hook.user_is_active() and not hook.killed:
            sleep(poll_interval)
        if hook.killed:
            return False
        if not run_one(step):
            return False
    return not hook.killed
