"""The reflex executor: one subgoal in, input events out.

Chooses the backend by the control-surface hierarchy (UIA > DOM/CDP >
pixels) and keeps actions as separate micro-steps so a cancel between
them takes effect. Every action passes through the safety gate before
execution; dry-run mode logs intended actions without executing anything.

Two-tier dispatch: this fast reflex layer runs under the slow LLM planner
— the planner hands over Subgoals (see planner.strata_client.ActionPlan),
the reflex executes them without further model round trips, and only
surprises go back upstairs.

Safety envelope (Phase 5): every subgoal goes through ``gate.run()`` —
reversibility classification, guard scoring, preview pause / human-
confirmation queue for risky steps, and user-input priority — then long
typing is split into cancellable chunks checked against the gate's
input-priority hook between slices.
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass

from ..safety.gate import DangerousActionGate, Verdict, gated_micro_steps

logger = logging.getLogger(__name__)

# Targets that look like CSS selectors go to the DOM backend first.
_CSS_SELECTOR = re.compile(r"^[#.\[]|^[a-zA-Z][\w-]*[#.\[:]|^body$|^html$")
# Coordinate targets ("x,y") are the pixel path.
_COORD_TARGET = re.compile(r"^\s*-?\d+\s*,\s*-?\d+\s*$")


@dataclass
class Subgoal:
    verb: str          # click | type | scroll | wait | read
    target: str        # accessibility name, selector, or region
    value: str = ""


@dataclass
class ActionResult:
    """Outcome of one executed (or dry-run / gated) subgoal."""

    ok: bool
    backend: str = ""          # uia | cdp | pixels | none
    detail: str = ""           # human-readable explanation / read text
    gated: bool = False        # blocked by the safety gate
    dry_run: bool = False      # logged only, nothing executed


def _is_selector(target: str) -> bool:
    return bool(_CSS_SELECTOR.match(target))


def _is_coords(target: str) -> bool:
    return bool(_COORD_TARGET.match(target))


class ReflexExecutor:
    """Dispatches subgoals through UIA / CDP / SendInput behind the gate.

    Backends are injected (any may be None); ``gate`` defaults to a fresh
    DangerousActionGate (``None`` disables the safety envelope — tests
    only). ``dry_run=True`` logs every intended action and returns success
    without touching any backend. ``cancel`` is checked between micro-steps
    so a human interrupt takes effect promptly.
    """

    def __init__(self, uia=None, cdp=None, input_layer=None, *,
                 gate: DangerousActionGate | None = None,
                 dry_run: bool = False,
                 cancel=None,
                 on_action=None):
        self.uia = uia
        self.cdp = cdp
        self.input_layer = input_layer
        self.gate = gate if gate is not None else DangerousActionGate()
        self.dry_run = dry_run
        self.cancel = cancel            # callable() -> bool, checked per step
        self.on_action = on_action      # callable(ActionResult) observer hook
        self.last_result: ActionResult | None = None
        self._dispatch_result: ActionResult | None = None

    # -- gate ------------------------------------------------------------------

    def _check_gate(self, subgoal: Subgoal) -> Verdict:
        """Check-only path for custom gate objects without run().

        A blocked verdict carries preview_seconds: the overlay shows the
        preview bubble during that pause and the human may cancel between
        micro-steps. Execution only proceeds when the gate itself allows
        the action; the reflex never self-confirms an irreversible action.
        """
        action = f"{subgoal.verb} {subgoal.target}".strip()
        verdict = self.gate.check(action, subgoal.target)
        if not verdict.allowed and verdict.preview_seconds > 0:
            logger.info("gate preview %.1fs: %s", verdict.preview_seconds, action)
            deadline = time.monotonic() + verdict.preview_seconds
            while time.monotonic() < deadline:
                if self._cancelled():
                    return Verdict(allowed=False, reason="cancelled during preview")
                time.sleep(min(0.05, max(deadline - time.monotonic(), 0.0)))
        return verdict

    def _cancelled(self) -> bool:
        if self.cancel is not None and self.cancel():
            return True
        hook = getattr(self.gate, "hook", None)
        return bool(hook is not None and hook.killed)

    def _gate_blocks(self, subgoal: Subgoal) -> bool:
        """Pure classification block (no preview wait): irreversible verbs
        stay blocked even in dry-run — the preview/confirmation flow in
        gate.run() is the only way they execute."""
        action = f"{subgoal.verb} {subgoal.target}".strip()
        return not self.gate.check(action, subgoal.target).allowed

    # -- dispatch ----------------------------------------------------------------

    def execute(self, subgoal: Subgoal) -> bool:
        """Run one subgoal; True on success. See execute_detailed for why."""
        return self.execute_detailed(subgoal).ok

    def execute_detailed(self, subgoal: Subgoal) -> ActionResult:
        if self._cancelled():
            return self._finish(ActionResult(ok=False, detail="cancelled"))

        self._dispatch_result = None
        if hasattr(self.gate, "run"):
            # Full Phase 5 flow: classify, guard-score, preview/confirm,
            # user-input priority — then the micro-step dispatch below.
            outcome = self.gate.run(subgoal, self._run_micro_steps)
            result = self._dispatch_result
            if result is None:
                # Never dispatched: blocked by preview/confirm/kill/priority.
                result = ActionResult(
                    ok=False, gated=True,
                    detail=f"blocked by safety gate: {outcome.detail}")
            elif outcome.killed:
                result = ActionResult(
                    ok=False, backend=result.backend, gated=True,
                    detail=f"blocked by safety gate: {outcome.detail}")
            # A dispatched-but-failed step keeps its own detail (backend
            # miss, exception, mid-sequence cancel) — gate.run() reports
            # every False as "step cancelled", which would mask the cause.
            return self._finish(result)

        verdict = self._check_gate(subgoal)
        if not verdict.allowed:
            return self._finish(ActionResult(
                ok=False, gated=True,
                detail=f"blocked by safety gate: {verdict.reason}"))
        ok = self._run_micro_steps(subgoal)
        result = self._dispatch_result
        if result is None:
            result = ActionResult(ok=False, detail="cancelled")
        return self._finish(result)

    def _run_micro_steps(self, subgoal: Subgoal) -> bool:
        """gate.run() callback: split into cancellable slices, then dispatch.

        Long typing is chunked so a kill/cancel mid-text stops the rest;
        the hook is checked between slices (user-input priority pauses,
        kill wins immediately). The dispatch result is stashed for
        execute_detailed to turn into an ActionResult.
        """
        steps = self.plan_micro_steps(subgoal)
        if len(steps) > 1:
            ok = gated_micro_steps(self.gate.hook, steps, self._run_one,
                                   poll_interval=self.gate.poll_interval)
            if self._dispatch_result is None:
                self._dispatch_result = ActionResult(ok=ok)
            elif ok:
                self._dispatch_result.ok = True
            return ok
        ok = self._run_one(subgoal)
        if self._dispatch_result is None:
            self._dispatch_result = ActionResult(ok=ok)
        return ok

    def _run_step(self, subgoal: Subgoal) -> ActionResult:
        """Gate-approved execution: dry-run logging or backend dispatch."""
        if self.dry_run:
            # Dry-run never executes, so irreversible verbs stay blocked
            # outright — the preview/confirm flow is for real execution.
            if self._gate_blocks(subgoal):
                return ActionResult(
                    ok=False, gated=True,
                    detail="blocked by safety gate: irreversible action "
                           "(dry-run never executes)")
            backend = self._choose_backend(subgoal)
            logger.info("[dry-run] %s %r value=%r via %s",
                        subgoal.verb, subgoal.target, subgoal.value, backend)
            return ActionResult(
                ok=True, backend=backend, dry_run=True,
                detail=f"would {subgoal.verb} {subgoal.target!r} via {backend}")
        try:
            return self._dispatch(subgoal)
        except Exception as exc:
            logger.exception("reflex step failed: %s %r", subgoal.verb, subgoal.target)
            return ActionResult(ok=False, detail=f"{type(exc).__name__}: {exc}")

    def plan_micro_steps(self, subgoal: Subgoal) -> list[Subgoal]:
        """Split a subgoal into cancellable slices.

        Typing splits into small chunks so a cancel mid-text stops the
        rest; everything else is a single slice.
        """
        if (subgoal.verb == "type" and len(subgoal.value) > 16
                and self.gate is not None
                and getattr(getattr(self.gate, "cfg", None),
                            "cancel_between_micro_actions", False)):
            return [Subgoal("type", subgoal.target, subgoal.value[i:i + 16])
                    for i in range(0, len(subgoal.value), 16)]
        return [subgoal]

    def _run_one(self, step: Subgoal) -> bool:
        """One micro-slice through the backends (override point for tests).

        Stashes the ActionResult so execute_detailed can report backend
        and detail; overridden implementations that only return bool leave
        the stash empty and a plain success/failure result is synthesized.
        """
        result = self._run_step(step)
        self._dispatch_result = result
        return result.ok

    def execute_plan(self, subgoals: list[Subgoal]) -> list[ActionResult]:
        """Run micro-steps in order; stop at the first failure or cancel."""
        results = []
        for subgoal in subgoals:
            result = self.execute_detailed(subgoal)
            results.append(result)
            if not result.ok:
                break
        return results

    def _finish(self, result: ActionResult) -> ActionResult:
        self.last_result = result
        if self.on_action is not None:
            try:
                self.on_action(result)
            except Exception:
                logger.debug("on_action observer raised", exc_info=True)
        return result

    def _choose_backend(self, subgoal: Subgoal) -> str:
        """Control-surface hierarchy: UIA > DOM/CDP > pixels."""
        if subgoal.verb == "wait":
            return "none"
        if _is_coords(subgoal.target):
            return "pixels" if self.input_layer is not None else "none"
        if _is_selector(subgoal.target):
            if self.cdp is not None:
                return "cdp"
            return "uia" if self.uia is not None else "none"
        if self.uia is not None:
            return "uia"
        if self.cdp is not None:
            return "cdp"
        return "pixels" if self.input_layer is not None else "none"

    def _dispatch(self, subgoal: Subgoal) -> ActionResult:
        verb = subgoal.verb.lower()
        if verb == "wait":
            return self._do_wait(subgoal)
        if verb == "read":
            return self._do_read(subgoal)
        if verb not in ("click", "type", "scroll"):
            return ActionResult(ok=False, detail=f"unknown verb: {subgoal.verb!r}")

        backend = self._choose_backend(subgoal)
        if backend == "none":
            return ActionResult(ok=False, detail="no backend available for target")

        if backend == "pixels":
            return self._do_pixels(verb, subgoal)
        if backend == "cdp":
            result = self._do_cdp(verb, subgoal)
            if result.ok:
                return result
            # DOM miss: fall through the hierarchy to UIA, then pixels.
            if self.uia is not None:
                result = self._do_uia(verb, subgoal)
                if result.ok:
                    return result
            return self._fallback_pixels(verb, subgoal, after="cdp")
        # UIA first for native targets; browsers expose UIA too, but the
        # DOM is richer, so a UIA miss on a selector-shaped target tries CDP.
        result = self._do_uia(verb, subgoal)
        if result.ok:
            return result
        if self.cdp is not None and _is_selector(subgoal.target):
            result = self._do_cdp(verb, subgoal)
            if result.ok:
                return result
        return self._fallback_pixels(verb, subgoal, after="uia")

    # -- per-backend micro-steps ---------------------------------------------------

    def _do_uia(self, verb: str, subgoal: Subgoal) -> ActionResult:
        if self.uia is None:
            return ActionResult(ok=False, backend="uia", detail="no UIA backend")
        if verb == "click":
            ok = self.uia.click(subgoal.target, input_layer=self.input_layer)
        elif verb == "type":
            ok = self.uia.type_text(subgoal.target, subgoal.value,
                                    input_layer=self.input_layer)
        else:  # scroll
            amount = _parse_int(subgoal.value, default=3)
            ok = self.uia.scroll(subgoal.target, amount, input_layer=self.input_layer)
        return ActionResult(ok=bool(ok), backend="uia",
                            detail="" if ok else "element not found or action failed")

    def _do_cdp(self, verb: str, subgoal: Subgoal) -> ActionResult:
        if self.cdp is None:
            return ActionResult(ok=False, backend="cdp", detail="no CDP backend")
        if verb == "click":
            ok = self.cdp.click(subgoal.target)
        elif verb == "type":
            ok = self.cdp.type_text(subgoal.target, subgoal.value)
        else:  # scroll
            amount = _parse_int(subgoal.value, default=3)
            ok = self.cdp.scroll(subgoal.target, amount)
        return ActionResult(ok=bool(ok), backend="cdp",
                            detail="" if ok else "selector not found or action failed")

    def _do_pixels(self, verb: str, subgoal: Subgoal) -> ActionResult:
        if self.input_layer is None:
            return ActionResult(ok=False, backend="pixels", detail="no input layer")
        x, y = (int(p.strip()) for p in subgoal.target.split(","))
        if verb == "click":
            self.input_layer.click(x, y)
        elif verb == "type":
            self.input_layer.click(x, y)   # focus the spot first
            self.input_layer.type_text(subgoal.value)
        else:  # scroll
            amount = _parse_int(subgoal.value, default=3)
            self.input_layer.scroll(-amount, x=x, y=y)
        return ActionResult(ok=True, backend="pixels")

    def _fallback_pixels(self, verb: str, subgoal: Subgoal, *, after: str) -> ActionResult:
        """Last resort: resolve coordinates from UIA bounds, then SendInput."""
        if self.input_layer is None:
            return ActionResult(ok=False, backend=after,
                                detail="not found and no pixel fallback available")
        if self.uia is not None:
            info = self.uia.find(subgoal.target)
            if info is not None:
                x, y = info.center
                if verb == "click":
                    self.input_layer.click(x, y)
                elif verb == "type":
                    self.input_layer.click(x, y)
                    self.input_layer.type_text(subgoal.value)
                else:
                    amount = _parse_int(subgoal.value, default=3)
                    self.input_layer.scroll(-amount, x=x, y=y)
                return ActionResult(ok=True, backend="pixels",
                                    detail=f"via UIA bounds after {after} miss")
        return ActionResult(ok=False, backend=after,
                            detail="not found on any control surface")

    def _do_wait(self, subgoal: Subgoal) -> ActionResult:
        seconds = _parse_float(subgoal.value, default=0.5)
        deadline = time.monotonic() + max(seconds, 0.0)
        while time.monotonic() < deadline:
            if self._cancelled():
                return ActionResult(ok=False, detail="cancelled during wait")
            time.sleep(min(0.05, max(deadline - time.monotonic(), 0.0)))
        return ActionResult(ok=True, backend="none", detail=f"waited {seconds}s")

    def _do_read(self, subgoal: Subgoal) -> ActionResult:
        if _is_selector(subgoal.target) and self.cdp is not None:
            text = self.cdp.read(subgoal.target)
            if text:
                return ActionResult(ok=True, backend="cdp", detail=text)
        if self.uia is not None:
            text = self.uia.read(subgoal.target)
            if text:
                return ActionResult(ok=True, backend="uia", detail=text)
        if self.cdp is not None:
            text = self.cdp.read(subgoal.target)
            if text:
                return ActionResult(ok=True, backend="cdp", detail=text)
        return ActionResult(ok=False, detail="nothing readable at target")


def _parse_int(value: str, *, default: int) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _parse_float(value: str, *, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default
