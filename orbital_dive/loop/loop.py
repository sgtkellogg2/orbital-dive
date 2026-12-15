"""Closed loop: perception -> planner -> executor -> re-observe (T-1548).

The MVP orchestrator wires the stages into one continuous loop:

    screen-delta events + perception summaries + voice events
        -> PlannerContext (rolling TEXT state)
        -> StrataPlanner.plan_actions() (structured steps, T-1544)
        -> safety gate (T-1552) inside ReflexExecutor (T-1546)
        -> re-observe (fresh perception summary + read-back)
        -> next turn, until the instruction is done or a budget hits

Budgets (``LoopConfig``): at most ``steps_per_turn`` planner steps per
turn and a ``turn_wall_seconds`` wall-clock cap, both checked between
micro-steps so a cut never interrupts an action mid-flight. The
emergency stop (``EmergencyStop``), the safety kill hotkey and the voice
stop keyword all cancel mid-loop; every step is appended to a JSONL
session log for replay/debugging.

Only TEXT crosses into the planner and into the log — no pixels, no
audio. The loop itself is platform-free (all Windows-specific behaviour
lives in the injected capture/executor/voice objects), so the decision
logic is unit-tested anywhere with fakes.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Callable

from ..capture.delta import DeltaContext
from ..config import LoopConfig, Settings
from ..executor.reflex import ActionResult, Subgoal
from ..planner.strata_client import ActionPlan, PlannerError, StrataPlanner
from ..voice.events import (
    BargeIn,
    FinalTranscript,
    SpeechStart,
    StopKeyword,
    VoiceContext,
)
from .context import PlannerContext, StepRecord, TurnRecord
from .session_log import SessionLog
from .stop import EmergencyStop

logger = logging.getLogger(__name__)


@dataclass
class TurnResult:
    """Outcome of one run_turn() call."""

    turn: int
    instruction: str
    thought: str = ""
    steps: list[ActionResult] = field(default_factory=list)
    subgoals: list[Subgoal] = field(default_factory=list)
    observation: str = ""
    reason: str = "completed"   # completed | step_budget | wall_clock |
    #                             stopped | killed | planner_error | no_steps
    ok: bool = True


class ClosedLoop:
    """One perception-planner-executor loop over injected stages.

    Required: ``planner`` (StrataPlanner) and ``executor`` (ReflexExecutor
    with the safety gate wired in). Optional: ``buffer`` (FrameBuffer) +
    ``summarizer`` (ScreenSummarizer) for perception, ``delta_context``
    for screen events, ``voice`` (VoicePipeline) for instructions and
    barge-in, ``hook`` (InputPriorityHook) for the kill hotkey.

    ``stop`` is the session's EmergencyStop; when omitted a fresh one is
    created. The executor's cancel callable is chained to it so a stop
    takes effect between the executor's own micro-steps too.
    """

    def __init__(
        self,
        planner: StrataPlanner,
        executor,
        *,
        settings: Settings | None = None,
        buffer=None,
        summarizer=None,
        delta_context: DeltaContext | None = None,
        voice=None,
        hook=None,
        stop: EmergencyStop | None = None,
        log: SessionLog | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.settings = settings if settings is not None else Settings()
        self.cfg: LoopConfig = self.settings.loop
        self.planner = planner
        self.executor = executor
        self.buffer = buffer
        self.summarizer = summarizer
        self.delta_context = delta_context if delta_context is not None else DeltaContext()
        self.voice = voice
        self.hook = hook
        self.stop = stop if stop is not None else EmergencyStop()
        self.log = log
        self._clock = clock
        self._sleep = sleep
        self.voice_context = VoiceContext()
        self.context = PlannerContext(self.cfg, delta_context=self.delta_context,
                                      voice_context=self.voice_context)
        self._instructions: list[str] = []
        self._lock = threading.Lock()
        self._turn = 0
        self._acting = False
        self._last_summary = ""
        self._stop_logged = False
        # Chain the executor's cancel to stop + kill so a mid-plan stop
        # takes effect between the executor's own micro-steps.
        prior_cancel = executor.cancel
        executor.cancel = lambda: self._cancelled() or bool(
            prior_cancel is not None and prior_cancel())
        if voice is not None:
            voice.add_event_sink(self.on_voice_event)
        # Kill hotkey wiring: construct the hook with
        # on_kill=lambda: loop.emergency_stop("kill hotkey") so the global
        # Ctrl+Alt+K chord fires the same sticky stop (see smoke_loop.py).
        # _cancelled() also mirrors hook.killed directly, so a kill takes
        # effect even without the callback.
        self._log("session_start",
                  session_id=getattr(self.log, "session_id", ""))

    # -- lifecycle -----------------------------------------------------------

    def close(self) -> None:
        if self.log is not None:
            self.log.close()

    def __enter__(self) -> "ClosedLoop":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    # -- stop / cancel ---------------------------------------------------------

    def emergency_stop(self, reason: str = "emergency stop") -> bool:
        """Cancel mid-loop from any thread. Sticky until reset()."""
        fired = self.stop.stop(reason)
        if fired:
            self._log_stop_once(reason)
            if self.voice is not None:
                try:
                    self.voice.cancel_speech()
                    self.voice.set_agent_activity(acting=False, talking=False)
                except Exception:
                    logger.debug("voice cancel on stop failed", exc_info=True)
        return fired

    def _cancelled(self) -> bool:
        if self.stop.stopped:
            return True
        return bool(self.hook is not None and self.hook.killed)

    def _log(self, event: str, **payload) -> None:
        if self.log is not None:
            try:
                self.log.log(event, **payload)
            except Exception:
                logger.debug("session log write failed", exc_info=True)

    def _log_stop_once(self, reason: str) -> None:
        """The stop is logged exactly once per session, wherever noticed."""
        if not self._stop_logged:
            self._stop_logged = True
            self._log("emergency_stop", reason=reason)

    # -- instruction intake ------------------------------------------------------

    def submit_instruction(self, text: str) -> None:
        """Queue a task (typed, from a test, or from another stage)."""
        text = text.strip()
        if not text:
            return
        with self._lock:
            self._instructions.append(text)
        self._log("instruction", text=text, source="submit")

    def on_voice_event(self, event) -> None:
        """VoicePipeline event sink: finals become instructions, stop
        keywords cancel, barge-in pauses the loop (handled in the wait)."""
        self.voice_context.add(event)
        if isinstance(event, FinalTranscript):
            self._log("voice_final", text=event.text)
            self.submit_instruction(event.text)
        elif isinstance(event, StopKeyword):
            self._log("voice_stop_keyword", keyword=event.keyword, text=event.text)
            self.emergency_stop(f"voice stop keyword: {event.keyword}")
        elif isinstance(event, (SpeechStart, BargeIn)):
            self._log("voice_barge_in", kind=type(event).__name__)

    def _next_instruction(self) -> str | None:
        with self._lock:
            if self._instructions:
                return self._instructions.pop(0)
        return None

    def wait_for_instruction(self, timeout: float | None = None) -> str | None:
        """Idle-poll until an instruction arrives (or stop/timeout).

        While waiting, the loop stays cheap: no planner calls, no VLM
        calls — just the poll interval. Returns None on stop/timeout.
        """
        deadline = None if timeout is None else self._clock() + timeout
        while not self._cancelled():
            instruction = self._next_instruction()
            if instruction is not None:
                return instruction
            if deadline is not None and self._clock() >= deadline:
                return None
            self._sleep(self.cfg.idle_poll_seconds)
        return None

    # -- perception --------------------------------------------------------------

    def observe(self, *, force: bool = False) -> str:
        """Refresh the perception summary (delta-gated unless force).

        With no summarizer/buffer the loop still runs on delta events
        alone (text-only perception); the summary stays empty.
        """
        if self.summarizer is None or self.buffer is None:
            return self._last_summary
        frame = self.buffer.latest_downscaled()
        if frame is None:
            return self._last_summary
        delta = None
        if self.delta_context is not None:
            events = self.delta_context.events()
            if events:
                delta = events[-1]
        try:
            summary = self.summarizer.summarize(frame, delta=delta, force=force)
        except Exception:
            logger.warning("perception summary failed; keeping previous",
                           exc_info=True)
            summary = self._last_summary
        if summary and summary != self._last_summary:
            self._log("perception", summary=summary, forced=force)
        self._last_summary = summary
        self.context.set_summary(summary)
        return summary

    def _settle_and_observe(self) -> str:
        """Re-observe after executing a plan: let the screen settle, then
        force a fresh summary so the planner can verify the effect."""
        if self.cfg.reobserve_settle_seconds > 0:
            self._sleep(self.cfg.reobserve_settle_seconds)
        return self.observe(force=True)

    # -- one turn ------------------------------------------------------------------

    def run_turn(self, instruction: str) -> TurnResult:
        """Perception -> planner -> gate -> executor -> re-observe, once.

        Budgets are checked between steps: at most ``steps_per_turn``
        steps and ``turn_wall_seconds`` wall clock. A stop/kill between
        steps ends the turn immediately; the current micro-step is never
        interrupted mid-flight (the executor's own cancel handles that).
        """
        self._turn += 1
        turn = self._turn
        result = TurnResult(turn=turn, instruction=instruction)
        started = self._clock()
        self.context.set_instruction(instruction)
        self._log("turn_start", turn=turn, instruction=instruction)
        self._set_acting(True)

        try:
            # 0. A stop fired before the turn (e.g. between instructions)
            # is logged here so the session log always shows why.
            if self._cancelled():
                result.ok = False
                result.reason = "killed" if (
                    self.hook is not None and self.hook.killed) else "stopped"
                self._log_stop_once(self.stop.reason or result.reason)
                self._log("turn_end", turn=turn, reason=result.reason, ok=False,
                          steps_run=0)
                return result

            # 1. Perceive: fresh summary right before the decision.
            self.observe(force=True)
            context_text = self.context.render()
            self._log("planner_context", turn=turn, chars=len(context_text))

            # 2. Plan: structured steps from the text-only planner.
            try:
                plan: ActionPlan = self.planner.plan_actions(context_text)
            except PlannerError as exc:
                result.ok = False
                result.reason = "planner_error"
                self._log("planner_error", turn=turn, error=str(exc))
                self._log("turn_end", turn=turn, reason="planner_error", ok=False,
                          steps_run=0)
                return result
            result.thought = plan.thought
            subgoals = plan.to_subgoals()
            self._log("plan", turn=turn, thought=plan.thought,
                      steps=[{"verb": s.verb, "target": s.target, "value": s.value}
                             for s in subgoals])
            if not subgoals:
                result.reason = "no_steps"
                self._log("turn_end", turn=turn, reason="no_steps")
                return result

            # 3. Execute through the safety gate, under both budgets.
            for index, subgoal in enumerate(subgoals):
                if self._cancelled():
                    result.ok = False
                    result.reason = "killed" if (
                        self.hook is not None and self.hook.killed) else "stopped"
                    self._log_stop_once(self.stop.reason or result.reason)
                    self._log("turn_cancelled", turn=turn, reason=result.reason,
                              step=index)
                    break
                if len(result.steps) >= self.cfg.steps_per_turn:
                    result.reason = "step_budget"
                    self._log("budget_cut", turn=turn, kind="steps",
                              limit=self.cfg.steps_per_turn, step=index)
                    break
                elapsed = self._clock() - started
                if elapsed >= self.cfg.turn_wall_seconds:
                    result.reason = "wall_clock"
                    self._log("budget_cut", turn=turn, kind="wall_clock",
                              limit=self.cfg.turn_wall_seconds,
                              elapsed=round(elapsed, 3), step=index)
                    break
                self._log("step_start", turn=turn, step=index,
                          verb=subgoal.verb, target=subgoal.target,
                          value=subgoal.value)
                action = self.executor.execute_detailed(subgoal)
                result.steps.append(action)
                result.subgoals.append(subgoal)
                self._log("step_result", turn=turn, step=index,
                          verb=subgoal.verb, target=subgoal.target,
                          ok=action.ok, backend=action.backend,
                          gated=action.gated, dry_run=action.dry_run,
                          detail=action.detail)
                if not action.ok:
                    result.ok = False
                    result.reason = "stopped" if self._cancelled() else "step_failed"
                    break

            # 4. Re-observe: verify the effect of what ran.
            result.observation = self._settle_and_observe()
            self._log("reobserve", turn=turn, summary=result.observation,
                      steps_run=len(result.steps))
            if result.reason == "completed" and not result.ok:
                result.reason = "step_failed"
            self._log("turn_end", turn=turn, reason=result.reason,
                      ok=result.ok, steps_run=len(result.steps),
                      elapsed=round(self._clock() - started, 3))
            return result
        finally:
            self._set_acting(False)
            self.context.add_turn(TurnRecord(
                turn=turn, instruction=instruction, thought=result.thought,
                steps=[StepRecord(verb=s.verb, target=s.target, value=s.value,
                                  ok=a.ok, backend=a.backend, detail=a.detail)
                       for s, a in zip(result.subgoals, result.steps)],
                observation=result.observation, stop_reason=result.reason))

    def _set_acting(self, acting: bool) -> None:
        self._acting = acting
        if self.voice is not None:
            try:
                self.voice.set_agent_activity(acting=acting)
            except Exception:
                logger.debug("voice activity update failed", exc_info=True)

    # -- the continuous loop ---------------------------------------------------------

    def run(self, max_turns: int | None = None) -> list[TurnResult]:
        """Run turns until stopped, the turn cap, or no instruction arrives.

        Waits for instructions between turns (voice finals or
        submit_instruction). An emergency stop ends the loop for good;
        the session log records why.
        """
        cap = self.cfg.max_turns if max_turns is None else max_turns
        results: list[TurnResult] = []
        while not self._cancelled():
            if cap and len(results) >= cap:
                break
            instruction = self.wait_for_instruction()
            if instruction is None:
                break  # stopped while idle
            results.append(self.run_turn(instruction))
            if self._cancelled():
                break
        reason = self.stop.reason if self.stop.stopped else (
            "kill hotkey" if (self.hook is not None and self.hook.killed)
            else "turn cap reached" if cap and len(results) >= cap
            else "no instruction")
        self._log("session_end", turns=len(results), reason=reason)
        return results
