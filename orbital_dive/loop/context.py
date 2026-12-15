"""Planner context: the rolling TEXT state the closed loop maintains.

The planner never sees a pixel. This object assembles, per turn:

* the current instruction (voice final transcript or typed task),
* the latest perception summary (small-VLM text, delta-gated),
* recent screen-delta events (capture's DeltaContext),
* recent voice events (the VoiceContext),
* a bounded history of previous turns (instruction, thought, steps and
  their outcomes, re-observation) so the planner can verify effects and
  avoid repeating failed actions.

Everything is text and bounded (``LoopConfig.context_max_chars`` /
``context_max_history``); rendering drops the oldest history first, never
the current instruction or the fresh screen state.
"""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass, field

from ..config import LoopConfig


@dataclass
class StepRecord:
    """One executed step, as remembered for the planner history."""

    verb: str
    target: str
    value: str = ""
    ok: bool = False
    backend: str = ""
    detail: str = ""

    def describe(self) -> str:
        status = "ok" if self.ok else "FAILED"
        text = f"{self.verb} {self.target!r}"
        if self.value:
            shown = self.value if len(self.value) <= 40 else self.value[:37] + "..."
            text += f" value={shown!r}"
        text += f" -> {status}"
        if self.backend:
            text += f" via {self.backend}"
        if self.detail and not self.ok:
            text += f" ({self.detail})"
        return text


@dataclass
class TurnRecord:
    """One completed turn: what was asked, planned, done and observed."""

    turn: int
    instruction: str
    thought: str = ""
    steps: list[StepRecord] = field(default_factory=list)
    observation: str = ""
    stop_reason: str = ""

    def describe(self) -> str:
        lines = [f"[turn {self.turn}] instruction: {self.instruction}"]
        if self.thought:
            lines.append(f"  thought: {self.thought}")
        for step in self.steps:
            lines.append(f"  - {step.describe()}")
        if self.observation:
            lines.append(f"  observed after: {self.observation}")
        if self.stop_reason:
            lines.append(f"  ended: {self.stop_reason}")
        return "\n".join(lines)


class PlannerContext:
    """Thread-safe rolling context; capture/voice threads feed it while
    the loop thread renders it for the planner."""

    def __init__(self, cfg: LoopConfig | None = None, *,
                 delta_context=None, voice_context=None):
        self.cfg = cfg if cfg is not None else LoopConfig()
        self.delta_context = delta_context   # capture.DeltaContext or None
        self.voice_context = voice_context   # voice.VoiceContext or None
        self._lock = threading.Lock()
        self._instruction = ""
        self._summary = ""
        self._history: deque[TurnRecord] = deque(maxlen=self.cfg.context_max_history)

    # -- write side ----------------------------------------------------------

    def set_instruction(self, text: str) -> None:
        with self._lock:
            self._instruction = text.strip()

    def set_summary(self, text: str) -> None:
        with self._lock:
            self._summary = text.strip()

    def add_turn(self, record: TurnRecord) -> None:
        with self._lock:
            self._history.append(record)

    # -- read side -----------------------------------------------------------

    @property
    def instruction(self) -> str:
        with self._lock:
            return self._instruction

    @property
    def summary(self) -> str:
        with self._lock:
            return self._summary

    def history(self) -> list[TurnRecord]:
        with self._lock:
            return list(self._history)

    def render(self) -> str:
        """Assemble the planner context, bounded by context_max_chars.

        Priority when trimming: current instruction and fresh screen
        state always stay; oldest turn history is dropped first, then
        delta/voice event lines are truncated from the top.
        """
        with self._lock:
            instruction = self._instruction
            summary = self._summary
            history = list(self._history)

        parts: list[str] = []
        if instruction:
            parts.append(f"CURRENT INSTRUCTION: {instruction}")
        else:
            parts.append("CURRENT INSTRUCTION: (none — wait for the user)")
        if summary:
            parts.append(f"SCREEN SUMMARY:\n{summary}")
        if self.delta_context is not None:
            deltas = self.delta_context.render()
            if deltas:
                parts.append(f"RECENT SCREEN EVENTS:\n{deltas}")
        if self.voice_context is not None:
            voice = self.voice_context.render()
            if voice:
                parts.append(f"RECENT VOICE EVENTS:\n{voice}")
        if history:
            parts.append("PREVIOUS TURNS (oldest first):\n"
                         + "\n".join(t.describe() for t in history))
        text = "\n\n".join(parts)

        budget = self.cfg.context_max_chars
        if len(text) <= budget:
            return text
        # Over budget: drop oldest history entries until it fits.
        while history and len(text) > budget:
            history.pop(0)
            parts[-1] = ("PREVIOUS TURNS (oldest first):\n"
                         + "\n".join(t.describe() for t in history)) if history else ""
            text = "\n\n".join(p for p in parts if p)
        if len(text) > budget:
            # Still over: hard-truncate the tail (history), keep the head.
            text = text[:budget] + "\n[context truncated]"
        return text
