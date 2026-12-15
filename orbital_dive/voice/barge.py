"""Barge-in: user speech pauses the loop; a stop keyword cancels actions.

Pure decision logic, platform-free and unit-testable. The pipeline feeds
it VAD transitions and final transcripts plus the agent's current activity
state; it returns the voice events the orchestrator should act on.

Semantics (Phase 1, from the ticket):
* User speech onset while the agent is talking or acting -> BargeIn event
  (pause the loop) and cancel TTS so the agent stops talking immediately.
* A stop keyword in a FINAL transcript -> StopKeyword event (cancel the
  current action sequence). Partials never trigger cancels — they are
  provisional and would cause false stops mid-word.
* Any other final transcript -> FinalTranscript instruction for the
  orchestrator (T-1548), plus SpeechEnd.

The controller does not touch the executor itself; it emits events and
calls the TTS cancel hook. Wiring to the orchestrator's pause/cancel is
T-1548's job — this module is the voice-side decision surface.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from .config import BargeInConfig
from .events import (
    BargeIn,
    FinalTranscript,
    PartialTranscript,
    SpeechEnd,
    SpeechStart,
    StopKeyword,
    VoiceEvent,
    find_stop_keyword,
)


@dataclass
class AgentActivity:
    """What the agent is doing right now (set by the orchestrator/pipeline)."""

    talking: bool = False   # TTS is speaking
    acting: bool = False    # executor is running an action sequence

    @property
    def busy(self) -> bool:
        return self.talking or self.acting


class BargeInController:
    """Decides barge-in/cancel events from voice input + agent activity.

    ``on_speech_start`` / ``on_partial`` / ``on_final`` return the list of
    events to emit (possibly empty). The TTS cancel hook is called exactly
    once per barge-in when configured.
    """

    def __init__(self, cfg: BargeInConfig | None = None, *,
                 activity: AgentActivity | None = None,
                 cancel_tts: Callable[[], None] | None = None):
        self.cfg = BargeInConfig.model_validate(cfg) if cfg is not None else BargeInConfig()
        self.activity = activity if activity is not None else AgentActivity()
        self._cancel_tts = cancel_tts
        self.barge_ins = 0
        self.stop_keywords = 0

    def on_speech_start(self, timestamp: float = 0.0) -> list[VoiceEvent]:
        events: list[VoiceEvent] = [SpeechStart(timestamp=timestamp)]
        if self.cfg.pause_on_speech and self.activity.busy:
            events.append(BargeIn(timestamp=timestamp))
            self.barge_ins += 1
            if self.cfg.cancel_tts_on_barge_in and self._cancel_tts is not None:
                self._cancel_tts()
        return events

    def on_partial(self, text: str, timestamp: float = 0.0) -> list[VoiceEvent]:
        if not text.strip():
            return []
        return [PartialTranscript(text=text, timestamp=timestamp)]

    def on_final(self, text: str, *, timestamp: float = 0.0,
                 duration: float = 0.0) -> list[VoiceEvent]:
        events: list[VoiceEvent] = []
        text = text.strip()
        if text:
            keyword = find_stop_keyword(text, self.cfg.stop_keywords)
            if keyword is not None:
                events.append(StopKeyword(keyword=keyword, text=text,
                                          timestamp=timestamp))
                self.stop_keywords += 1
                if self._cancel_tts is not None:
                    self._cancel_tts()
            events.append(FinalTranscript(text=text, timestamp=timestamp,
                                          duration=duration))
        events.append(SpeechEnd(timestamp=timestamp))
        return events
