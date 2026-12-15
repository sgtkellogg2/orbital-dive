"""Voice events: the text surface the orchestrator (T-1548) consumes.

Every event carries a ``describe()`` one-liner so only text ever reaches
the planner context — same contract as capture's ScreenDelta. Partials are
provisional (they may be revised); finals are the instruction-bearing ones.

Barge-in semantics (Phase 1):
* ``SpeechStart`` while the agent is talking/acting -> pause the loop.
* ``StopKeyword`` on a final transcript -> cancel the current action sequence.
* ``FinalTranscript`` otherwise -> feed the orchestrator as an instruction.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable


@dataclass(frozen=True)
class SpeechStart:
    """VAD detected user speech onset (barge-in trigger)."""

    timestamp: float = 0.0

    def describe(self) -> str:
        return "[voice] user started speaking"


@dataclass(frozen=True)
class PartialTranscript:
    """Provisional transcription of the in-progress utterance."""

    text: str
    timestamp: float = 0.0

    def describe(self) -> str:
        return f"[voice-partial] {self.text}"


@dataclass(frozen=True)
class FinalTranscript:
    """Completed utterance; the orchestrator treats this as an instruction."""

    text: str
    timestamp: float = 0.0
    duration: float = 0.0  # seconds of audio in the utterance

    def describe(self) -> str:
        return f"[voice] user said: {self.text}"


@dataclass(frozen=True)
class SpeechEnd:
    """VAD detected end of speech (utterance finalized or dropped)."""

    timestamp: float = 0.0

    def describe(self) -> str:
        return "[voice] user stopped speaking"


@dataclass(frozen=True)
class BargeIn:
    """User speech interrupted the agent; loop should pause."""

    timestamp: float = 0.0

    def describe(self) -> str:
        return "[voice] barge-in: pausing agent for user speech"


@dataclass(frozen=True)
class StopKeyword:
    """A stop keyword was heard; cancel the current action sequence."""

    keyword: str
    text: str
    timestamp: float = 0.0

    def describe(self) -> str:
        return f"[voice] stop keyword '{self.keyword}': cancelling current actions"


VoiceEvent = (
    SpeechStart | PartialTranscript | FinalTranscript | SpeechEnd | BargeIn | StopKeyword
)
VoiceEventSink = Callable[[VoiceEvent], None]


def find_stop_keyword(text: str, keywords: list[str] | tuple[str, ...]) -> str | None:
    """Word-boundary, case-insensitive keyword match on a final transcript.

    Simple by design (Phase 1): "don't stop believing" still matches "stop".
    The orchestrator may add confirmation for ambiguous cases later.
    """
    lowered = text.lower()
    for kw in keywords:
        if re.search(r"\b" + re.escape(kw.lower()) + r"\b", lowered):
            return kw
    return None


class VoiceContext:
    """Rolling text log of voice events for the planner context.

    Thread-safe: the mic/STT threads append while the planner side reads.
    Only text is kept — no audio, zero retention beyond ``max_events``.
    Mirrors capture.DeltaContext so the orchestrator can render both the
    same way.
    """

    def __init__(self, max_events: int = 50):
        from collections import deque
        import threading

        self._events: deque[VoiceEvent] = deque(maxlen=max_events)
        self._lock = threading.Lock()

    def add(self, event: VoiceEvent | None) -> None:
        if event is None:
            return
        with self._lock:
            self._events.append(event)

    def render(self) -> str:
        with self._lock:
            return "\n".join(e.describe() for e in self._events)

    def events(self) -> list[VoiceEvent]:
        with self._lock:
            return list(self._events)

    def clear(self) -> None:
        with self._lock:
            self._events.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._events)
