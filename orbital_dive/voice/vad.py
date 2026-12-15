"""Energy VAD: gate the STT on speech, buffer utterances, emit start/end.

Pure numpy, platform-free, unit-testable anywhere. Feed fixed-size blocks
(100 ms at 16 kHz) from the mic; the VAD decides when an utterance begins
and ends and keeps the audio for the streaming transcriber.

State machine:
* idle -> active after ``onset_blocks`` consecutive blocks above the RMS
  threshold. The utterance includes ``preroll_blocks`` of pre-onset audio
  so the first word is not clipped.
* active -> idle after ``silence_blocks`` consecutive quiet blocks (the
  trailing silence is kept in the utterance for the final transcribe).
* active utterances longer than ``max_utterance_seconds`` are force-ended
  so a stuck-open mic cannot grow the buffer without bound.

The VAD does no transcription itself; it returns transition events and
exposes the utterance buffer for the STT stage to re-transcribe as partials.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from .config import VadConfig


@dataclass(frozen=True)
class VadTransition:
    """One state change: "start" (speech onset) or "end" (speech offset)."""

    kind: str  # "start" | "end"
    timestamp: float = 0.0
    forced: bool = False  # True when ended by max_utterance_seconds


def block_rms(block: np.ndarray) -> float:
    """RMS of a float32 mono block normalized to [-1, 1]."""
    if block.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(block, dtype=np.float32))))


class EnergyVad:
    """Stateful per-block VAD. Call feed() on every mic block.

    Returns a VadTransition on onset/offset, else None. While active,
    ``utterance`` holds the accumulated float32 audio (including preroll);
    it is cleared on offset. ``active`` reflects the current state.
    """

    def __init__(self, cfg: VadConfig | None = None, *,
                 sample_rate: int = 16000):
        self.cfg = VadConfig.model_validate(cfg) if cfg is not None else VadConfig()
        if self.cfg.rms_threshold <= 0:
            raise ValueError("rms_threshold must be positive")
        if self.cfg.onset_blocks < 1 or self.cfg.silence_blocks < 1:
            raise ValueError("onset/silence blocks must be >= 1")
        self.sample_rate = sample_rate
        self.active = False
        self._loud_run = 0
        self._quiet_run = 0
        self._preroll: deque[np.ndarray] = deque(maxlen=self.cfg.preroll_blocks)
        self._utterance: list[np.ndarray] = []
        self._utterance_samples = 0

    @property
    def utterance(self) -> np.ndarray | None:
        """Current utterance audio (float32 mono), or None when idle."""
        if not self._utterance:
            return None
        return np.concatenate(self._utterance)

    @property
    def utterance_seconds(self) -> float:
        return self._utterance_samples / self.sample_rate

    def feed(self, block: np.ndarray, timestamp: float = 0.0) -> VadTransition | None:
        """Process one mono float32 block; return a transition or None."""
        block = np.asarray(block, dtype=np.float32).reshape(-1)
        rms = block_rms(block)
        loud = rms > self.cfg.rms_threshold

        if not self.active:
            self._preroll.append(block)
            if loud:
                self._loud_run += 1
                if self._loud_run >= self.cfg.onset_blocks:
                    return self._start(timestamp)
            else:
                self._loud_run = 0
            return None

        # active: accumulate everything (including trailing silence)
        self._utterance.append(block)
        self._utterance_samples += block.size
        if loud:
            self._quiet_run = 0
        else:
            self._quiet_run += 1
            if self._quiet_run >= self.cfg.silence_blocks:
                return self._end(timestamp)
        if self.utterance_seconds >= self.cfg.max_utterance_seconds:
            return self._end(timestamp, forced=True)
        return None

    def _start(self, timestamp: float) -> VadTransition:
        self.active = True
        self._loud_run = 0
        self._quiet_run = 0
        self._utterance = list(self._preroll)
        self._utterance_samples = sum(b.size for b in self._utterance)
        self._preroll.clear()
        return VadTransition(kind="start", timestamp=timestamp)

    def _end(self, timestamp: float, *, forced: bool = False) -> VadTransition:
        self.active = False
        self._loud_run = 0
        self._quiet_run = 0
        return VadTransition(kind="end", timestamp=timestamp, forced=forced)

    def take_utterance(self) -> np.ndarray | None:
        """Return the buffered utterance and clear it (call after "end")."""
        audio = self.utterance
        self._utterance = []
        self._utterance_samples = 0
        return audio

    def reset(self) -> None:
        """Drop all state (e.g. after a barge-in cancel)."""
        self.active = False
        self._loud_run = 0
        self._quiet_run = 0
        self._preroll.clear()
        self._utterance = []
        self._utterance_samples = 0
