"""Streaming STT via faster-whisper (local, no cloud).

Partials: while the VAD says speech is active, re-transcribe the growing
utterance buffer every ``partial_interval`` seconds. Each pass yields a
provisional transcript that may be revised by the next pass — the same
contract as streaming LLM tokens. On VAD offset, one final transcribe of
the complete utterance produces the instruction-bearing FinalTranscript.

faster-whisper accepts a numpy float32 mono 16 kHz array directly (no
ffmpeg, no disk). The model is loaded lazily on first use so importing this
module never pulls in ctranslate2/torch. CPU int8 by default keeps the
planner's VRAM budget intact; ~0.2 s per partial pass on the lab machine.

Windows-only at runtime (the mic and model live on the Cockpit PC);
construction is platform-free and load() raises off-Windows to match the
repo's capture-stage convention.
"""

from __future__ import annotations

import logging
import sys
import time
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from .config import SttConfig

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Transcript:
    """One transcription result (partial or final)."""

    text: str
    timestamp: float = 0.0
    duration: float = 0.0   # seconds of audio transcribed
    is_final: bool = False


class StreamingStt:
    """Lazy-loaded faster-whisper wrapper with partial/final transcribe.

    ``transcribe(audio)`` runs one greedy pass and joins the segments above
    the no-speech threshold. ``PartialClock`` decides when enough time has
    passed for the next partial (kept separate so it is unit-testable).
    """

    def __init__(self, cfg: SttConfig | None = None):
        self.cfg = SttConfig.model_validate(cfg) if cfg is not None else SttConfig()
        if self.cfg.partial_interval <= 0:
            raise ValueError("partial_interval must be positive")
        self._model: Any = None
        self._load_error: Exception | None = None

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        """Load the model (idempotent). Raises RuntimeError off-Windows."""
        if self._model is not None:
            return
        if sys.platform != "win32":
            raise RuntimeError(
                "StreamingStt requires Windows (local Whisper on the Cockpit "
                "PC); run on Windows, not inside WSL."
            )
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise RuntimeError(
                "faster-whisper is not installed; pip install faster-whisper"
            ) from exc
        t0 = time.monotonic()
        try:
            self._model = WhisperModel(
                self.cfg.model,
                device=self.cfg.device,
                compute_type=self.cfg.compute_type,
            )
        except Exception as exc:
            self._load_error = exc
            raise RuntimeError(f"Whisper model load failed: {exc}") from exc
        logger.info("Whisper %s loaded in %.1fs (%s/%s)",
                    self.cfg.model, time.monotonic() - t0,
                    self.cfg.device, self.cfg.compute_type)

    def transcribe(self, audio: np.ndarray, *, is_final: bool = False,
                   timestamp: float | None = None) -> Transcript:
        """One greedy pass over mono float32 16 kHz audio.

        Segments whose no_speech_prob exceeds the threshold are dropped
        (Whisper hallucinates text on noise/silence). Returns an empty
        Transcript when nothing survives.
        """
        self.load()
        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        now = timestamp if timestamp is not None else time.monotonic()
        duration = audio.size / 16000
        if audio.size == 0:
            return Transcript(text="", timestamp=now, duration=0.0, is_final=is_final)
        segments, _info = self._model.transcribe(
            audio,
            language=self.cfg.language,
            beam_size=self.cfg.beam_size,
            condition_on_previous_text=False,
            vad_filter=False,  # our EnergyVad already gated the audio
        )
        parts = []
        for seg in segments:
            if seg.no_speech_prob > self.cfg.no_speech_threshold:
                continue
            text = seg.text.strip()
            if text:
                parts.append(text)
        return Transcript(
            text=" ".join(parts),
            timestamp=now,
            duration=duration,
            is_final=is_final,
        )

    def close(self) -> None:
        self._model = None


class PartialClock:
    """Decides when the next partial re-transcribe is due.

    Pure logic, unit-testable: call ``due(now, audio_seconds)`` on every
    mic block while speech is active; it returns True at most once per
    ``interval`` and only when there is enough new audio to be worth a pass.
    """

    def __init__(self, interval: float, *, min_audio_seconds: float = 0.3):
        if interval <= 0:
            raise ValueError("interval must be positive")
        self.interval = interval
        self.min_audio_seconds = min_audio_seconds
        self._last: float | None = None

    def due(self, now: float, audio_seconds: float) -> bool:
        if audio_seconds < self.min_audio_seconds:
            return False
        if self._last is None or now - self._last >= self.interval:
            self._last = now
            return True
        return False

    def reset(self) -> None:
        self._last = None
