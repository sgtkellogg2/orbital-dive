"""Voice pipeline: mic -> VAD -> streaming STT -> events, plus TTS + barge-in.

Wires the Phase 1 voice stage into one object the orchestrator (T-1548)
can drive:

    pipeline = VoicePipeline()
    pipeline.add_event_sink(voice_context.add)   # text events for planner
    pipeline.start()                             # Windows only
    ...
    pipeline.speak("Working on it.")             # sentence-level TTS
    pipeline.set_agent_activity(talking=True)    # barge-in awareness
    ...
    pipeline.stop()

Audio path: MicCapture delivers 100 ms float32 blocks to ``_on_block``,
which feeds EnergyVad. On speech onset the barge-in controller decides
whether to pause/cancel (gated by the self-echo guard so the agent's own
voice returning through the speakers does not count as user speech); while
active, PartialClock triggers re-transcribes of the growing utterance
(partials); on offset, one final transcribe yields the instruction-bearing
FinalTranscript (and StopKeyword when heard).

STT and TTS reuse the max_headroom voice avatar's engines (local Whisper +
Kokoro neural TTS) via voice/backend.py — no cloud, no rolled-own synthesis.

All voice events go to registered sinks AND are available via the built-in
VoiceContext for planner rendering. No audio is written to disk.

Windows-only at runtime (mic, Whisper, Kokoro); construction is platform-free
and start() raises off-Windows. The pure decision logic (VAD, barge-in,
sentence splitting, partial clock) is unit-tested anywhere.
"""

from __future__ import annotations

import logging
import threading
import time

import numpy as np

from .barge import AgentActivity, BargeInController
from .config import VoiceConfig
from .events import VoiceContext, VoiceEvent, VoiceEventSink
from .mic import AudioBlock, MicCapture
from .stt import PartialClock, StreamingStt
from .tts import SentenceTts
from .vad import EnergyVad

logger = logging.getLogger(__name__)


class VoicePipeline:
    """One-object voice stage: capture, recognize, speak, barge-in.

    Thread-safety: mic blocks arrive on the mic worker thread; TTS runs on
    its own thread; event sinks are called from the mic worker thread. The
    orchestrator may call speak()/set_agent_activity()/stop() from any thread.
    """

    def __init__(self, cfg: VoiceConfig | None = None):
        self.cfg = VoiceConfig.model_validate(cfg) if cfg is not None else VoiceConfig()
        self.mic = MicCapture(self.cfg.mic)
        self.vad = EnergyVad(self.cfg.vad, sample_rate=self.cfg.mic.sample_rate)
        self.stt = StreamingStt(self.cfg.stt, backend_path=self.cfg.backend_path)
        # The self-echo guard is loaded on start() (Windows); until then it is
        # None and barge-in is ungated (fine for headless/feed_audio tests).
        self._echo_guard = None
        self.tts = SentenceTts(self.cfg.tts, backend_path=self.cfg.backend_path,
                               echo_guard=None)
        self.activity = AgentActivity()
        self.barge_in = BargeInController(
            self.cfg.barge_in,
            activity=self.activity,
            cancel_tts=self.tts.cancel,
        )
        self.context = VoiceContext()
        self._sinks: list[VoiceEventSink] = []
        self._lock = threading.Lock()
        self._clock = PartialClock(self.cfg.stt.partial_interval)
        self._started = False
        # Echo-guard barge-in gating state: consecutive mic blocks the guard
        # calls a different voice. ``_echo_required`` is read from the guard
        # once loaded (it demands more evidence in a reverberant room).
        self._user_run = 0
        self._echo_required = 1
        self.mic.add_sink(self._on_block)
        self.tts.add_sink(self._on_sentence)

    @property
    def running(self) -> bool:
        return self._started

    def add_event_sink(self, sink: VoiceEventSink) -> None:
        with self._lock:
            self._sinks.append(sink)

    def _emit(self, event: VoiceEvent) -> None:
        self.context.add(event)
        with self._lock:
            sinks = list(self._sinks)
        for sink in sinks:
            try:
                sink(event)
            except Exception:
                logger.exception("voice event sink %r failed", sink)

    def _emit_all(self, events: list[VoiceEvent]) -> None:
        for event in events:
            self._emit(event)

    # -- lifecycle ---------------------------------------------------------

    def start(self) -> None:
        """Start mic + TTS and load the STT model. Windows only."""
        if self._started:
            return
        self.stt.load()          # raises off-Windows / on missing model
        if self.cfg.barge_in.echo_guard:
            from . import backend
            root = backend.resolve_backend_root(self.cfg.backend_path)
            self._echo_guard = backend.load_echo_guard(root)
            self.tts._echo_guard = self._echo_guard
            self._echo_required = self._echo_guard.required_blocks
        self.tts.start()         # raises off-Windows
        self.mic.start()         # raises off-Windows
        self._started = True
        logger.info("voice pipeline started (model=%s)", self.cfg.stt.model)

    def stop(self) -> None:
        self._started = False
        self.mic.stop()
        self.tts.stop()
        self.stt.close()
        self.vad.reset()
        self._clock.reset()

    def __enter__(self) -> "VoicePipeline":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()

    # -- orchestrator-facing API -------------------------------------------

    def speak(self, text: str) -> None:
        """Sentence-level TTS: buffer tokens, speak each complete sentence."""
        self.activity.talking = True
        self.tts.speak(text)

    def flush_speech(self) -> None:
        """Speak the trailing fragment (planner stream ended)."""
        self.tts.flush()

    def set_agent_activity(self, *, talking: bool | None = None,
                           acting: bool | None = None) -> None:
        if talking is not None:
            self.activity.talking = talking
        if acting is not None:
            self.activity.acting = acting

    def cancel_speech(self) -> None:
        self.tts.cancel()
        self.activity.talking = False

    # -- audio path (mic worker thread) -------------------------------------

    def _on_block(self, block: AudioBlock) -> None:
        # Self-echo gating: while the agent is talking, the mic may hear its
        # own voice returning through the speakers. The echo guard (fed by the
        # TTS playback path) classifies each block; only a run of blocks it
        # calls a *different* voice may trigger barge-in. The guard is fed on
        # every block so it keeps calibrating to the room. When no guard is
        # loaded (headless/feed_audio), barge-in is ungated.
        if self._echo_guard is not None:
            level = float(np.sqrt(np.mean(np.square(block.samples)))) if block.samples.size else 0.0
            if self._echo_guard.is_user_speech(block.samples, block.sample_rate,
                                               level, when=block.timestamp):
                self._user_run += 1
            else:
                self._user_run = 0
            barge_ok = (not self.activity.talking) or self._user_run >= self._echo_required
        else:
            barge_ok = True

        transition = self.vad.feed(block.samples, block.timestamp)
        if transition is not None:
            if transition.kind == "start":
                self._clock.reset()
                if barge_ok:
                    self._emit_all(self.barge_in.on_speech_start(block.timestamp))
            else:  # end
                self._finalize(block.timestamp)
        if self.vad.active:
            audio = self.vad.utterance
            if audio is not None and self._clock.due(block.timestamp, audio.size / block.sample_rate):
                result = self.stt.transcribe(audio, timestamp=block.timestamp)
                self._emit_all(self.barge_in.on_partial(result.text, block.timestamp))

    def _finalize(self, timestamp: float) -> None:
        audio = self.vad.take_utterance()
        self._clock.reset()
        if audio is None or audio.size == 0:
            self._emit_all(self.barge_in.on_final("", timestamp=timestamp))
            return
        result = self.stt.transcribe(audio, is_final=True, timestamp=timestamp)
        self._emit_all(self.barge_in.on_final(
            result.text, timestamp=timestamp, duration=result.duration))

    def _on_sentence(self, sentence: str, completed: bool) -> None:
        # When the TTS queue drains, the agent is no longer talking.
        if self.tts.wait_idle(timeout=0.0):
            self.activity.talking = False

    # -- headless self-test support -----------------------------------------

    def feed_audio(self, samples: np.ndarray, *, sample_rate: int = 16000,
                   start_time: float = 0.0) -> None:
        """Feed pre-recorded/synthesized audio through the same VAD+STT path.

        Used by the smoke script's --self-test mode (no mic needed) and by
        integration tests on Windows. Blocks are fed synchronously.
        """
        samples = np.asarray(samples, dtype=np.float32).reshape(-1)
        block_samples = int(sample_rate * self.cfg.mic.block_ms / 1000)
        for i in range(0, samples.size - block_samples + 1, block_samples):
            block = AudioBlock(
                samples=samples[i:i + block_samples],
                timestamp=start_time + i / sample_rate,
                sample_rate=sample_rate,
            )
            self._on_block(block)
        # flush any active utterance at end of input
        if self.vad.active:
            self._finalize(start_time + samples.size / sample_rate)
