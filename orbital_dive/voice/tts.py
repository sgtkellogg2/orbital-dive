"""Sentence-level TTS streaming via max_headroom's Kokoro neural voice.

Why sentence-level: the planner streams tokens; waiting for the full reply
before speaking adds seconds of latency. We buffer tokens and flush each
complete sentence to the speaker as soon as its ender arrives, so speech
starts while the planner is still generating.

Why Kokoro: the Cockpit PC already runs the max_headroom voice avatar with a
fully offline Kokoro neural TTS (~330 MB model, cached). This module reuses
that engine (``kokoro_onnx.Kokoro``) rather than reimplementing synthesis.
Kokoro synthesizes faster than real-time; each sentence is synthesized and
played as a unit, and barge-in stops playback at the sentence boundary via
``sounddevice.stop()`` plus dropping the queue.

Threading: one dedicated worker thread owns synthesis + playback. ``speak()``
/``speak_sentence()`` enqueue from any thread; ``cancel()`` sets an Event the
worker checks between sentences and stops the sounddevice stream immediately.
While playing, each chunk is offered to the self-echo guard (max_headroom
``core.echo.EchoGuard``) so the pipeline can tell the user's voice apart from
the agent's own returning through the speakers.

``silent=True`` synthesizes without opening any output device — used by the
silent smoke test and headless checks (no audible output during development).

Windows-only at runtime; construction is platform-free and start() raises
off-Windows to match the repo's capture-stage convention.
"""

from __future__ import annotations

import logging
import queue
import re
import sys
import threading
import time
from typing import Callable

import numpy as np

from . import backend
from .config import TtsConfig

logger = logging.getLogger(__name__)

SentenceSink = Callable[[str, bool], None]  # (sentence, completed)


def split_sentences(text: str, enders: str = ".!?") -> tuple[list[str], str]:
    """Split text into complete sentences plus a trailing partial.

    A sentence is complete when it ends with an ender followed by whitespace
    or end-of-string. The trailing fragment (no ender yet) is returned
    separately so the caller can keep buffering planner tokens.

    >>> split_sentences("One. Two! Three?")
    (['One.', 'Two!', 'Three?'], '')
    >>> split_sentences("One. Two and")
    (['One.'], 'Two and')
    """
    if not text:
        return [], ""
    pattern = r"(?<=[" + re.escape(enders) + r"])(?=\s|$)"
    parts = re.split(pattern, text.strip())
    parts = [p.strip() for p in parts if p.strip()]
    if not parts:
        return [], ""
    last = parts[-1]
    if last and last[-1] in enders:
        return parts, ""
    return parts[:-1], last


def resample(samples: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Linear-interpolation resample of mono float32 (no extra dependency).

    Kokoro emits 24 kHz; the mic/STT path is 16 kHz. Same approach as
    max_headroom providers/audio.py: endpoint=False keeps spacing uniform.
    """
    samples = np.asarray(samples, dtype=np.float32).reshape(-1)
    if src_rate == dst_rate or samples.size == 0:
        return samples
    n_out = int(round(samples.size * (dst_rate / float(src_rate))))
    if n_out <= 0:
        return np.zeros(0, dtype=np.float32)
    idx = np.linspace(0, samples.size, num=n_out, endpoint=False)
    return np.interp(idx, np.arange(samples.size), samples).astype(np.float32)


class SentenceTts:
    """Queue-based sentence speaker (Kokoro) with barge-in cancel.

    ``speak(text)`` splits into sentences and enqueues them; the trailing
    partial is held until ``flush()`` (call when the planner stream ends).
    ``speak_sentence(s)`` enqueues one pre-split sentence directly.
    ``cancel()`` stops the current sentence and drops everything queued.
    ``wait_idle(timeout)`` blocks until the queue drains (for smoke tests).
    """

    def __init__(self, cfg: TtsConfig | None = None, *,
                 backend_path: str | None = None, echo_guard=None):
        self.cfg = TtsConfig.model_validate(cfg) if cfg is not None else TtsConfig()
        self._backend_path = backend_path
        self._echo_guard = echo_guard
        self._queue: queue.Queue[str | None] = queue.Queue()
        self._cancel = threading.Event()
        self._idle = threading.Event()
        self._idle.set()
        self._worker: threading.Thread | None = None
        self._kokoro = None
        self._sd = None                 # sounddevice module (lazy)
        self._started = False
        self._lock = threading.Lock()
        self._buffer = ""
        self._sinks: list[SentenceSink] = []
        self.sentences_spoken = 0
        self.sentences_cancelled = 0
        # Last synthesized sentence audio (float32 mono @ kokoro rate) — lets
        # silent tests inspect buffers/durations/energies without playback.
        self.last_audio: np.ndarray | None = None
        self.last_sample_rate: int = 0

    @property
    def running(self) -> bool:
        return self._started and self._worker is not None and self._worker.is_alive()

    @property
    def speaking(self) -> bool:
        return not self._idle.is_set()

    def add_sink(self, sink: SentenceSink) -> None:
        """Register a callable receiving (sentence, completed) per sentence."""
        with self._lock:
            self._sinks.append(sink)

    # -- lifecycle ---------------------------------------------------------

    def start(self) -> None:
        if sys.platform != "win32":
            raise RuntimeError(
                "SentenceTts requires Windows (Kokoro TTS on the Cockpit PC); "
                "run on Windows, not inside WSL."
            )
        if self.running:
            return
        root = backend.resolve_backend_root(self._backend_path)
        self._kokoro = backend.load_kokoro(
            root,
            voice=self.cfg.voice,
            speed=self.cfg.speed,
            model_path=self.cfg.model_path,
            voices_path=self.cfg.voices_path,
        )
        if not self.cfg.silent:
            import sounddevice as sd
            self._sd = sd
        self._cancel.clear()
        self._started = True
        self._worker = threading.Thread(target=self._run, name="tts-worker", daemon=True)
        self._worker.start()

    def _run(self) -> None:
        try:
            while True:
                # Idle only when the queue is empty AND nothing is speaking.
                # Set _idle before blocking on get() so wait_idle() cannot
                # return while a sentence is still queued.
                if self._queue.empty():
                    self._idle.set()
                item = self._queue.get()
                if item is None:
                    break
                self._idle.clear()
                if self._cancel.is_set():
                    self._drain()
                    self._cancel.clear()
                    self._notify(item, False)
                    continue
                try:
                    self._speak_one(item)
                except Exception:
                    logger.exception("TTS sentence failed: %r", item)
        finally:
            self._stop_playback()
            if self._echo_guard is not None:
                self._echo_guard.reset()

    def _speak_one(self, sentence: str) -> None:
        # Synthesize the whole sentence (Kokoro is faster than real-time).
        samples, sr = self._kokoro.create(
            sentence, voice=self.cfg.voice, speed=self.cfg.speed, lang=self.cfg.lang
        )
        audio = np.asarray(samples, dtype=np.float32).reshape(-1)
        self.last_audio = audio
        self.last_sample_rate = sr
        completed = True
        if self._cancel.is_set():
            completed = False
        elif not self.cfg.silent and audio.size > 0:
            completed = self._play(audio, sr)
        if completed:
            self.sentences_spoken += 1
        else:
            self.sentences_cancelled += 1
        self._notify(sentence, completed)

    def _play(self, audio: np.ndarray, sr: int) -> bool:
        """Play one sentence; return False if cancelled mid-playback.

        Uses an OutputStream callback that feeds each played block to the
        echo guard *as it goes to the speakers*, so the pipeline can reject
        self-echo as a barge-in trigger while the agent is talking. A cancel
        aborts the stream promptly, bounding barge-in latency to ~one block.
        """
        sd = self._sd
        block = max(1, int(sr * 0.05))  # 50 ms blocks
        pos = 0
        n = audio.size
        done = threading.Event()

        def callback(outdata, frames, time_info, status):
            nonlocal pos
            if self._cancel.is_set():
                outdata[:] = 0
                raise sd.CallbackAbort
            chunk = audio[pos:pos + frames]
            outdata[:chunk.size, 0] = chunk
            if chunk.size < frames:
                outdata[chunk.size:, 0] = 0
            self._note_echo(chunk, sr)
            pos += chunk.size
            if pos >= n:
                raise sd.CallbackStop

        try:
            with sd.OutputStream(samplerate=sr, channels=1, dtype="float32",
                                 device=self.cfg.output_device, blocksize=block,
                                 callback=callback, finished_callback=done.set):
                while not done.is_set() and not self._cancel.is_set():
                    done.wait(0.02)
        except Exception:
            logger.exception("TTS playback failed")
            return False
        if self._cancel.is_set():
            return False
        return True

    def _note_echo(self, audio: np.ndarray, sr: int) -> None:
        if self._echo_guard is None:
            return
        try:
            level = float(np.sqrt(np.mean(np.square(audio)))) if audio.size else 0.0
            self._echo_guard.note_output(audio, sr, level)
        except Exception:
            logger.exception("echo guard note_output failed")

    def _stop_playback(self) -> None:
        if self._sd is not None:
            try:
                self._sd.stop()
            except Exception:
                pass

    def _notify(self, sentence: str, completed: bool) -> None:
        with self._lock:
            sinks = list(self._sinks)
        for sink in sinks:
            try:
                sink(sentence, completed)
            except Exception:
                logger.exception("TTS sink %r failed", sink)

    def _drain(self) -> None:
        while True:
            try:
                item = self._queue.get_nowait()
            except queue.Empty:
                break
            if item is not None:
                self.sentences_cancelled += 1
                self._notify(item, False)

    # -- public API (any thread) -------------------------------------------

    def speak(self, text: str) -> None:
        """Buffer planner text; enqueue each complete sentence immediately.

        New speech starts a fresh turn: it clears any pending barge-in cancel
        so a stop on the previous turn cannot swallow this one.
        """
        if not text:
            return
        self._cancel.clear()
        self._buffer += text
        sentences, partial = split_sentences(self._buffer, self.cfg.sentence_enders)
        self._buffer = partial
        for s in sentences:
            self._queue.put(s)

    def flush(self) -> None:
        """Speak any buffered trailing fragment (planner stream ended)."""
        if self._buffer.strip():
            self._queue.put(self._buffer.strip())
        self._buffer = ""

    def speak_sentence(self, sentence: str) -> None:
        """Enqueue one pre-split sentence directly (fresh turn)."""
        if sentence.strip():
            self._cancel.clear()
            self._queue.put(sentence.strip())

    def cancel(self) -> None:
        """Barge-in: stop the current sentence and drop everything queued.

        Drains the queue here (not just in the worker) so a cancel before
        start(), or with the worker idle, still drops pending sentences.
        """
        self._cancel.set()
        self._buffer = ""
        self._stop_playback()
        self._drain()

    def wait_idle(self, timeout: float | None = None) -> bool:
        """Block until nothing is queued or speaking. True if idle reached.

        Polls the queue as well as the idle event so a sentence enqueued
        just before the call cannot be missed by a stale idle flag.
        """
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            if self._queue.empty() and self._idle.is_set():
                return True
            remaining = None if deadline is None else deadline - time.monotonic()
            if remaining is not None and remaining <= 0:
                return False
            self._idle.wait(min(remaining, 0.05) if remaining is not None else 0.05)

    def stop(self) -> None:
        self.cancel()
        self._queue.put(None)
        worker, self._worker = self._worker, None
        if worker is not None:
            worker.join(timeout=5.0)
        self._started = False
        self._idle.set()

    def __enter__(self) -> "SentenceTts":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()
