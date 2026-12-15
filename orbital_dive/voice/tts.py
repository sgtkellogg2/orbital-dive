"""Sentence-level TTS streaming via Windows SAPI (SpVoice).

Why sentence-level: the planner streams tokens; waiting for the full reply
before speaking adds seconds of latency. We buffer tokens and flush each
complete sentence to the speaker as soon as its ender arrives, so speech
starts while the planner is still generating.

Why SAPI: it is built into Windows (no extra runtime, no cloud), synthesizes
faster than real-time, and supports async speak + purge — the purge is the
barge-in stop path (verified: purge unblocks WaitUntilDone within ~50 ms and
kills queued-but-unspoken sentences too).

Threading: one dedicated worker thread owns the COM voice (CoInitialize per
thread). ``speak()``/``speak_sentence()`` enqueue from any thread; ``cancel()``
sets an Event the worker checks between completion polls, then purges and
drains the queue. No cross-thread COM calls are needed.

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

from .config import TtsConfig

logger = logging.getLogger(__name__)

# SAPI Speak flags
SVS_FLAGS_ASYNC = 1
SVS_PURGE_BEFORE_SPEAK = 2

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


class SentenceTts:
    """Queue-based sentence speaker with barge-in cancel.

    ``speak(text)`` splits into sentences and enqueues them; the trailing
    partial is held until ``flush()`` (call when the planner stream ends).
    ``speak_sentence(s)`` enqueues one pre-split sentence directly.
    ``cancel()`` stops the current sentence and drops everything queued.
    ``wait_idle(timeout)`` blocks until the queue drains (for smoke tests).
    """

    def __init__(self, cfg: TtsConfig | None = None):
        self.cfg = TtsConfig.model_validate(cfg) if cfg is not None else TtsConfig()
        self._queue: queue.Queue[str | None] = queue.Queue()
        self._cancel = threading.Event()
        self._idle = threading.Event()
        self._idle.set()
        self._worker: threading.Thread | None = None
        self._voice = None
        self._started = False
        self._lock = threading.Lock()
        self._buffer = ""
        self._sinks: list[SentenceSink] = []
        self.sentences_spoken = 0
        self.sentences_cancelled = 0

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
                "SentenceTts requires Windows (SAPI SpVoice); run on the "
                "Cockpit PC, not inside WSL."
            )
        if self.running:
            return
        self._cancel.clear()
        self._started = True
        self._worker = threading.Thread(target=self._run, name="tts-worker", daemon=True)
        self._worker.start()

    def _run(self) -> None:
        import pythoncom
        import win32com.client

        pythoncom.CoInitialize()
        try:
            voice = win32com.client.Dispatch("SAPI.SpVoice")
            voice.Rate = self.cfg.rate
            voice.Volume = self.cfg.volume
            if self.cfg.voice:
                voices = voice.GetVoices()
                for i in range(voices.Count):
                    if self.cfg.voice.lower() in voices.Item(i).GetDescription().lower():
                        voice.Voice = voices.Item(i)
                        break
            self._voice = voice
            while True:
                # Idle only when the queue is empty AND nothing is speaking.
                # Clear _idle before blocking on get() so wait_idle() cannot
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
                    self._speak_one(voice, item)
                except Exception:
                    logger.exception("TTS sentence failed: %r", item)
        finally:
            self._voice = None
            pythoncom.CoUninitialize()

    def _speak_one(self, voice, sentence: str) -> None:
        voice.Speak(sentence, SVS_FLAGS_ASYNC)
        completed = True
        while not self._cancel.is_set():
            if voice.WaitUntilDone(self.cfg.poll_ms):
                break
        if self._cancel.is_set():
            voice.Speak("", SVS_FLAGS_ASYNC | SVS_PURGE_BEFORE_SPEAK)
            self._drain()
            self._cancel.clear()
            completed = False
        if completed:
            self.sentences_spoken += 1
        else:
            self.sentences_cancelled += 1
        self._notify(sentence, completed)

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
        """Buffer planner text; enqueue each complete sentence immediately."""
        if not text:
            return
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
        """Enqueue one pre-split sentence directly."""
        if sentence.strip():
            self._queue.put(sentence.strip())

    def cancel(self) -> None:
        """Barge-in: stop the current sentence and drop the queue."""
        self._cancel.set()
        self._buffer = ""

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
