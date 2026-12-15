"""Microphone capture via sounddevice (PortAudio).

Delivers fixed-size mono float32 blocks at the configured sample rate to
registered sinks — typically EnergyVad.feed. The callback only queues
blocks (PortAudio callbacks must be fast); a worker thread drains the
queue into the sinks so VAD/STT work never runs in the audio callback.

sounddevice is cross-platform, but the real runtime is Windows (the mic
is on the Cockpit PC). Construction is platform-free; start() raises
RuntimeError off-Windows to match the repo's capture-stage convention.
No audio is written to disk (zero retention).
"""

from __future__ import annotations

import logging
import queue
import sys
import threading
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np

from .config import MicConfig

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AudioBlock:
    """One mic block: mono float32 in [-1, 1], owned memory."""

    samples: np.ndarray
    timestamp: float  # time.monotonic() when the block was captured
    sample_rate: int

    @property
    def seconds(self) -> float:
        return self.samples.size / self.sample_rate


AudioSink = Callable[[AudioBlock], None]


class MicCapture:
    """Streams mic blocks to sinks from a worker thread.

    Safe to construct on any platform; start() requires Windows. Sinks are
    called in registration order on the worker thread; a sink exception is
    logged and does not kill the stream.
    """

    def __init__(self, cfg: MicConfig | None = None):
        self.cfg = MicConfig.model_validate(cfg) if cfg is not None else MicConfig()
        if self.cfg.sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        if self.cfg.block_ms <= 0:
            raise ValueError("block_ms must be positive")
        self._sinks: list[AudioSink] = []
        self._lock = threading.Lock()
        self._stream = None
        self._worker: threading.Thread | None = None
        self._queue: queue.Queue[np.ndarray | None] = queue.Queue(maxsize=200)
        self._stop = threading.Event()
        self.blocks_delivered = 0
        self.blocks_dropped = 0

    @property
    def block_samples(self) -> int:
        return int(self.cfg.sample_rate * self.cfg.block_ms / 1000)

    @property
    def running(self) -> bool:
        return self._stream is not None and not self._stop.is_set()

    def add_sink(self, sink: AudioSink) -> None:
        with self._lock:
            self._sinks.append(sink)

    # -- lifecycle ---------------------------------------------------------

    def start(self) -> None:
        if sys.platform != "win32":
            raise RuntimeError(
                "MicCapture requires Windows (the microphone is on the "
                "Cockpit PC); run on Windows, not inside WSL."
            )
        if self.running:
            return
        import sounddevice as sd

        self._stop.clear()
        self.blocks_delivered = 0
        self.blocks_dropped = 0
        # drain any stale blocks from a previous session
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

        def callback(indata, frames, time_info, status):
            if status:
                logger.debug("mic status: %s", status)
            try:
                self._queue.put_nowait(indata[:, 0].copy())
            except queue.Full:
                self.blocks_dropped += 1  # consumer fell behind; drop oldest-ish

        try:
            self._stream = sd.InputStream(
                samplerate=self.cfg.sample_rate,
                channels=1,
                dtype="float32",
                blocksize=self.block_samples,
                device=self.cfg.device,
                callback=callback,
            )
            self._stream.start()
        except Exception as exc:
            self._stream = None
            raise RuntimeError(f"microphone capture failed to start: {exc}") from exc

        self._worker = threading.Thread(target=self._drain, name="mic-worker", daemon=True)
        self._worker.start()

    def _drain(self) -> None:
        while not self._stop.is_set():
            try:
                samples = self._queue.get(timeout=0.1)
            except queue.Empty:
                continue
            if samples is None:
                break
            block = AudioBlock(
                samples=samples,
                timestamp=time.monotonic(),
                sample_rate=self.cfg.sample_rate,
            )
            self.blocks_delivered += 1
            with self._lock:
                sinks = list(self._sinks)
            for sink in sinks:
                try:
                    sink(block)
                except Exception:
                    logger.exception("mic sink %r failed", sink)

    def stop(self) -> None:
        self._stop.set()
        stream, self._stream = self._stream, None
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:
                logger.exception("mic stop failed")
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        worker, self._worker = self._worker, None
        if worker is not None:
            worker.join(timeout=2.0)

    def __enter__(self) -> "MicCapture":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()
