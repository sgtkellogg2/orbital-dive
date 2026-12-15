"""Desktop capture stage via Windows Graphics Capture (Phase 2).

Capture at native resolution (4K on the Cockpit PC); capture itself is
nearly free and native frames are needed for crop-based detail work.
Must run on Windows, not inside WSL.

Wraps the ``windows-capture`` package (WGC): a background capture thread
delivers BGRA frames; we copy each into an owned ``Frame`` (the library's
buffer is only valid during the callback) and rate-limit delivery to the
configured fps. Frames go to registered sinks — typically FrameBuffer.push
and DiffDetector.update — so the cheap diff runs on every delivered frame
while the VLM stays gated downstream.

The module imports no Windows-only packages at import time; start()
raises RuntimeError off-Windows so everything can be unit-tested anywhere.
"""

from __future__ import annotations

import logging
import sys
import threading
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np

from ..config import CaptureConfig

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Frame:
    """One captured screen image, owned memory, never written to disk."""

    width: int
    height: int
    timestamp: float          # time.monotonic() when the frame was copied
    pixels: bytes             # tightly packed BGRA, width*height*4 bytes

    def as_array(self):
        """View as a numpy (height, width, 4) uint8 array (no copy)."""
        return np.frombuffer(self.pixels, dtype=np.uint8).reshape(
            self.height, self.width, 4)


FrameSink = Callable[[Frame], None]


class DesktopCapture:
    """Delivers native-resolution BGRA frames at the configured fps.

    Safe to construct on any platform; start() requires Windows. Sinks
    are called on the capture thread in registration order; exceptions
    from a sink are logged and do not kill the capture session.
    """

    def __init__(self, cfg: CaptureConfig | None = None, *,
                 fps: float | None = None, monitor_index: int | None = None,
                 window_name: str | None = None,
                 cursor_capture: bool = True):
        self.cfg = cfg if cfg is not None else CaptureConfig()
        if fps is not None:
            self.cfg = self.cfg.model_copy(update={"fps": fps})
        if self.cfg.fps <= 0:
            raise ValueError("capture fps must be positive")
        self.monitor_index = monitor_index
        self.window_name = window_name
        self.cursor_capture = cursor_capture
        self._sinks: list[FrameSink] = []
        self._lock = threading.Lock()
        self._control = None            # windows_capture.CaptureControl
        self._closed = threading.Event()
        self._error: BaseException | None = None
        self.frames_delivered = 0
        self._last_delivery = 0.0

    @property
    def fps(self) -> float:
        return self.cfg.fps

    @property
    def running(self) -> bool:
        return self._control is not None and not self._closed.is_set()

    def add_sink(self, sink: FrameSink) -> None:
        """Register a callable receiving every delivered Frame."""
        with self._lock:
            self._sinks.append(sink)

    # -- lifecycle ---------------------------------------------------------

    def start(self) -> None:
        if sys.platform != "win32":
            raise RuntimeError(
                "DesktopCapture requires Windows (Windows Graphics Capture "
                "via windows-capture); run on the Cockpit PC, not inside WSL."
            )
        if self.running:
            return
        from windows_capture import WindowsCapture

        self._closed.clear()
        self._error = None
        self._last_delivery = 0.0
        capture = WindowsCapture(
            cursor_capture=self.cursor_capture,
            draw_border=False,
            monitor_index=self.monitor_index,
            window_name=self.window_name,
        )
        interval = 1.0 / self.cfg.fps

        @capture.event
        def on_frame_arrived(frame, capture_control):
            now = time.monotonic()
            if now - self._last_delivery < interval:
                return  # rate-limit: WGC delivers at display refresh rate
            self._last_delivery = now
            try:
                owned = Frame(
                    width=int(frame.width),
                    height=int(frame.height),
                    timestamp=now,
                    # copy out of the mapped buffer before it is recycled;
                    # ascontiguousarray also strips any row padding
                    pixels=np.ascontiguousarray(frame.frame_buffer).tobytes(),
                )
            except Exception:
                logger.exception("frame copy failed; dropping frame")
                return
            self.frames_delivered += 1
            with self._lock:
                sinks = list(self._sinks)
            for sink in sinks:
                try:
                    sink(owned)
                except Exception:
                    logger.exception("capture sink %r failed", sink)

        @capture.event
        def on_closed():
            self._closed.set()

        try:
            self._control = capture.start_free_threaded()
        except Exception as exc:
            self._closed.set()
            raise RuntimeError(f"Windows Graphics Capture failed to start: {exc}") from exc

    def stop(self) -> None:
        control, self._control = self._control, None
        if control is not None:
            try:
                control.stop()
                control.wait()
            except Exception:
                logger.exception("capture stop failed")
        self._closed.set()

    def wait_closed(self, timeout: float | None = None) -> bool:
        """Wait until the capture item closes (e.g. target window closed)."""
        return self._closed.wait(timeout)

    def __enter__(self) -> "DesktopCapture":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()
