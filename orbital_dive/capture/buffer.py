"""Rolling frame buffer.

Keep the rolling buffer at downscaled resolution to save VRAM; keep only
the last second or two at native resolution, long enough to pull a crop.
Zero retention: nothing is written to disk.

Two tiers, both bounded deques:
* native tier — the last ``native_seconds`` of full-resolution frames
  (default 2 s), for native-resolution crops (perception/crop.py);
* downscaled tier — a longer history resized to ``downscaled_size``
  (default 1080p) with cv2 INTER_AREA, the feed size for the VLM.

Thread-safe: the capture thread pushes while the planner/VLM side reads.
"""

from __future__ import annotations

import threading
from collections import deque

import cv2
import numpy as np

from ..config import CaptureConfig
from .desktop import Frame


class FrameBuffer:
    def __init__(self, cfg: CaptureConfig | None = None, *,
                 native_seconds: float | None = None,
                 fps: float | None = None,
                 downscaled_seconds: float = 10.0):
        self.cfg = cfg if cfg is not None else CaptureConfig()
        if native_seconds is not None or fps is not None:
            self.cfg = self.cfg.model_copy(update={
                k: v for k, v in (("native_seconds_kept", native_seconds),
                                  ("fps", fps)) if v is not None})
        if self.cfg.fps <= 0:
            raise ValueError("capture fps must be positive")
        self._lock = threading.Lock()
        self._native: deque[Frame] = deque(
            maxlen=max(1, int(self.cfg.native_seconds_kept * self.cfg.fps)))
        self._downscaled: deque[Frame] = deque(
            maxlen=max(1, int(downscaled_seconds * self.cfg.fps)))

    # -- write side (capture thread) ---------------------------------------

    def push(self, frame: Frame) -> None:
        small = self._downscale(frame)
        with self._lock:
            self._native.append(frame)
            self._downscaled.append(small)

    def _downscale(self, frame: Frame) -> Frame:
        """Fit inside downscaled_size preserving aspect ratio (no upscale)."""
        max_w, max_h = self.cfg.downscaled_size
        scale = min(max_w / frame.width, max_h / frame.height, 1.0)
        if scale >= 1.0:
            return frame  # already small enough; share the same pixels
        w = max(1, round(frame.width * scale))
        h = max(1, round(frame.height * scale))
        arr = cv2.resize(frame.as_array(), (w, h), interpolation=cv2.INTER_AREA)
        return Frame(width=w, height=h, timestamp=frame.timestamp,
                     pixels=arr.tobytes())

    # -- read side (planner / VLM / crop reader) ----------------------------

    def latest(self) -> Frame | None:
        """Most recent native-resolution frame (for crops and decisions)."""
        with self._lock:
            return self._native[-1] if self._native else None

    def latest_downscaled(self) -> Frame | None:
        """Most recent VLM-feed-size frame."""
        with self._lock:
            return self._downscaled[-1] if self._downscaled else None

    def native_frames(self) -> list[Frame]:
        """Snapshot of the native tier, oldest first."""
        with self._lock:
            return list(self._native)

    def downscaled_frames(self) -> list[Frame]:
        """Snapshot of the downscaled tier, oldest first."""
        with self._lock:
            return list(self._downscaled)

    def crop(self, region: tuple[int, int, int, int],
             frame: Frame | None = None) -> Frame:
        """Native-resolution crop (x, y, w, h) from ``frame`` or the latest.

        The region is clamped to the frame bounds. Raises ValueError when
        no frame is available or the region does not intersect the frame.
        """
        src = frame if frame is not None else self.latest()
        if src is None:
            raise ValueError("no frame captured yet")
        x, y, w, h = region
        x0 = max(0, min(x, src.width))
        y0 = max(0, min(y, src.height))
        x1 = max(0, min(x + w, src.width))
        y1 = max(0, min(y + h, src.height))
        if x1 <= x0 or y1 <= y0:
            raise ValueError(f"crop region {region} outside {src.width}x{src.height} frame")
        arr = src.as_array()[y0:y1, x0:x1]
        return Frame(width=x1 - x0, height=y1 - y0, timestamp=src.timestamp,
                     pixels=np.ascontiguousarray(arr).tobytes())

    def clear(self) -> None:
        with self._lock:
            self._native.clear()
            self._downscaled.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._native)
