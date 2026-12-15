"""Rolling frame buffer.

Keep the rolling buffer at downscaled resolution to save VRAM; keep only
the last second or two at native resolution, long enough to pull a crop.
Zero retention: nothing is written to disk.
"""

from collections import deque

from .desktop import Frame


class FrameBuffer:
    def __init__(self, native_seconds: float = 2.0, fps: float = 5.0):
        self._native: deque[Frame] = deque(maxlen=max(1, int(native_seconds * fps)))

    def push(self, frame: Frame) -> None:
        self._native.append(frame)

    def latest(self) -> Frame | None:
        return self._native[-1] if self._native else None
