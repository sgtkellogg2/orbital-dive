"""Desktop capture stage via Windows Graphics Capture (Phase 2).

Capture at native 4K; capture itself is nearly free and native frames are
needed for crop-based detail work. Must run on Windows, not inside WSL.
"""

from dataclasses import dataclass


@dataclass
class Frame:
    width: int
    height: int
    timestamp: float
    pixels: bytes  # BGRA from WGC


class DesktopCapture:
    """Yields native-resolution frames at the configured fps."""

    def __init__(self, fps: float = 5.0):
        self.fps = fps

    def start(self):
        raise NotImplementedError("Phase 2: wrap windows-capture (WGC)")

    def stop(self):
        raise NotImplementedError("Phase 2")
