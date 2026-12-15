"""Cheap pixel-diff gate and screen-delta event emitter.

A cheap diff runs on every captured frame; the vision model is only
invoked when the diff says something changed, or right before the
executor makes a decision. The diff check is also what produces the
screen-delta events (dialog appeared, page loaded, progress finished)
that stream into the planner context — gating and event emission are
the same component.

Implementation: downscale each frame to a small working grid (default
320x180), abs-diff against the previous frame in BGR, threshold per
pixel, and measure the changed fraction. Above ``threshold`` the frame
is an event; a coarse region analysis names it:

* "loaded"  — most of the screen changed at once (navigation, app switch)
* "dialog"  — a compact centered box changed over a stable background
* "changed" — anything else above threshold

Below threshold nothing is emitted (None): the VLM stays gated. Events
are plain text via ``ScreenDelta.describe()`` / ``DeltaContext`` so only
text ever reaches the planner.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np

from .desktop import Frame

# Per-pixel change sensitivity on the working grid: max channel abs-diff
# above this counts as a changed pixel (filters compression/cursor noise).
PIXEL_TOLERANCE = 16


@dataclass(frozen=True)
class ScreenDelta:
    kind: str            # "changed" | "dialog" | "loaded"
    region: tuple[int, int, int, int] | None = None  # x, y, w, h in native pixels
    changed_fraction: float = 0.0
    timestamp: float = 0.0

    def describe(self) -> str:
        """One-line text event for the planner context."""
        pct = f"{self.changed_fraction * 100:.1f}%"
        if self.region is not None:
            x, y, w, h = self.region
            where = f" at ({x},{y}) {w}x{h}"
        else:
            where = ""
        label = {"loaded": "screen loaded/navigated",
                 "dialog": "dialog or popup appeared",
                 "changed": "screen changed"}.get(self.kind, self.kind)
        return f"[screen-delta] {label}: {pct} of pixels{where}"


def _to_bgr_grid(pixels, width: int, height: int,
                 grid: tuple[int, int]) -> np.ndarray:
    """Accept BGRA bytes/ndarray, downscale to the working grid, drop alpha."""
    arr = np.frombuffer(pixels, dtype=np.uint8) if isinstance(
        pixels, (bytes, bytearray, memoryview)) else np.asarray(pixels)
    arr = arr.reshape(height, width, -1)
    bgr = arr[:, :, :3]
    gw, gh = grid
    if (width, height) != (gw, gh):
        bgr = cv2.resize(bgr, (gw, gh), interpolation=cv2.INTER_AREA)
    return bgr


class DiffDetector:
    """Stateful per-frame diff; call update() on every delivered frame.

    Returns a ScreenDelta when the frame changed enough (VLM gate open),
    else None. The first frame establishes the baseline and emits a
    "loaded" event so the planner gets an initial scene description.
    """

    def __init__(self, threshold: float = 0.02, *,
                 grid_size: tuple[int, int] = (320, 180),
                 pixel_tolerance: int = PIXEL_TOLERANCE):
        if not 0.0 < threshold <= 1.0:
            raise ValueError("threshold must be in (0, 1]")
        self.threshold = threshold
        self.grid_size = grid_size
        self.pixel_tolerance = pixel_tolerance
        self._last: np.ndarray | None = None
        self._last_shape: tuple[int, int] | None = None

    def update(self, frame_pixels, width: int, height: int,
               timestamp: float | None = None) -> ScreenDelta | None:
        now = timestamp if timestamp is not None else time.monotonic()
        grid = _to_bgr_grid(frame_pixels, width, height, self.grid_size)
        prev, prev_shape = self._last, self._last_shape
        self._last = grid
        self._last_shape = (width, height)

        if prev is None or prev_shape != (width, height):
            # first frame, or resolution change (monitor switch): full load
            return ScreenDelta(kind="loaded", region=(0, 0, width, height),
                               changed_fraction=1.0, timestamp=now)

        diff = cv2.absdiff(grid, prev)
        changed = diff.max(axis=2) > self.pixel_tolerance
        fraction = float(changed.mean())
        if fraction < self.threshold:
            return None

        region = self._bounding_box(changed, width, height)
        kind = self._classify(changed, fraction, region, width, height)
        return ScreenDelta(kind=kind, region=region,
                           changed_fraction=fraction, timestamp=now)

    def update_frame(self, frame: Frame) -> ScreenDelta | None:
        """Convenience sink for DesktopCapture.add_sink()."""
        return self.update(frame.pixels, frame.width, frame.height,
                           frame.timestamp)

    # -- region analysis ----------------------------------------------------

    def _bounding_box(self, changed: np.ndarray, width: int,
                      height: int) -> tuple[int, int, int, int]:
        ys, xs = np.nonzero(changed)
        gh, gw = changed.shape
        sx, sy = width / gw, height / gh
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        return (int(x0 * sx), int(y0 * sy),
                max(1, int((x1 - x0) * sx)), max(1, int((y1 - y0) * sy)))

    def _classify(self, changed: np.ndarray, fraction: float,
                  region: tuple[int, int, int, int],
                  width: int, height: int) -> str:
        if fraction >= 0.5:
            return "loaded"  # half the screen replaced: navigation/app switch
        x, y, w, h = region
        area_frac = (w * h) / (width * height)
        cx, cy = x + w / 2, y + h / 2
        centered = (0.25 * width <= cx <= 0.75 * width
                    and 0.25 * height <= cy <= 0.75 * height)
        # compact box near screen center, denser than scattered edits
        if area_frac <= 0.35 and centered and fraction / max(area_frac, 1e-9) >= 0.4:
            return "dialog"
        return "changed"


class DeltaContext:
    """Rolling text log of screen-delta events for the planner context.

    Thread-safe: the capture thread appends while the planner side reads.
    Only text is kept — no pixels, zero retention beyond ``max_events``.
    """

    def __init__(self, max_events: int = 50):
        self._events: deque[ScreenDelta] = deque(maxlen=max_events)
        self._lock = threading.Lock()

    def add(self, delta: ScreenDelta | None) -> None:
        """Sink-friendly: None (stable frame) is ignored."""
        if delta is None:
            return
        with self._lock:
            self._events.append(delta)

    def render(self) -> str:
        """Recent events as text, oldest first, for decide()/plan_actions()."""
        with self._lock:
            return "\n".join(d.describe() for d in self._events)

    def events(self) -> list[ScreenDelta]:
        with self._lock:
            return list(self._events)

    def clear(self) -> None:
        with self._lock:
            self._events.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._events)
