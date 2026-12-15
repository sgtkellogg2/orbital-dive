"""Overlay scene model: what the agent wants shown, independent of Windows.

Pure data + animation math so it can be unit-tested anywhere (no pywin32).
The Windows layer (layer.py) renders this scene; nothing here imports
Windows APIs. All coordinates are screen pixels in virtual-desktop space
(the union of all monitors, origin at the primary monitor's top-left).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Ripple:
    """Expanding ring marking an agent click."""

    x: int
    y: int
    started_at: float
    duration: float = 0.6
    max_radius: float = 48.0

    def progress(self, now: float) -> float:
        """0.0 at birth, 1.0 when finished."""
        if self.expired(now):
            return 1.0
        return min(max((now - self.started_at) / self.duration, 0.0), 1.0)

    def radius(self, now: float) -> float:
        # ease-out: fast start, gentle finish
        p = self.progress(now)
        return self.max_radius * (1.0 - (1.0 - p) ** 2)

    def alpha(self, now: float) -> float:
        """Opacity multiplier 1.0 -> 0.0 over the ripple's life."""
        return 1.0 - self.progress(now)

    def expired(self, now: float) -> bool:
        return now - self.started_at >= self.duration


@dataclass(frozen=True)
class TeachingCircle:
    """Pulsing highlight around a UI element the agent is explaining."""

    x: int
    y: int
    radius: float
    label: str = ""
    started_at: float = 0.0
    duration: float | None = None  # None = stays until cleared

    def pulse_scale(self, now: float, period: float = 1.2) -> float:
        """Breathing scale factor, ~0.95..1.05, sinusoidal."""
        phase = ((now - self.started_at) % period) / period
        return 1.0 + 0.05 * math.sin(2.0 * math.pi * phase)

    def expired(self, now: float) -> bool:
        return self.duration is not None and now - self.started_at >= self.duration


@dataclass(frozen=True)
class Caption:
    """One line describing what the agent is doing right now."""

    text: str
    started_at: float
    ttl: float | None = None  # None = sticky until replaced/cleared

    def expired(self, now: float) -> bool:
        return self.ttl is not None and now - self.started_at >= self.ttl


@dataclass(frozen=True)
class PreviewBubble:
    """Warning bubble for a dangerous action (T-1548 gate flow).

    Shown during the gate's preview pause before an irreversible action;
    carries the countdown so the human sees exactly how long they have.
    """

    text: str
    seconds: float
    started_at: float
    x: int | None = None  # anchor near the target; None = default corner
    y: int | None = None

    def remaining(self, now: float) -> float:
        return max(self.seconds - (now - self.started_at), 0.0)

    def expired(self, now: float) -> bool:
        return self.remaining(now) <= 0.0


@dataclass
class OverlayScene:
    """Mutable state of everything the overlay should draw.

    The executor/planner calls the mutators from any thread; the render
    loop snapshots under `lock`. Time source is injectable for tests.
    """

    cursor_x: int = 0
    cursor_y: int = 0
    cursor_visible: bool = False
    ripples: list[Ripple] = field(default_factory=list)
    circles: list[TeachingCircle] = field(default_factory=list)
    caption: Caption | None = None
    preview: PreviewBubble | None = None

    def __post_init__(self) -> None:
        import threading

        self.lock = threading.Lock()
        self._clock = time.monotonic

    # -- mutators (thread-safe) -------------------------------------------

    def show_cursor_at(self, x: int, y: int) -> None:
        with self.lock:
            self.cursor_x, self.cursor_y = int(x), int(y)
            self.cursor_visible = True

    def hide_cursor(self) -> None:
        with self.lock:
            self.cursor_visible = False

    def add_ripple(self, x: int, y: int, *, duration: float = 0.6,
                   max_radius: float = 48.0) -> Ripple:
        ripple = Ripple(int(x), int(y), self._clock(), duration, max_radius)
        with self.lock:
            self.ripples.append(ripple)
        return ripple

    def teach(self, x: int, y: int, radius: float, label: str = "",
              *, duration: float | None = None) -> TeachingCircle:
        circle = TeachingCircle(int(x), int(y), float(radius), label,
                                self._clock(), duration)
        with self.lock:
            self.circles.append(circle)
        return circle

    def clear_teaching(self) -> None:
        with self.lock:
            self.circles.clear()

    def set_caption(self, text: str, *, ttl: float | None = None) -> Caption:
        caption = Caption(text, self._clock(), ttl)
        with self.lock:
            self.caption = caption
        return caption

    def clear_caption(self) -> None:
        with self.lock:
            self.caption = None

    def set_preview(self, text: str, seconds: float, *,
                    x: int | None = None, y: int | None = None) -> PreviewBubble:
        if seconds <= 0:
            raise ValueError("preview seconds must be positive")
        bubble = PreviewBubble(text, float(seconds), self._clock(), x, y)
        with self.lock:
            self.preview = bubble
        return bubble

    def clear_preview(self) -> None:
        with self.lock:
            self.preview = None

    # -- render-side -------------------------------------------------------

    def prune(self, now: float | None = None) -> None:
        """Drop expired animations. Called by the render loop each frame."""
        now = self._clock() if now is None else now
        with self.lock:
            self.ripples = [r for r in self.ripples if not r.expired(now)]
            self.circles = [c for c in self.circles if not c.expired(now)]
            if self.caption is not None and self.caption.expired(now):
                self.caption = None
            if self.preview is not None and self.preview.expired(now):
                self.preview = None

    def snapshot(self, now: float | None = None) -> "OverlayScene":
        """Copy of current state for rendering outside the lock."""
        now = self._clock() if now is None else now
        with self.lock:
            snap = OverlayScene(
                cursor_x=self.cursor_x,
                cursor_y=self.cursor_y,
                cursor_visible=self.cursor_visible,
                ripples=list(self.ripples),
                circles=list(self.circles),
                caption=self.caption,
                preview=self.preview,
            )
        snap._clock = lambda: now
        return snap

    def is_empty(self) -> bool:
        with self.lock:
            return (not self.cursor_visible and not self.ripples
                    and not self.circles and self.caption is None
                    and self.preview is None)