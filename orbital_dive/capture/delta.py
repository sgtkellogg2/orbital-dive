"""Cheap pixel-diff gate and screen-delta event emitter.

A cheap diff runs on every captured frame; the vision model is only
invoked when the diff says something changed, or right before the
executor makes a decision. The diff check is also what produces the
screen-delta events (dialog appeared, page loaded, progress finished)
that stream into the planner context — gating and event emission are
the same component.
"""

from dataclasses import dataclass, field


@dataclass
class ScreenDelta:
    kind: str            # "changed" | "stable" | "dialog" | "loaded" ...
    region: tuple[int, int, int, int] | None = None  # bounding box of change
    changed_fraction: float = 0.0


@dataclass
class DiffDetector:
    threshold: float = 0.02
    _last: object = field(default=None, repr=False)

    def update(self, frame_pixels, width: int, height: int) -> ScreenDelta | None:
        """Return a ScreenDelta when the frame changed enough, else None.

        Phase 2: implement with numpy abs-diff + threshold; classify regions
        into named events (dialog appeared, list scrolled, page loaded).
        """
        raise NotImplementedError("Phase 2: numpy pixel-diff + region naming")
