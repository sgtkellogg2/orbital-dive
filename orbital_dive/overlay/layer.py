"""Transparent always-on-top fullscreen layer (Phase 4).

Draws: the agent cursor (distinct color/shape, click ripples, teaching
circles), action captions ("Opening Invoice 2847..."), and preview
bubbles for destructive actions. A human watching should always know
what the agent thinks it is doing.
"""


class OverlayLayer:
    def show_cursor_at(self, x: int, y: int) -> None:
        raise NotImplementedError("Phase 4: Direct2D/DirectComposition overlay")

    def caption(self, text: str) -> None:
        raise NotImplementedError("Phase 4")

    def preview(self, text: str, seconds: float) -> None:
        raise NotImplementedError("Phase 4")
