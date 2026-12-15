"""Perception input: desktop capture, frame buffer, delta events.

Phase 2 pipeline wiring: DesktopCapture -> FrameBuffer + DiffDetector ->
DeltaContext (text events for the planner). The diff runs on every
delivered frame; the VLM is gated downstream on change or pre-decision.
"""

from .buffer import FrameBuffer
from .delta import DeltaContext, DiffDetector, ScreenDelta
from .desktop import DesktopCapture, Frame

__all__ = ["DesktopCapture", "Frame", "FrameBuffer", "DiffDetector",
           "ScreenDelta", "DeltaContext"]
