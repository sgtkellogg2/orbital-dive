"""Perception: pixels to text via a small local vision model.

Phase 2 pipeline: DesktopCapture -> FrameBuffer + DiffDetector gate the
VLM; ScreenSummarizer turns downscaled frames into compact planner text
on change or pre-decision; CropReader pulls native-resolution ROIs for
small text (pytesseract OCR fallback, or the VLM on the crop alone).
"""

from .crop import CropError, CropReader, CropRequest
from .summarizer import ScreenSummarizer, VisionError

__all__ = ["ScreenSummarizer", "VisionError",
           "CropReader", "CropRequest", "CropError"]
