"""Native-resolution crop reading (the crop idea).

When small text matters, do not upscale or re-feed the whole screen:
crop the region of interest at native 4K and OCR or query the vision
model on the crop alone. Full fidelity at a fraction of the token cost.
ROI sources: the diff detector, UIA element bounds, or the user pointing
at the box.

Two paths, chosen by ``CropRequest.question``:
* empty question -> pytesseract OCR, the pixel-path fallback. Local,
  free, no model call; tiny crops are upscaled (never downscaled) so
  small text stays legible to the OCR engine.
* non-empty question -> the small VLM on the crop alone, via the shared
  ScreenSummarizer transport (same endpoint, same max_hz budget).

Crops come from the FrameBuffer's native tier (or an explicit native
Frame); regions are clamped to the frame bounds exactly like
FrameBuffer.crop. Nothing is written to disk — OCR runs on an in-memory
PIL image.
"""

from __future__ import annotations

import logging
import shutil
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from ..capture.buffer import FrameBuffer
from ..capture.desktop import Frame
from ..config import OcrConfig
from .summarizer import ScreenSummarizer, VisionError

logger = logging.getLogger(__name__)

# Default Windows install location (the runtime is the Cockpit PC).
_WINDOWS_TESSERACT = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")


class CropError(RuntimeError):
    """The crop could not be read (bad region, OCR engine missing, ...)."""


@dataclass
class CropRequest:
    region: tuple[int, int, int, int]  # x, y, w, h in native pixels
    question: str = ""                 # VLM question, or empty for OCR


def resolve_tesseract_cmd(cfg: OcrConfig) -> str:
    """Find the tesseract binary: explicit config, PATH, default install."""
    if cfg.tesseract_cmd:
        return cfg.tesseract_cmd
    found = shutil.which("tesseract")
    if found:
        return found
    if _WINDOWS_TESSERACT.is_file():
        return str(_WINDOWS_TESSERACT)
    raise CropError(
        "tesseract binary not found: install Tesseract-OCR (Windows: "
        "https://github.com/UB-Mannheim/tesseract/wiki) or set "
        "OcrConfig.tesseract_cmd"
    )


def crop_frame(frame: Frame, region: tuple[int, int, int, int]) -> Frame:
    """Native-resolution crop with FrameBuffer.crop's clamping semantics."""
    x, y, w, h = region
    x0 = max(0, min(x, frame.width))
    y0 = max(0, min(y, frame.height))
    x1 = max(0, min(x + w, frame.width))
    y1 = max(0, min(y + h, frame.height))
    if x1 <= x0 or y1 <= y0:
        raise CropError(f"crop region {region} outside {frame.width}x{frame.height} frame")
    arr = frame.as_array()[y0:y1, x0:x1]
    return Frame(width=x1 - x0, height=y1 - y0, timestamp=frame.timestamp,
                 pixels=np.ascontiguousarray(arr).tobytes())


def frame_to_pil(frame: Frame) -> Image.Image:
    """BGRA Frame -> RGB PIL image (in memory; alpha dropped)."""
    rgb = cv2.cvtColor(frame.as_array(), cv2.COLOR_BGRA2RGB)
    return Image.fromarray(rgb)


class CropReader:
    """Read a native-resolution ROI: OCR by default, VLM when asked.

    Pass either a FrameBuffer (crops come from its latest native frame)
    or nothing and supply the native Frame per call. ``summarizer`` is
    only needed for the question path; OCR works without any model.
    """

    def __init__(self, buffer: FrameBuffer | None = None, *,
                 ocr_cfg: OcrConfig | None = None,
                 summarizer: ScreenSummarizer | None = None):
        self.buffer = buffer
        self.ocr_cfg = ocr_cfg if ocr_cfg is not None else OcrConfig()
        self.summarizer = summarizer

    # -- OCR path ------------------------------------------------------------

    def _ocr_image(self, image: Image.Image) -> str:
        try:
            import pytesseract
        except ImportError as exc:
            raise CropError("pytesseract is not installed (pip install pytesseract)") from exc
        pytesseract.pytesseract.tesseract_cmd = resolve_tesseract_cmd(self.ocr_cfg)
        # Tiny crops: upscale so glyph height is OCR-legible. Never downscale.
        min_h = self.ocr_cfg.min_upscale_height
        if min_h > 0 and image.height < min_h:
            scale = min_h / image.height
            image = image.resize((max(1, round(image.width * scale)), min_h),
                                 Image.Resampling.LANCZOS)
        try:
            text = pytesseract.image_to_string(
                image, lang=self.ocr_cfg.lang,
                config=f"--psm {self.ocr_cfg.psm}",
            )
        except pytesseract.TesseractNotFoundError as exc:
            raise CropError(f"tesseract binary not runnable: {exc}") from exc
        except pytesseract.TesseractError as exc:
            raise CropError(f"tesseract failed: {exc}") from exc
        return text.strip()

    def ocr(self, frame: Frame, region: tuple[int, int, int, int]) -> str:
        """OCR a native-resolution region; '' when no text is found."""
        return self._ocr_image(frame_to_pil(crop_frame(frame, region)))

    # -- public API ----------------------------------------------------------

    def read(self, native_frame: Frame | None, request: CropRequest) -> str:
        """Crop at native resolution, then OCR (no question) or ask the VLM.

        ``native_frame`` may be None when a FrameBuffer was supplied; the
        latest native frame is used. Raises CropError for bad regions or
        a missing OCR engine; VisionError propagates from the VLM path.
        """
        src = native_frame
        if src is None:
            if self.buffer is None:
                raise CropError("no native frame and no FrameBuffer configured")
            src = self.buffer.latest()
            if src is None:
                raise CropError("no frame captured yet")
        crop = crop_frame(src, request.region)
        if not request.question:
            return self._ocr_image(frame_to_pil(crop))
        if self.summarizer is None:
            raise CropError("question path needs a ScreenSummarizer (VLM transport)")
        try:
            return self.summarizer.query(crop, request.question)
        except VisionError:
            logger.warning("VLM crop read failed; falling back to OCR",
                           exc_info=True)
            return self._ocr_image(frame_to_pil(crop))
