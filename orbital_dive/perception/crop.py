"""Native-resolution crop reading (the crop idea).

When small text matters, do not upscale or re-feed the whole screen:
crop the region of interest at native 4K and OCR or query the vision
model on the crop alone. Full fidelity at a fraction of the token cost.
ROI sources: the diff detector, UIA element bounds, or the user pointing
at the box.
"""

from dataclasses import dataclass


@dataclass
class CropRequest:
    region: tuple[int, int, int, int]  # x, y, w, h in native pixels
    question: str = ""                 # VLM question, or empty for OCR


class CropReader:
    def read(self, native_frame, request: CropRequest) -> str:
        raise NotImplementedError("Phase 2: crop from native buffer -> OCR/VLM")
