"""Small-VLM screen summarizer.

Never feed 4K to a 2B model: the scene-understanding pass gets a
downscaled frame (1080p or 720p). Output is compact text — a short scene
description plus delta events — so only text crosses the network to the
planner. The planner never sees a pixel.
"""

from ..config import VisionConfig


class ScreenSummarizer:
    def __init__(self, cfg: VisionConfig):
        self.cfg = cfg

    def summarize(self, image) -> str:
        raise NotImplementedError("Phase 2: query local 2B VLM on downscaled frame")
