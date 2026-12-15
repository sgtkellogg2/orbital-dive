"""Small-VLM screen summarizer.

Never feed 4K to a 2B model: the scene-understanding pass gets a
downscaled frame (1080p or 720p). Output is compact text — a short scene
description plus delta events — so only text crosses the network to the
planner. The planner never sees a pixel.

Gating (the T-1545 rule): the cheap pixel diff runs on every captured
frame; this module only calls the VLM when the diff says something
changed, or right before a decision (``force=True``), and never faster
than ``VisionConfig.max_hz``. A stable screen reuses the last summary
instead of re-querying.

Transport: OpenAI-compatible chat/completions over httpx against the
local vision endpoint (same lab server as the planner, different model).
Frames are encoded as PNG data URLs in an ``image_url`` content part —
in memory only, nothing is written to disk (zero retention).
"""

from __future__ import annotations

import base64
import logging
import threading
import time
from typing import Any

import cv2
import httpx
import numpy as np

from ..capture.desktop import Frame
from ..config import CaptureConfig, VisionConfig

logger = logging.getLogger(__name__)

SUMMARY_SYSTEM_PROMPT = (
    "You are the perception stage of a local computer-use agent. You see one "
    "downscaled screenshot of the user's desktop. Describe the screen for a "
    "text-only planner: the active app/window, visible dialogs or popups, "
    "focused controls, and anything that just changed. Be concise: at most "
    "three short sentences, plain text, no markdown. Name buttons and fields "
    "by their visible labels. Do not invent content you cannot see."
)


class VisionError(RuntimeError):
    """The VLM call failed after retries (or returned unusable output)."""


def frame_to_png_data_url(frame: Frame) -> str:
    """Encode a BGRA Frame as an in-memory PNG data URL (no disk I/O)."""
    bgr = frame.as_array()[:, :, :3]
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise VisionError("PNG encoding of frame failed")
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def downscale_frame(frame: Frame, max_size: tuple[int, int]) -> Frame:
    """Fit inside ``max_size`` preserving aspect ratio; never upscale.

    Same policy as FrameBuffer's downscaled tier: the VLM feed size comes
    from CaptureConfig.downscaled_size (1080p or 720p per config.py).
    """
    max_w, max_h = max_size
    scale = min(max_w / frame.width, max_h / frame.height, 1.0)
    if scale >= 1.0:
        return frame
    w = max(1, round(frame.width * scale))
    h = max(1, round(frame.height * scale))
    arr = cv2.resize(frame.as_array(), (w, h), interpolation=cv2.INTER_AREA)
    return Frame(width=w, height=h, timestamp=frame.timestamp,
                 pixels=np.ascontiguousarray(arr).tobytes())


class ScreenSummarizer:
    """Delta-gated small-VLM summarizer producing planner-context text.

    ``summarize(frame)`` is the gated path: it queries the VLM only when
    the frame changed (pass the DiffDetector's ScreenDelta, or let the
    built-in fingerprint check notice the change) and the max_hz budget
    allows it; otherwise it returns the cached summary without any
    network call. ``summarize(frame, force=True)`` is the pre-decision
    path: always fresh, still rate-limited by max_hz.
    """

    def __init__(self, cfg: VisionConfig, *,
                 feed_size: tuple[int, int] | None = None,
                 client: httpx.Client | None = None,
                 clock=time.monotonic):
        self.cfg = cfg
        if cfg.max_hz <= 0:
            raise ValueError("vision max_hz must be positive")
        self.feed_size = feed_size or CaptureConfig().downscaled_size
        self._client = client or httpx.Client(base_url=cfg.endpoint, timeout=cfg.timeout)
        self._clock = clock
        self._lock = threading.Lock()
        self._last_call = float("-inf")   # clock time of the last VLM request
        self._last_summary = ""
        self._last_fingerprint: bytes | None = None
        self.calls_made = 0

    # -- lifecycle ---------------------------------------------------------

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "ScreenSummarizer":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    # -- gating ------------------------------------------------------------

    @staticmethod
    def _fingerprint(frame: Frame) -> bytes:
        """Cheap change check when no ScreenDelta is supplied: a tiny
        grayscale grid hash. Not the per-frame diff (that stays in
        capture/delta.py); just enough to skip identical frames."""
        grid = cv2.resize(frame.as_array()[:, :, :3], (32, 18),
                          interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(grid, cv2.COLOR_BGR2GRAY).tobytes()

    def _budget_allows(self) -> bool:
        return self._clock() - self._last_call >= 1.0 / self.cfg.max_hz

    # -- transport ---------------------------------------------------------

    def _payload(self, image_url: str, prompt: str) -> dict[str, Any]:
        return {
            "model": self.cfg.model,
            "messages": [
                {"role": "system", "content": SUMMARY_SYSTEM_PROMPT},
                {"role": "user", "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": image_url}},
                ]},
            ],
            "stream": False,
            "max_tokens": self.cfg.max_tokens,
            "temperature": self.cfg.temperature,
        }

    def _request_text(self, payload: dict[str, Any]) -> str:
        """POST a completion, retrying transient failures (planner-style)."""
        last_exc: Exception | None = None
        for attempt in range(self.cfg.max_retries + 1):
            try:
                resp = self._client.post("/chat/completions", json=payload)
                if resp.status_code >= 500 or resp.status_code == 429:
                    raise httpx.HTTPStatusError(
                        f"server returned {resp.status_code}",
                        request=resp.request, response=resp,
                    )
                resp.raise_for_status()
                data = resp.json()
                try:
                    return (data["choices"][0]["message"]["content"] or "").strip()
                except (KeyError, IndexError, TypeError) as exc:
                    raise VisionError(f"unexpected completion shape: {data!r}") from exc
            except (httpx.TimeoutException, httpx.TransportError, httpx.HTTPStatusError) as exc:
                status = getattr(getattr(exc, "response", None), "status_code", None)
                if status is not None and status < 500 and status != 429:
                    raise VisionError(f"vision request rejected ({status}): {exc}") from exc
                last_exc = exc
                if attempt < self.cfg.max_retries:
                    logger.warning("vision request failed (%s), retry %d/%d",
                                   exc, attempt + 1, self.cfg.max_retries)
                    time.sleep(min(self.cfg.retry_backoff * (2 ** attempt), 8.0))
        raise VisionError(
            f"vision endpoint unreachable after {self.cfg.max_retries + 1} attempts: {last_exc}"
        ) from last_exc

    def query(self, frame: Frame, prompt: str = "Summarize the current screen.") -> str:
        """One ungated VLM call on a downscaled frame (crop reader uses this).

        Enforces the feed-size guard and counts against the max_hz budget,
        but does not consult the change gate — callers decide when to ask.
        """
        small = downscale_frame(frame, self.feed_size)
        with self._lock:
            self._last_call = self._clock()
        text = self._request_text(self._payload(frame_to_png_data_url(small), prompt))
        with self._lock:
            self.calls_made += 1
        return text

    # -- public API ----------------------------------------------------------

    def summarize(self, frame: Frame, *, delta=None, force: bool = False) -> str:
        """Gated summary for the planner context.

        * ``delta``: the DiffDetector's ScreenDelta for this frame (None =
          stable). When provided it is the change signal; otherwise a
          cheap fingerprint comparison stands in.
        * ``force``: pre-decision refresh — query even on a stable screen.
        * max_hz budget: when exhausted, return the cached summary rather
          than queueing inference (the loop must never block on the VLM).

        Returns compact text; on a gated-off call it is the previous
        summary (empty string before the first successful call).
        """
        with self._lock:
            if not force:
                if delta is None:
                    changed = self._fingerprint(frame) != self._last_fingerprint
                else:
                    changed = True
                if not changed:
                    return self._last_summary
            if not self._budget_allows():
                return self._last_summary
            self._last_call = self._clock()

        prompt = "Summarize the current screen."
        if delta is not None:
            prompt = f"{delta.describe()}\nSummarize the current screen, focusing on what changed."
        try:
            text = self.query(frame, prompt)
        except VisionError:
            logger.warning("screen summary failed; keeping previous summary",
                           exc_info=True)
            return self._last_summary
        with self._lock:
            self._last_summary = text
            self._last_fingerprint = self._fingerprint(frame)
        return text

    @property
    def last_summary(self) -> str:
        with self._lock:
            return self._last_summary

    def health(self) -> bool:
        """True when the configured endpoint answers /models (smoke check)."""
        try:
            return self._client.get("/models").status_code == 200
        except httpx.HTTPError:
            return False
