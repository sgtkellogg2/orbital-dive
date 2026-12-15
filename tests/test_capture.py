"""Capture stage tests: pure Python + numpy/cv2, run on any platform.

Covers the rolling frame buffer (two tiers, bounding, crops), the
pixel-diff gate and event classification, the planner-facing text
context, and the DesktopCapture API surface without starting WGC.
"""

import sys
import threading

import numpy as np
import pytest

from orbital_dive.capture import (
    DeltaContext,
    DesktopCapture,
    DiffDetector,
    Frame,
    FrameBuffer,
    ScreenDelta,
)
from orbital_dive.config import CaptureConfig


def make_frame(width=64, height=48, value=0, timestamp=0.0) -> Frame:
    arr = np.full((height, width, 4), value, dtype=np.uint8)
    arr[:, :, 3] = 255
    return Frame(width=width, height=height, timestamp=timestamp,
                 pixels=arr.tobytes())


def paint(frame: Frame, x, y, w, h, value=255) -> Frame:
    arr = frame.as_array().copy()
    arr[y:y + h, x:x + w, :3] = value
    return Frame(width=frame.width, height=frame.height,
                 timestamp=frame.timestamp, pixels=arr.tobytes())


# -- Frame --------------------------------------------------------------------


def test_frame_as_array_roundtrip():
    f = make_frame(8, 6, value=123)
    arr = f.as_array()
    assert arr.shape == (6, 8, 4)
    assert arr.dtype == np.uint8
    assert arr[0, 0, 0] == 123 and arr[0, 0, 3] == 255
    assert arr.tobytes() == f.pixels


# -- FrameBuffer ---------------------------------------------------------------


def test_buffer_latest_and_bounding():
    buf = FrameBuffer(CaptureConfig(fps=5.0, native_seconds_kept=2.0))
    assert buf.latest() is None and len(buf) == 0
    for i in range(20):
        buf.push(make_frame(timestamp=float(i)))
    assert len(buf) == 10                      # 2 s * 5 fps
    assert buf.latest().timestamp == 19.0
    frames = buf.native_frames()
    assert [f.timestamp for f in frames] == list(range(10, 20))


def test_buffer_downscaled_tier_fits_config_size():
    cfg = CaptureConfig(fps=5.0, downscaled_size=(32, 24))
    buf = FrameBuffer(cfg)
    buf.push(make_frame(640, 480, timestamp=1.0))
    small = buf.latest_downscaled()
    assert (small.width, small.height) == (32, 24)   # aspect preserved
    assert small.timestamp == 1.0
    assert buf.latest().width == 640                 # native untouched


def test_buffer_downscale_no_upscale_and_aspect():
    cfg = CaptureConfig(downscaled_size=(1920, 1080))
    buf = FrameBuffer(cfg)
    buf.push(make_frame(800, 600))                   # smaller than feed size
    assert buf.latest_downscaled() is buf.latest()   # shared, no resize
    buf.push(make_frame(3840, 2160))                 # 4K -> 1080p
    small = buf.latest_downscaled()
    assert (small.width, small.height) == (1920, 1080)
    buf.push(make_frame(2000, 2000))                 # square -> height-bound
    small = buf.latest_downscaled()
    assert (small.width, small.height) == (1080, 1080)


def test_buffer_downscaled_history_is_longer_than_native():
    cfg = CaptureConfig(fps=5.0, native_seconds_kept=1.0)
    buf = FrameBuffer(cfg, downscaled_seconds=4.0)
    for i in range(30):
        buf.push(make_frame(timestamp=float(i)))
    assert len(buf.native_frames()) == 5
    assert len(buf.downscaled_frames()) == 20


def test_buffer_crop_from_latest_and_explicit_frame():
    buf = FrameBuffer()
    base = paint(make_frame(64, 48), 10, 8, 12, 6, value=200)
    buf.push(base)
    crop = buf.crop((10, 8, 12, 6))
    assert (crop.width, crop.height) == (12, 6)
    assert crop.as_array()[0, 0, 0] == 200
    other = make_frame(64, 48, value=7)
    crop2 = buf.crop((0, 0, 4, 4), frame=other)
    assert crop2.as_array()[0, 0, 0] == 7


def test_buffer_crop_clamps_and_rejects():
    buf = FrameBuffer()
    with pytest.raises(ValueError):
        buf.crop((0, 0, 4, 4))                       # nothing captured yet
    buf.push(make_frame(64, 48))
    clamped = buf.crop((60, 44, 100, 100))           # overhang clamped
    assert (clamped.width, clamped.height) == (4, 4)
    with pytest.raises(ValueError):
        buf.crop((100, 100, 4, 4))                   # fully outside


def test_buffer_thread_safety_smoke():
    buf = FrameBuffer(CaptureConfig(fps=10.0))
    errors = []

    def writer():
        try:
            for i in range(200):
                buf.push(make_frame(32, 24, value=i % 256, timestamp=float(i)))
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    def reader():
        try:
            for _ in range(200):
                buf.latest()
                buf.latest_downscaled()
                buf.native_frames()
                if buf.latest() is not None:
                    buf.crop((0, 0, 8, 8))
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=writer), threading.Thread(target=reader)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    assert not errors
    assert all(not t.is_alive() for t in threads)


# -- DiffDetector ----------------------------------------------------------------


def test_diff_first_frame_is_loaded():
    det = DiffDetector(threshold=0.02)
    delta = det.update(make_frame().pixels, 64, 48, timestamp=1.0)
    assert delta is not None
    assert delta.kind == "loaded"
    assert delta.changed_fraction == 1.0
    assert delta.region == (0, 0, 64, 48)
    assert delta.timestamp == 1.0


def test_diff_stable_frames_emit_nothing():
    det = DiffDetector(threshold=0.02)
    f = make_frame(value=40)
    det.update(f.pixels, 64, 48)
    for _ in range(5):
        assert det.update(f.pixels, 64, 48) is None


def test_diff_small_noise_below_tolerance_is_stable():
    det = DiffDetector(threshold=0.02, pixel_tolerance=16)
    base = make_frame(64, 48, value=100)
    det.update(base.pixels, 64, 48)
    noisy = paint(base, 0, 0, 64, 48, value=105)     # +5 everywhere: under tolerance
    assert det.update(noisy.pixels, 64, 48) is None


def test_diff_change_above_threshold_emits_with_region():
    det = DiffDetector(threshold=0.02)
    base = make_frame(64, 48)
    det.update(base.pixels, 64, 48)
    changed = paint(base, 0, 0, 16, 12)              # 25% of a corner
    delta = det.update(changed.pixels, 64, 48)
    assert delta is not None
    assert delta.changed_fraction >= 0.02
    x, y, w, h = delta.region
    assert x <= 2 and y <= 2                          # bbox hugs the corner
    assert w >= 12 and h >= 8


def test_diff_full_screen_change_is_loaded():
    det = DiffDetector(threshold=0.02)
    det.update(make_frame(value=0).pixels, 64, 48)
    delta = det.update(make_frame(value=255).pixels, 64, 48)
    assert delta.kind == "loaded"
    assert delta.changed_fraction > 0.9


def test_diff_centered_box_is_dialog():
    det = DiffDetector(threshold=0.02)
    base = make_frame(320, 240)
    det.update(base.pixels, 320, 240)
    dialog = paint(base, 110, 80, 100, 80)            # centered compact box
    delta = det.update(dialog.pixels, 320, 240)
    assert delta is not None
    assert delta.kind == "dialog"
    x, y, w, h = delta.region
    assert 100 <= x <= 120 and 70 <= y <= 90
    assert 90 <= w <= 115 and 70 <= h <= 95


def test_diff_resolution_change_is_loaded():
    det = DiffDetector(threshold=0.02)
    det.update(make_frame(64, 48).pixels, 64, 48)
    delta = det.update(make_frame(128, 96).pixels, 128, 96)
    assert delta.kind == "loaded"
    assert delta.region == (0, 0, 128, 96)


def test_diff_accepts_ndarray_and_update_frame():
    det = DiffDetector()
    f = make_frame()
    assert det.update(f.as_array(), f.width, f.height).kind == "loaded"
    assert det.update_frame(f) is None
    assert det.update_frame(paint(f, 0, 0, 64, 48)).kind == "loaded"


def test_diff_threshold_validation():
    with pytest.raises(ValueError):
        DiffDetector(threshold=0.0)
    with pytest.raises(ValueError):
        DiffDetector(threshold=1.5)


# -- ScreenDelta / DeltaContext ---------------------------------------------------


def test_delta_describe_is_text_only():
    d = ScreenDelta(kind="dialog", region=(100, 80, 200, 120),
                    changed_fraction=0.083, timestamp=5.0)
    text = d.describe()
    assert "dialog" in text and "8.3%" in text and "(100,80)" in text
    assert ScreenDelta(kind="changed").describe().startswith("[screen-delta]")


def test_delta_context_rolling_and_render():
    ctx = DeltaContext(max_events=3)
    ctx.add(None)                                     # stable frames ignored
    assert len(ctx) == 0 and ctx.render() == ""
    for i in range(5):
        ctx.add(ScreenDelta(kind="changed", changed_fraction=0.1,
                            timestamp=float(i)))
    assert len(ctx) == 3                              # bounded
    assert [d.timestamp for d in ctx.events()] == [2.0, 3.0, 4.0]
    assert ctx.render().count("[screen-delta]") == 3
    ctx.clear()
    assert len(ctx) == 0


def test_detector_feeds_context_end_to_end():
    """capture-style wiring: diff on every frame, events into context."""
    det = DiffDetector(threshold=0.02)
    ctx = DeltaContext()
    frames = [make_frame(320, 240, value=0, timestamp=0.0)]
    frames.append(frames[0])                          # stable
    frames.append(paint(frames[0], 110, 80, 100, 80)) # dialog
    frames.append(frames[-1])                         # stable again
    frames.append(make_frame(320, 240, value=255, timestamp=4.0))  # load
    for f in frames:
        ctx.add(det.update_frame(f))
    kinds = [d.kind for d in ctx.events()]
    assert kinds == ["loaded", "dialog", "loaded"]
    assert "dialog" in ctx.render()


# -- DesktopCapture API (no Windows backend) ---------------------------------------


def test_capture_defaults_from_config():
    cap = DesktopCapture()
    assert cap.fps == CaptureConfig().fps
    assert not cap.running
    cap2 = DesktopCapture(fps=8.0)
    assert cap2.fps == 8.0
    with pytest.raises(ValueError):
        DesktopCapture(fps=0.0)


def test_capture_start_requires_windows():
    cap = DesktopCapture()
    if sys.platform == "win32":
        pytest.skip("Windows backend start is covered by the smoke script")
    with pytest.raises(RuntimeError, match="Windows"):
        cap.start()
    cap.stop()                                        # safe when never started
    assert not cap.running


def test_capture_sink_registration():
    cap = DesktopCapture()
    seen = []
    cap.add_sink(seen.append)
    assert cap._sinks == [seen.append]
