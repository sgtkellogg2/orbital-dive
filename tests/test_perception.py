"""Perception tests: VLM transport via httpx MockTransport, gating logic,
native crops, and the OCR path with pytesseract mocked. No network, no
Windows APIs, no tesseract binary needed — runs on any platform.
"""

import base64
import json

import httpx
import numpy as np
import pytest

from orbital_dive.capture import Frame, FrameBuffer, ScreenDelta
from orbital_dive.config import CaptureConfig, OcrConfig, VisionConfig
from orbital_dive.perception import (
    CropError,
    CropReader,
    CropRequest,
    ScreenSummarizer,
    VisionError,
)
from orbital_dive.perception.crop import crop_frame, frame_to_pil, resolve_tesseract_cmd
from orbital_dive.perception.summarizer import downscale_frame, frame_to_png_data_url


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


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def completion(content: str) -> dict:
    return {"choices": [{"message": {"role": "assistant", "content": content},
                         "finish_reason": "stop"}]}


def make_summarizer(handler, *, clock=None, feed_size=None, **cfg_kwargs) -> ScreenSummarizer:
    cfg = VisionConfig(endpoint="http://vision.test/v1", retry_backoff=0.0, **cfg_kwargs)
    client = httpx.Client(base_url=cfg.endpoint,
                          transport=httpx.MockTransport(handler), timeout=cfg.timeout)
    return ScreenSummarizer(cfg, feed_size=feed_size, client=client, clock=clock or FakeClock())


# -- encoding / downscale guard ------------------------------------------------


def test_png_data_url_roundtrip():
    f = make_frame(8, 6, value=123)
    url = frame_to_png_data_url(f)
    assert url.startswith("data:image/png;base64,")
    raw = base64.b64decode(url.split(",", 1)[1])
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"


def test_downscale_guard_fits_and_never_upscales():
    big = make_frame(3840, 2160)
    small = downscale_frame(big, (1920, 1080))
    assert (small.width, small.height) == (1920, 1080)
    assert small.timestamp == big.timestamp
    tiny = make_frame(800, 600)
    assert downscale_frame(tiny, (1920, 1080)) is tiny   # shared, no resize
    square = downscale_frame(make_frame(2000, 2000), (1920, 1080))
    assert (square.width, square.height) == (1080, 1080)


def test_summarize_sends_downscaled_image_not_native():
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json=completion("editor open"))

    s = make_summarizer(handler, feed_size=(32, 24))
    out = s.summarize(make_frame(640, 480), force=True)
    assert out == "editor open"
    body = seen["body"]
    assert body["model"] == "2b-vision"
    assert body["stream"] is False
    parts = body["messages"][1]["content"]
    image_part = next(p for p in parts if p["type"] == "image_url")
    raw = base64.b64decode(image_part["image_url"]["url"].split(",", 1)[1])
    import cv2
    decoded = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    assert decoded.shape[:2] == (24, 32)          # downscaled, not 640x480
    assert body["messages"][0]["role"] == "system"


# -- gating ---------------------------------------------------------------------


def test_stable_frame_reuses_summary_without_call():
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        return httpx.Response(200, json=completion("scene A"))

    clock = FakeClock()
    s = make_summarizer(handler, clock=clock)
    f = make_frame(value=40)
    assert s.summarize(f) == "scene A"            # first frame: fingerprint change
    clock.now += 10.0
    for _ in range(5):
        assert s.summarize(f) == "scene A"        # stable: cached, no network
    assert calls["n"] == 1


def test_delta_opens_gate_and_is_in_prompt():
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json=completion("dialog appeared"))

    clock = FakeClock()
    s = make_summarizer(handler, clock=clock)
    f = make_frame(value=40)
    s.summarize(f)                                # baseline
    clock.now += 10.0
    delta = ScreenDelta(kind="dialog", region=(10, 8, 20, 12),
                        changed_fraction=0.08, timestamp=clock.now)
    assert s.summarize(f, delta=delta) == "dialog appeared"
    prompt = next(p["text"] for p in seen["body"]["messages"][1]["content"]
                  if p["type"] == "text")
    assert "[screen-delta]" in prompt and "dialog" in prompt
    assert s.calls_made == 2


def test_force_refreshes_on_stable_screen():
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        return httpx.Response(200, json=completion(f"summary {calls['n']}"))

    clock = FakeClock()
    s = make_summarizer(handler, clock=clock)
    f = make_frame()
    assert s.summarize(f) == "summary 1"
    clock.now += 10.0
    assert s.summarize(f, force=True) == "summary 2"   # pre-decision refresh
    assert calls["n"] == 2


def test_max_hz_budget_returns_cache_instead_of_calling():
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        return httpx.Response(200, json=completion(f"s{calls['n']}"))

    clock = FakeClock()
    s = make_summarizer(handler, clock=clock, max_hz=2.0)
    f = make_frame()
    assert s.summarize(f, force=True) == "s1"
    clock.now += 0.1                              # < 0.5 s budget window
    assert s.summarize(f, force=True) == "s1"     # budget exhausted: cache
    assert calls["n"] == 1
    clock.now += 0.5
    assert s.summarize(f, force=True) == "s2"     # budget refilled
    assert calls["n"] == 2


def test_change_detected_by_fingerprint_without_delta():
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        return httpx.Response(200, json=completion(f"s{calls['n']}"))

    clock = FakeClock()
    s = make_summarizer(handler, clock=clock)
    base = make_frame(320, 240)
    s.summarize(base)
    clock.now += 10.0
    changed = paint(base, 100, 80, 120, 80)
    assert s.summarize(changed) == "s2"
    assert calls["n"] == 2


def test_vlm_failure_keeps_previous_summary():
    state = {"fail": False}

    def handler(request):
        if state["fail"]:
            return httpx.Response(500, text="down")
        return httpx.Response(200, json=completion("good scene"))

    clock = FakeClock()
    s = make_summarizer(handler, clock=clock, max_retries=0)
    f = make_frame()
    assert s.summarize(f) == "good scene"
    state["fail"] = True
    clock.now += 10.0
    assert s.summarize(f, force=True) == "good scene"   # degraded, not raised
    assert s.last_summary == "good scene"


def test_max_hz_validation():
    with pytest.raises(ValueError):
        ScreenSummarizer(VisionConfig(max_hz=0.0))


# -- transport errors -------------------------------------------------------------


def test_query_retries_5xx_then_succeeds():
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        if calls["n"] < 2:
            return httpx.Response(503, text="busy")
        return httpx.Response(200, json=completion("ok"))

    s = make_summarizer(handler, max_retries=1)
    assert s.query(make_frame()) == "ok"
    assert calls["n"] == 2


def test_query_no_retry_on_4xx():
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        return httpx.Response(400, text="bad model")

    s = make_summarizer(handler, max_retries=2)
    with pytest.raises(VisionError, match="rejected"):
        s.query(make_frame())
    assert calls["n"] == 1


def test_query_gives_up_after_retries():
    def handler(request):
        return httpx.Response(500, text="down")

    s = make_summarizer(handler, max_retries=1)
    with pytest.raises(VisionError, match="unreachable"):
        s.query(make_frame())


def test_query_bad_shape_raises():
    def handler(request):
        return httpx.Response(200, json={"unexpected": True})

    s = make_summarizer(handler)
    with pytest.raises(VisionError, match="unexpected completion shape"):
        s.query(make_frame())


def test_health_check():
    def handler(request):
        assert request.url.path == "/v1/models"
        return httpx.Response(200, json={"data": [{"id": "2b-vision"}]})

    assert make_summarizer(handler).health() is True


def test_context_manager_closes_client():
    def handler(request):
        return httpx.Response(200, json=completion("ok"))

    with make_summarizer(handler) as s:
        assert s.query(make_frame()) == "ok"
    assert s._client.is_closed


# -- crops ---------------------------------------------------------------------


def test_crop_frame_clamps_and_rejects():
    f = paint(make_frame(64, 48), 10, 8, 12, 6, value=200)
    crop = crop_frame(f, (10, 8, 12, 6))
    assert (crop.width, crop.height) == (12, 6)
    assert crop.as_array()[0, 0, 0] == 200
    clamped = crop_frame(f, (60, 44, 100, 100))
    assert (clamped.width, clamped.height) == (4, 4)
    with pytest.raises(CropError):
        crop_frame(f, (100, 100, 4, 4))


def test_frame_to_pil_is_rgb():
    arr = np.zeros((4, 6, 4), dtype=np.uint8)
    arr[:, :, 0] = 10   # B
    arr[:, :, 1] = 20   # G
    arr[:, :, 2] = 30   # R
    arr[:, :, 3] = 255
    f = Frame(width=6, height=4, timestamp=0.0, pixels=arr.tobytes())
    img = frame_to_pil(f)
    assert img.mode == "RGB" and img.size == (6, 4)
    assert img.getpixel((0, 0)) == (30, 20, 10)


def test_reader_ocr_path_uses_mocked_tesseract(monkeypatch):
    import pytesseract

    seen = {}

    def fake_ocr(image, lang=None, config=None):
        seen["size"] = image.size
        seen["lang"] = lang
        seen["config"] = config
        return "  Save Cancel  \n"

    monkeypatch.setattr(pytesseract, "image_to_string", fake_ocr)
    monkeypatch.setattr(pytesseract.pytesseract, "tesseract_cmd", "tesseract")
    reader = CropReader(ocr_cfg=OcrConfig(tesseract_cmd="tesseract"))
    f = make_frame(64, 48)
    assert reader.read(f, CropRequest(region=(10, 8, 20, 12))) == "Save Cancel"
    assert seen["size"] == (53, 32)               # tiny crop upscaled to min height, aspect kept
    assert seen["lang"] == "eng"
    assert seen["config"] == "--psm 6"


def test_reader_ocr_from_buffer_latest(monkeypatch):
    import pytesseract

    monkeypatch.setattr(pytesseract, "image_to_string", lambda *a, **k: "buffer text")
    buf = FrameBuffer(CaptureConfig(fps=5.0))
    buf.push(make_frame(64, 48, timestamp=1.0))
    reader = CropReader(buf, ocr_cfg=OcrConfig(tesseract_cmd="tesseract"))
    assert reader.read(None, CropRequest(region=(0, 0, 64, 48))) == "buffer text"


def test_reader_question_path_queries_vlm_on_crop():
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json=completion("The button says Save"))

    s = make_summarizer(handler)
    reader = CropReader(summarizer=s)
    f = make_frame(640, 480)
    out = reader.read(f, CropRequest(region=(100, 80, 40, 20),
                                     question="What does the button say?"))
    assert out == "The button says Save"
    parts = seen["body"]["messages"][1]["content"]
    assert next(p["text"] for p in parts if p["type"] == "text") == "What does the button say?"
    raw = base64.b64decode(next(p for p in parts if p["type"] == "image_url")
                           ["image_url"]["url"].split(",", 1)[1])
    import cv2
    decoded = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    assert decoded.shape[:2] == (20, 40)          # the crop alone, native size


def test_reader_question_falls_back_to_ocr_on_vlm_failure(monkeypatch):
    import pytesseract

    monkeypatch.setattr(pytesseract, "image_to_string", lambda *a, **k: "OCR fallback")

    def handler(request):
        return httpx.Response(500, text="down")

    s = make_summarizer(handler, max_retries=0)
    reader = CropReader(summarizer=s, ocr_cfg=OcrConfig(tesseract_cmd="tesseract"))
    out = reader.read(make_frame(), CropRequest(region=(0, 0, 32, 32), question="read it"))
    assert out == "OCR fallback"


def test_reader_error_surfaces():
    reader = CropReader()
    with pytest.raises(CropError, match="no native frame"):
        reader.read(None, CropRequest(region=(0, 0, 4, 4)))
    buf = FrameBuffer()
    reader2 = CropReader(buf)
    with pytest.raises(CropError, match="no frame captured"):
        reader2.read(None, CropRequest(region=(0, 0, 4, 4)))
    with pytest.raises(CropError, match="outside"):
        reader2.read(make_frame(64, 48), CropRequest(region=(100, 100, 4, 4)))
    s = make_summarizer(lambda r: httpx.Response(200, json=completion("x")))
    reader3 = CropReader()                        # no summarizer wired
    with pytest.raises(CropError, match="ScreenSummarizer"):
        reader3.read(make_frame(), CropRequest(region=(0, 0, 8, 8), question="q"))


def test_resolve_tesseract_cmd_prefers_config(monkeypatch):
    assert resolve_tesseract_cmd(OcrConfig(tesseract_cmd="/custom/tesseract")) == "/custom/tesseract"
    monkeypatch.setattr("orbital_dive.perception.crop.shutil.which", lambda _: None)
    monkeypatch.setattr("orbital_dive.perception.crop._WINDOWS_TESSERACT",
                        type("P", (), {"is_file": lambda self: False})())
    with pytest.raises(CropError, match="not found"):
        resolve_tesseract_cmd(OcrConfig())


def test_reader_ocr_missing_engine_raises(monkeypatch):
    import pytesseract

    def boom(*a, **k):
        raise pytesseract.TesseractNotFoundError()

    monkeypatch.setattr(pytesseract, "image_to_string", boom)
    reader = CropReader(ocr_cfg=OcrConfig(tesseract_cmd="tesseract"))
    with pytest.raises(CropError, match="not runnable"):
        reader.read(make_frame(), CropRequest(region=(0, 0, 32, 32)))
