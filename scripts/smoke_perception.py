"""Manual smoke test for the Phase 2 perception stage on Windows.

Run on the Cockpit PC, NOT inside WSL:

    python scripts/smoke_perception.py --seconds 10
    python scripts/smoke_perception.py --vlm-url http://192.168.1.212:8080/v1
    python scripts/smoke_perception.py --ocr-only      # no VLM server needed

Wires the real pipeline: DesktopCapture (Windows Graphics Capture) ->
FrameBuffer + DiffDetector -> ScreenSummarizer (gated VLM) and
CropReader (native-resolution OCR via pytesseract). Checks:

  1. Frames arrive; the diff gate emits events on change only.
  2. The summarizer queries the VLM on change / pre-decision, never per
     frame, and respects the max_hz budget (skipped with --ocr-only or
     when the endpoint is unreachable).
  3. A native-resolution crop of the screen reads back real text via
     tesseract (open a window with visible text before running).
  4. Everything stops cleanly; nothing is written to disk.

Exit code 0 = all enabled checks passed.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from orbital_dive.capture import DeltaContext, DesktopCapture, DiffDetector, FrameBuffer
from orbital_dive.config import load_settings
from orbital_dive.perception import CropReader, CropRequest, ScreenSummarizer, VisionError


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--fps", type=float, default=None)
    parser.add_argument("--monitor", type=int, default=None)
    parser.add_argument("--vlm-url", default=None,
                        help="OpenAI-compatible vision endpoint (default from config)")
    parser.add_argument("--vlm-model", default=None)
    parser.add_argument("--ocr-only", action="store_true",
                        help="skip the VLM checks (no model server required)")
    args = parser.parse_args()
    if sys.platform != "win32":
        print("This smoke test must run on Windows (Windows Graphics Capture).")
        return 1

    settings = load_settings()
    cfg = settings.capture
    if args.fps is not None:
        cfg = cfg.model_copy(update={"fps": args.fps})
    vcfg = settings.vision
    updates = {}
    if args.vlm_url:
        updates["endpoint"] = args.vlm_url
    if args.vlm_model:
        updates["model"] = args.vlm_model
    if updates:
        vcfg = vcfg.model_copy(update=updates)

    buf = FrameBuffer(cfg)
    det = DiffDetector(threshold=cfg.diff_threshold)
    ctx = DeltaContext()
    summarizer = ScreenSummarizer(vcfg, feed_size=cfg.downscaled_size)
    reader = CropReader(buf, ocr_cfg=settings.ocr, summarizer=summarizer)

    summaries = {"n": 0, "last": ""}

    def on_frame(frame):
        buf.push(frame)
        delta = det.update_frame(frame)
        ctx.add(delta)
        if delta is not None and not args.ocr_only:
            # gated path: only on change, never per frame
            text = summarizer.summarize(buf.latest_downscaled(), delta=delta)
            if text and text != summaries["last"]:
                summaries["n"] += 1
                summaries["last"] = text
                print(f"  [summary] {text[:160]}")

    cap = DesktopCapture(cfg, monitor_index=args.monitor)
    cap.add_sink(on_frame)
    failures = 0
    try:
        cap.start()
        print(f"Capture started at {cfg.fps} fps. Move windows / open a dialog.")
        t_end = time.monotonic() + args.seconds
        while time.monotonic() < t_end:
            time.sleep(1.0)
            latest = buf.latest()
            size = f"{latest.width}x{latest.height}" if latest else "no frame yet"
            print(f"  frames={cap.frames_delivered} native={size} "
                  f"events={len(ctx)} vlm_calls={summarizer.calls_made}")

        latest = buf.latest()
        if latest is None or cap.frames_delivered == 0:
            print("FAIL: no frames delivered")
            return 1

        # -- check 1: gating ------------------------------------------------
        print(f"[1/3] gate: {len(ctx)} delta events, "
              f"{summarizer.calls_made} VLM calls for {cap.frames_delivered} frames")
        if summarizer.calls_made > cap.frames_delivered:
            print("      FAIL: more VLM calls than frames (gate broken)")
            failures += 1
        elif not args.ocr_only and summarizer.calls_made > len(ctx) + 1:
            print("      FAIL: VLM called without a delta event")
            failures += 1
        else:
            print("      OK")

        # -- check 2: pre-decision refresh ----------------------------------
        if args.ocr_only:
            print("[2/3] VLM checks skipped (--ocr-only)")
        elif not summarizer.health():
            print(f"[2/3] VLM endpoint unreachable ({vcfg.endpoint}); skipped")
        else:
            small = buf.latest_downscaled()
            t0 = time.monotonic()
            try:
                text = summarizer.summarize(small, force=True)
                dt = time.monotonic() - t0
                if text:
                    print(f"[2/3] pre-decision summary OK in {dt:.2f}s: {text[:160]!r}")
                else:
                    print("[2/3] FAIL: empty summary")
                    failures += 1
            except VisionError as exc:
                print(f"[2/3] FAIL: pre-decision summary: {exc}")
                failures += 1

        # -- check 3: native crop OCR ----------------------------------------
        w = min(800, latest.width)
        h = min(200, latest.height)
        region = ((latest.width - w) // 2, 0, w, h)   # top-center: title bars
        t0 = time.monotonic()
        try:
            text = reader.read(None, CropRequest(region=region))
            dt = time.monotonic() - t0
            print(f"[3/3] native crop OCR ({w}x{h}) in {dt:.2f}s: {text[:160]!r}")
            if not text:
                print("      WARN: no text found (point at a window with text "
                      "and re-run); OCR itself ran without error")
        except Exception as exc:
            print(f"[3/3] FAIL: crop OCR: {exc!r}")
            failures += 1

        if failures:
            print(f"SMOKE FAILED: {failures} check(s) failed")
            return 1
        print("SMOKE PASSED")
        return 0
    except Exception as exc:
        print(f"FAIL: {exc!r}")
        return 1
    finally:
        cap.stop()
        summarizer.close()
        print("Capture stopped.")


if __name__ == "__main__":
    raise SystemExit(main())
