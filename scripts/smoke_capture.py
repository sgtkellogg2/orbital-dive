"""Manual smoke test for the Phase 2 capture stage on Windows.

Run on the Cockpit PC, NOT inside WSL:

    python scripts/smoke_capture.py                 # ~10s primary monitor
    python scripts/smoke_capture.py --seconds 20 --fps 5
    python scripts/smoke_capture.py --monitor 1     # second monitor

Wires the real pipeline: DesktopCapture (Windows Graphics Capture) ->
FrameBuffer + DiffDetector -> DeltaContext. While it runs, move windows
around / open a dialog to generate screen-delta events. Checks:

  1. Frames arrive at roughly the configured fps (native resolution).
  2. The buffer keeps bounded native + downscaled tiers; crops work.
  3. The diff emits events on change and stays quiet on a static screen.
  4. Everything stops cleanly; nothing is written to disk.

Exit code 0 = capture started, delivered frames, stopped without errors.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from orbital_dive.capture import DeltaContext, DesktopCapture, DiffDetector, FrameBuffer
from orbital_dive.config import load_settings


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--fps", type=float, default=None,
                        help="override config fps (default 5)")
    parser.add_argument("--monitor", type=int, default=None,
                        help="monitor index (default: primary)")
    args = parser.parse_args()

    if sys.platform != "win32":
        print("This smoke test must run on Windows (Windows Graphics Capture).")
        return 1

    cfg = load_settings().capture
    if args.fps is not None:
        cfg = cfg.model_copy(update={"fps": args.fps})

    buf = FrameBuffer(cfg)
    det = DiffDetector(threshold=cfg.diff_threshold)
    ctx = DeltaContext()

    def on_frame(frame):
        buf.push(frame)
        ctx.add(det.update_frame(frame))

    cap = DesktopCapture(cfg, monitor_index=args.monitor)
    cap.add_sink(on_frame)
    try:
        cap.start()
        print(f"Capture started at {cfg.fps} fps. Move windows / open a dialog.")
        t_end = time.monotonic() + args.seconds
        while time.monotonic() < t_end:
            time.sleep(1.0)
            latest = buf.latest()
            size = f"{latest.width}x{latest.height}" if latest else "no frame yet"
            print(f"  frames={cap.frames_delivered} native={size} "
                  f"buffered={len(buf)} events={len(ctx)}")

        latest = buf.latest()
        if latest is None or cap.frames_delivered == 0:
            print("FAIL: no frames delivered")
            return 1
        small = buf.latest_downscaled()
        print(f"Native frame: {latest.width}x{latest.height}, "
              f"downscaled: {small.width}x{small.height}")
        crop = buf.crop((0, 0, min(400, latest.width), min(300, latest.height)))
        print(f"Crop OK: {crop.width}x{crop.height}")
        expected_min = args.seconds * cfg.fps * 0.5
        if cap.frames_delivered < expected_min:
            print(f"FAIL: only {cap.frames_delivered} frames "
                  f"(expected >= {expected_min:.0f})")
            return 1
        print("Recent screen-delta events:")
        for line in (ctx.render() or "  (screen was static)").splitlines()[-5:]:
            print(" ", line)
        return 0
    except Exception as exc:
        print(f"FAIL: {exc!r}")
        return 1
    finally:
        cap.stop()
        print("Capture stopped.")


if __name__ == "__main__":
    raise SystemExit(main())
