"""Manual smoke test for the Phase 4 overlay on Windows (the real runtime).

Run on the Cockpit PC, NOT inside WSL:

    python scripts/smoke_overlay.py            # ~12s scripted demo
    python scripts/smoke_overlay.py --seconds 30

Shows, in order: the agent cursor moving with click ripples, a teaching
circle with a label, an action caption, and a dangerous-action preview
bubble with countdown. While it runs, verify by hand:

  1. The overlay is visible over other windows but you can still click
     and type THROUGH it into whatever is underneath (click-through).
  2. Focus never jumps to the overlay (keep typing in Notepad; keystrokes
     must keep landing there).
  3. Everything disappears cleanly when the script ends.

Exit code 0 = the layer started, rendered and stopped without exceptions.
Visual checks 1-3 are human observations, not automated assertions.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from orbital_dive.overlay.layer import OverlayLayer


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=12.0,
                        help="total demo duration")
    parser.add_argument("--fps", type=float, default=30.0)
    args = parser.parse_args()

    if sys.platform != "win32":
        print("This smoke test must run on Windows (pywin32 layered window).")
        return 1

    layer = OverlayLayer(fps=args.fps)
    t_end = time.monotonic() + args.seconds
    try:
        layer.start()
        print("Overlay started. Click/type through it; focus must stay put.")

        # 1. cursor sweep with ripples
        layer.caption("Moving to the Save button...")
        for i in range(60):
            x = 300 + i * 8
            y = 300 + int(80 * math.sin(i / 8))
            layer.show_cursor_at(x, y)
            if i % 20 == 19:
                layer.ripple(x, y)
                layer.caption("Clicking Save...")
            time.sleep(0.05)

        # 2. teaching circle
        layer.teach(700, 400, 60.0, "This is the Save button", duration=4.0)
        layer.caption("Teaching: the toolbar holds Save, Undo and Redo.")
        time.sleep(4.0)

        # 3. dangerous-action preview bubble (gate flow)
        layer.preview("Delete Invoice 2847? This cannot be undone.", 3.0,
                      x=700, y=400)
        layer.caption("Waiting for preview window to elapse...")
        time.sleep(3.5)

        # 4. wind down
        layer.clear_caption()
        layer.hide_cursor()
        while time.monotonic() < t_end:
            time.sleep(0.1)
        print("Demo complete; stopping overlay.")
        return 0
    except Exception as exc:
        print(f"FAIL: {exc!r}")
        return 1
    finally:
        layer.stop()


if __name__ == "__main__":
    raise SystemExit(main())