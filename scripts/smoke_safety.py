"""Manual smoke test for the Phase 5 safety layer on Windows (real runtime).

Run on the Cockpit PC, NOT inside WSL:

    python scripts/smoke_safety.py

Demonstrates, in order, with the overlay visible:

  1. A reversible step runs immediately (caption only).
  2. An irreversible step shows a preview bubble with a 3s countdown.
     TYPE OR MOVE THE MOUSE during the countdown: the action must cancel.
     Stay idle: it proceeds after the countdown.
  3. A low-confidence step (payment) queues for human confirmation; the
     script auto-approves it after 5s so the demo keeps moving.
  4. Kill hotkey: press Ctrl+Alt+K at any time — the loop must stop
     mid-action and the script exits cleanly.

No input is injected into your apps: agent steps are simulated, so the
demo is safe to run with real work open. The input hook only OBSERVES
your keyboard/mouse (and ignores the agent's own injected input).

Exit code 0 = the flow ran (or was killed) without exceptions.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from orbital_dive.config import SafetyConfig
from orbital_dive.executor.reflex import Subgoal
from orbital_dive.overlay.layer import OverlayLayer
from orbital_dive.safety.gate import DangerousActionGate, gated_micro_steps
from orbital_dive.safety.input_priority import InputPriorityHook


def fake_step(seconds: float = 0.4):
    """Simulated agent work: just waits, injects nothing."""
    def run(subgoal: Subgoal) -> bool:
        time.sleep(seconds)
        return True
    return run


def main() -> int:
    if sys.platform != "win32":
        print("This smoke test must run on Windows (low-level input hooks).")
        return 1

    overlay = OverlayLayer()
    hook = InputPriorityHook(idle_seconds=SafetyConfig().user_idle_seconds)
    gate = DangerousActionGate(overlay=overlay, hook=hook)
    try:
        overlay.start()
        hook.install()
        print("Safety layer live. Kill hotkey: Ctrl+Alt+K (works any time).")

        # 1. reversible step: no preview, runs at once
        overlay.caption("1/4 Reversible step: clicking Save...")
        outcome = gate.run(Subgoal("click", "Save button"), fake_step())
        print(f"1/4 reversible: executed={outcome.executed}")
        if hook.killed:
            return 0

        # 2. irreversible step: preview bubble + cancellable pause
        overlay.caption("2/4 Preview: type or move the mouse to CANCEL, "
                        "or stay idle to let it run.")
        time.sleep(1.0)  # let the human read the instruction
        outcome = gate.run(Subgoal("overwrite", "demo-notes.txt"), fake_step())
        if outcome.cancelled:
            print("2/4 preview: CANCELLED by your input (correct!)")
        elif outcome.killed:
            print("2/4 preview: killed by hotkey")
            return 0
        else:
            print("2/4 preview: elapsed, action ran (you stayed idle)")
        if hook.killed:
            return 0
        time.sleep(2.0)  # let activity idle out before the next phase

        # 3. low-confidence step: queues for confirmation, auto-approve
        overlay.caption("3/4 Risky payment queued for confirmation "
                        "(auto-approving in 5s)...")
        import threading

        result = []
        worker = threading.Thread(
            target=lambda: result.append(
                gate.run(Subgoal("pay", "invoice $500 wire transfer"), fake_step())),
            daemon=True)
        worker.start()
        for _ in range(100):
            if gate.pending_confirmations() or hook.killed:
                break
            time.sleep(0.05)
        if hook.killed:
            print("3/4 confirmation: killed by hotkey while queued")
            return 0
        print(f"3/4 queued: {[str(s) for s in gate.pending_confirmations()]}")
        time.sleep(5.0)
        gate.approve_next()
        worker.join(timeout=10)
        print(f"3/4 confirmation: executed={result[0].executed}")
        if hook.killed:
            return 0

        # 4. kill hotkey mid-action
        overlay.caption("4/4 Long action running - press Ctrl+Alt+K to KILL it.")
        steps = [f"slice-{i}" for i in range(100)]

        def run_one(step):
            time.sleep(0.1)
            return True

        ok = gated_micro_steps(hook, steps, run_one)
        if hook.killed:
            print("4/4 kill hotkey stopped the loop mid-action (correct!)")
        else:
            print(f"4/4 loop finished without kill (ok={ok}); "
                  "press Ctrl+Alt+K sooner next run to test the kill.")
        return 0
    except Exception as exc:
        print(f"SMOKE FAILED: {exc!r}")
        return 1
    finally:
        hook.uninstall()
        overlay.stop()
        print("Safety layer stopped cleanly.")


if __name__ == "__main__":
    raise SystemExit(main())
