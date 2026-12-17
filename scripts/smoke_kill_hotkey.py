"""Code-level Ctrl+Alt+K kill-hotkey check (T-1560, verifies T-1552).

Platform-free counterpart of smoke_safety.py's two kill scenarios. The
"physical" keypress is fed through InputPriorityHook.note_input() — the
same entry point the Windows WH_KEYBOARD_LL callback feeds
(orbital_dive/safety/input_priority.py) — so no real keyboard and no
OS-level synthetic input are involved, and the hook's injected-input
rejection stays untouched. Runs anywhere, WSL included:

    python scripts/smoke_kill_hotkey.py --kill-at action     # default
    python scripts/smoke_kill_hotkey.py --kill-at preview

Phases (the smoke_safety.py flow):

  1. A reversible step runs immediately.
  2. An irreversible step gets the preview countdown.
     --kill-at preview: Ctrl+Alt+K mid-countdown must cancel via the
     killed path ('2/4 preview: killed by hotkey'), no further phase
     runs, clean exit 0.
  3. A low-confidence payment queues for confirmation; auto-approved.
  4. Long action: the real ClosedLoop (loop/loop.py) runs an 8-step plan
     through the gate. Ctrl+Alt+K lands after the first step: the hook
     latches, on_kill fires loop.emergency_stop('kill hotkey'), the
     current step finishes, no further step or turn runs, the session
     log ends with reason 'kill hotkey', clean exit 0.

Exit code 0 = the kill fired and everything stopped cleanly.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import httpx

from orbital_dive.config import LoopConfig, PlannerConfig, SafetyConfig, Settings
from orbital_dive.executor.reflex import ReflexExecutor, Subgoal
from orbital_dive.loop import ClosedLoop, EmergencyStop, SessionLog, read_session
from orbital_dive.planner.strata_client import StrataPlanner
from orbital_dive.safety.gate import DangerousActionGate
from orbital_dive.safety.input_priority import DEFAULT_KILL_HOTKEY, InputPriorityHook


def press_kill_chord(hook: InputPriorityHook) -> None:
    """Feed the physical Ctrl+Alt+K event sequence through note_input."""
    for vk in DEFAULT_KILL_HOTKEY:
        hook.note_input(vk)


def fake_step(seconds: float = 0.05):
    """Simulated agent work: just waits, injects nothing."""
    def run(subgoal: Subgoal) -> bool:
        time.sleep(seconds)
        return True
    return run


class RecordingUIA:
    """Platform-free backend: records clicks, injects nothing."""

    def __init__(self):
        self.calls = []

    def click(self, target, *, input_layer=None):
        self.calls.append(target)
        return True


def make_planner(steps: list[dict]) -> StrataPlanner:
    """Real StrataPlanner over a scripted in-process transport (no network)."""
    content = json.dumps({"thought": "click every button", "steps": steps})
    payload = {"choices": [{"message": {"role": "assistant", "content": content},
                            "finish_reason": "stop"}]}

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    cfg = PlannerConfig(endpoint="http://strata.test/v1",
                        retry_backoff=0.0, max_retries=0)
    client = httpx.Client(base_url=cfg.endpoint,
                          transport=httpx.MockTransport(handler))
    return StrataPlanner(cfg, client=client)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kill-at", choices=("preview", "action"),
                        default="action",
                        help="fire Ctrl+Alt+K during the phase-2 preview "
                             "countdown or the phase-4 long action")
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")

    cfg = SafetyConfig()
    stop = EmergencyStop()
    hook = InputPriorityHook(idle_seconds=cfg.user_idle_seconds)
    # overlay=None keeps every safety check; the visuals need Windows.
    gate = DangerousActionGate(cfg, hook=hook)
    settings = Settings()
    settings.loop = LoopConfig(reobserve_settle_seconds=0.0)

    with tempfile.TemporaryDirectory(prefix="orbital-dive-kill-") as tmp:
        log = SessionLog(Path(tmp) / "session.jsonl")
        steps = [{"verb": "click", "target": f"button {i}"} for i in range(8)]
        planner = make_planner(steps)
        uia = RecordingUIA()
        executor = ReflexExecutor(uia=uia, gate=gate)
        loop = ClosedLoop(planner, executor, settings=settings,
                          hook=hook, stop=stop, log=log)
        # Production kill wiring (loop/loop.py): the chord fires the same
        # sticky emergency stop the UI button and voice stop keyword use.
        hook._on_kill = lambda: loop.emergency_stop("kill hotkey")

        try:
            print(f"Kill-hotkey code check: scenario={args.kill_at} "
                  "(Ctrl+Alt+K fed via note_input, the physical-event path).")

            # 1. reversible step: no preview, runs at once
            outcome = gate.run(Subgoal("click", "Save button"), fake_step())
            print(f"1/4 reversible: executed={outcome.executed}")
            assert outcome.executed and not hook.killed

            # 2. irreversible step: preview bubble + cancellable pause
            if args.kill_at == "preview":
                killer = threading.Thread(
                    target=lambda: (time.sleep(0.3), press_kill_chord(hook)))
                killer.start()
                outcome = gate.run(Subgoal("overwrite", "demo-notes.txt"),
                                   fake_step())
                killer.join(timeout=5)
                assert outcome.killed and not outcome.executed
                assert outcome.detail == "kill hotkey during preview"
                assert hook.killed and stop.stopped
                assert stop.reason == "kill hotkey"
                print("2/4 preview: killed by hotkey")
                return 0
            outcome = gate.run(Subgoal("overwrite", "demo-notes.txt"), fake_step())
            assert outcome.executed and not hook.killed
            print("2/4 preview: elapsed, action ran")

            # 3. low-confidence step: queues for confirmation, auto-approve
            result = []
            worker = threading.Thread(
                target=lambda: result.append(
                    gate.run(Subgoal("pay", "invoice $500 wire transfer"),
                             fake_step())),
                daemon=True)
            worker.start()
            for _ in range(200):
                if gate.pending_confirmations() or hook.killed:
                    break
                time.sleep(0.01)
            assert gate.pending_confirmations() and not hook.killed
            time.sleep(0.3)
            gate.approve_next()
            worker.join(timeout=10)
            print(f"3/4 confirmation: executed={result[0].executed}")
            assert result[0].executed

            # 4. long action: the closed loop, killed mid-plan
            fired = []

            def kill_after_first(action_result):
                if not fired:
                    fired.append(True)
                    press_kill_chord(hook)

            executor.on_action = kill_after_first
            loop.submit_instruction("click all eight buttons")
            loop.submit_instruction("this must never run")
            results = loop.run()
            assert hook.killed
            assert stop.stopped and stop.reason == "kill hotkey"
            assert len(results) == 1  # second instruction never ran
            turn = results[0]
            assert turn.reason == "killed" and not turn.ok
            assert len(turn.steps) == 1 and turn.steps[0].ok  # current step finished
            assert uia.calls == ["button 0"]  # no further step executed
            log.close()
            records = read_session(log.path)
            events = [r["event"] for r in records]
            assert "emergency_stop" in events and "turn_cancelled" in events
            stop_rec = next(r for r in records if r["event"] == "emergency_stop")
            assert stop_rec["reason"] == "kill hotkey"
            assert records[-1]["event"] == "session_end"
            assert records[-1]["reason"] == "kill hotkey"
            print("4/4 kill hotkey stopped the loop mid-action (correct!)")
            print(f"4/4 evidence: steps run {len(turn.steps)}/8, "
                  f"turn reason={turn.reason!r}, stop reason={stop.reason!r}, "
                  f"session_end reason={records[-1]['reason']!r}")
            return 0
        except Exception as exc:
            print(f"SMOKE FAILED: {exc!r}")
            return 1
        finally:
            hook.uninstall()  # safe when never installed (off Windows)
            planner.close()
            loop.close()
            print("Kill-hotkey check stopped cleanly.")


if __name__ == "__main__":
    raise SystemExit(main())
