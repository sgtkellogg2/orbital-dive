"""Ctrl+Alt+K kill-hotkey verification at the code level (T-1560, T-1552).

The physical keypress is simulated by feeding InputPriorityHook.note_input()
— the exact entry point the Windows WH_KEYBOARD_LL callback feeds — with
the Ctrl, Alt, K virtual-key codes. No OS-level synthetic input is used and
the hook's injected-input rejection is untouched.

Covers both smoke_safety.py kill scenarios:
  * kill during the phase-2 preview countdown -> killed path, clean cancel;
  * kill during the phase-4 long action -> the closed loop stops mid-action
    (current step finishes, nothing further runs), on_kill fires
    loop.emergency_stop('kill hotkey'), session log reports the kill.

The subprocess tests run scripts/smoke_kill_hotkey.py end to end and assert
the console lines and exit code 0. Everything runs on any platform.
"""

import json
import logging
import subprocess
import sys
from pathlib import Path

import httpx

from orbital_dive.config import LoopConfig, PlannerConfig, SafetyConfig, Settings
from orbital_dive.executor.reflex import ReflexExecutor, Subgoal
from orbital_dive.loop import ClosedLoop, EmergencyStop, SessionLog, read_session
from orbital_dive.planner.strata_client import StrataPlanner
from orbital_dive.safety.gate import DangerousActionGate, gated_micro_steps
from orbital_dive.safety.input_priority import (
    DEFAULT_KILL_HOTKEY,
    VK_CONTROL,
    VK_K,
    VK_MENU,
    InputPriorityHook,
)

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "smoke_kill_hotkey.py"


def press_kill_chord(hook):
    """The physical Ctrl+Alt+K event sequence, via note_input."""
    for vk in (VK_CONTROL, VK_MENU, VK_K):
        hook.note_input(vk)


# -- hook: the chord fires the handler and logs ------------------------------------


def test_kill_chord_via_note_input_logs_and_fires_on_kill(caplog):
    fired = []
    hook = InputPriorityHook(on_kill=lambda: fired.append(True))
    with caplog.at_level(logging.WARNING,
                         logger="orbital_dive.safety.input_priority"):
        hook.note_input(VK_CONTROL)
        hook.note_input(VK_MENU)
        assert not hook.killed  # chord incomplete
        hook.note_input(VK_K)
    assert hook.killed
    assert fired == [True]
    assert "kill hotkey fired" in caplog.text
    # sticky: releases and further input never re-fire the handler
    for vk in DEFAULT_KILL_HOTKEY:
        hook.note_input(vk, key_up=True)
    hook.note_input(VK_K)
    assert hook.killed and fired == [True]


# -- scenario 2: kill during the preview countdown ----------------------------------


class RecordingOverlay:
    """OverlayLayer-compatible stub that records calls."""

    def __init__(self):
        self.events = []

    def preview(self, text, seconds, *, x=None, y=None):
        self.events.append(("preview", text, seconds))

    def clear_preview(self):
        self.events.append(("clear_preview",))

    def caption(self, text, *, ttl=None):
        self.events.append(("caption", text))

    def clear_caption(self):
        self.events.append(("clear_caption",))


def make_gate(t0=1000.0):
    """Gate with fake clock/sleep; returns (gate, now-holder, overlay)."""
    now = [t0]
    overlay = RecordingOverlay()
    cfg = SafetyConfig()
    hook = InputPriorityHook(idle_seconds=cfg.user_idle_seconds,
                             clock=lambda: now[0])

    def fake_sleep(dt):
        now[0] += dt

    gate = DangerousActionGate(cfg, overlay=overlay, hook=hook,
                               clock=lambda: now[0], sleep=fake_sleep,
                               poll_interval=0.05)
    return gate, now, overlay


def test_kill_during_preview_countdown_cancels_via_killed_path():
    gate, now, overlay = make_gate()
    fired = []
    gate.hook._on_kill = lambda: fired.append(True)
    original_sleep = gate._sleep
    killed_at = []

    def sleep_then_kill(dt):
        original_sleep(dt)
        if now[0] >= 1000.5 and not killed_at:
            killed_at.append(now[0])
            press_kill_chord(gate.hook)  # mid-countdown, 0.5s into the 3s pause

    gate._sleep = sleep_then_kill
    ran = []
    outcome = gate.run(Subgoal("overwrite", "demo-notes.txt"),
                       lambda s: ran.append(s) or True)
    assert outcome.killed and not outcome.executed and not outcome.cancelled
    assert outcome.detail == "kill hotkey during preview"
    assert ran == []  # the irreversible action never ran
    assert gate.hook.killed and fired == [True]
    assert killed_at and killed_at[0] < 1003.0  # before the countdown elapsed
    kinds = [e[0] for e in overlay.events]
    assert kinds[0] == "preview" and "clear_preview" in kinds  # bubble cleared


# -- scenario 1: kill during the long action (the closed loop) ----------------------


class RecordingUIA:
    def __init__(self):
        self.calls = []

    def click(self, target, *, input_layer=None):
        self.calls.append(target)
        return True


class FakeClock:
    def __init__(self, t0=1000.0):
        self.now = t0

    def __call__(self):
        return self.now

    def sleep(self, dt):
        self.now += dt


def make_loop(tmp_path, *, hook, n_steps=4, on_action=None, stop=None):
    """Real ClosedLoop + ReflexExecutor + gate over a scripted planner."""
    steps = [{"verb": "click", "target": f"button {i}"} for i in range(n_steps)]
    content = json.dumps({"thought": "click every button", "steps": steps})
    payload = {"choices": [{"message": {"role": "assistant", "content": content},
                            "finish_reason": "stop"}]}
    cfg = PlannerConfig(endpoint="http://strata.test/v1",
                        retry_backoff=0.0, max_retries=0)
    client = httpx.Client(base_url=cfg.endpoint,
                          transport=httpx.MockTransport(
                              lambda request: httpx.Response(200, json=payload)))
    planner = StrataPlanner(cfg, client=client)
    gate = DangerousActionGate(hook=hook)
    uia = RecordingUIA()
    executor = ReflexExecutor(uia=uia, gate=gate, on_action=on_action)
    settings = Settings()
    settings.loop = LoopConfig(reobserve_settle_seconds=0.0)
    clock = FakeClock()
    loop = ClosedLoop(planner, executor, settings=settings, hook=hook, stop=stop,
                      log=SessionLog(tmp_path / "session.jsonl"),
                      clock=clock, sleep=clock.sleep)
    return loop, executor, uia, planner


def test_kill_mid_action_stops_closed_loop(tmp_path):
    stop = EmergencyStop()
    hook = InputPriorityHook()
    fired = []

    def kill_after_first(result):
        if not fired:
            fired.append(True)
            press_kill_chord(hook)

    loop, executor, uia, planner = make_loop(tmp_path, hook=hook, stop=stop,
                                             on_action=kill_after_first)
    # Production wiring (loop/loop.py): on_kill -> emergency_stop('kill hotkey').
    hook._on_kill = lambda: loop.emergency_stop("kill hotkey")
    try:
        loop.submit_instruction("click all four buttons")
        loop.submit_instruction("this must never run")
        results = loop.run()
        assert hook.killed
        assert stop.stopped and stop.reason == "kill hotkey"
        assert len(results) == 1  # second instruction never ran
        turn = results[0]
        assert not turn.ok and turn.reason == "killed"
        assert len(turn.steps) == 1 and turn.steps[0].ok  # current step finished
        assert uia.calls == ["button 0"]  # no further step executed
        loop.close()
        records = read_session(loop.log.path)
        events = [r["event"] for r in records]
        assert "emergency_stop" in events and "turn_cancelled" in events
        stop_rec = next(r for r in records if r["event"] == "emergency_stop")
        assert stop_rec["reason"] == "kill hotkey"
        assert records[-1]["event"] == "session_end"
        assert records[-1]["reason"] == "kill hotkey"
        assert records[-1]["turns"] == 1
    finally:
        planner.close()


def test_kill_without_callback_still_stops_loop(tmp_path):
    # _cancelled() mirrors hook.killed directly, so the loop stops even
    # if the on_kill callback was never wired.
    hook = InputPriorityHook()
    fired = []

    def kill_after_first(result):
        if not fired:
            fired.append(True)
            press_kill_chord(hook)

    loop, executor, uia, planner = make_loop(tmp_path, hook=hook,
                                             on_action=kill_after_first)
    try:
        loop.submit_instruction("click all four buttons")
        results = loop.run()
        assert hook.killed and not loop.stop.stopped  # no callback wired
        assert len(results) == 1
        assert results[0].reason == "killed"
        assert uia.calls == ["button 0"]
        loop.close()
        records = read_session(loop.log.path)
        assert records[-1]["event"] == "session_end"
        assert records[-1]["reason"] == "kill hotkey"
    finally:
        planner.close()


def test_kill_between_micro_steps_finishes_current_slice_only():
    hook = InputPriorityHook()
    done = []

    def run_one(step):
        done.append(step)
        if step == "slice-1":
            press_kill_chord(hook)  # kill lands while this slice is in flight
        return True

    ok = gated_micro_steps(hook, [f"slice-{i}" for i in range(5)], run_one,
                           sleep=lambda dt: None)
    assert not ok and hook.killed
    assert done == ["slice-0", "slice-1"]  # in-flight slice finished, rest skipped


# -- end-to-end: the harness script exits 0 with the expected console lines ---------


def run_script(*args):
    return subprocess.run([sys.executable, str(_SCRIPT), *args],
                          capture_output=True, text=True, timeout=60)


def test_preview_kill_script_exits_zero():
    proc = run_script("--kill-at", "preview")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "2/4 preview: killed by hotkey" in proc.stdout
    assert "kill hotkey fired" in proc.stderr
    assert "3/4" not in proc.stdout  # no further phase executed
    assert "4/4" not in proc.stdout
    assert "Kill-hotkey check stopped cleanly." in proc.stdout


def test_mid_action_kill_script_exits_zero():
    proc = run_script("--kill-at", "action")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "1/4 reversible: executed=True" in proc.stdout
    assert "2/4 preview: elapsed, action ran" in proc.stdout
    assert "3/4 confirmation: executed=True" in proc.stdout
    assert "4/4 kill hotkey stopped the loop mid-action (correct!)" in proc.stdout
    assert "steps run 1/8" in proc.stdout
    assert "session_end reason='kill hotkey'" in proc.stdout
    assert "kill hotkey fired" in proc.stderr
    assert "Kill-hotkey check stopped cleanly." in proc.stdout
