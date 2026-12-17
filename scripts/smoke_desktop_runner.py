"""Code-level desktop-runner check (T-1613, verifies scripts/run_desktop.py).

Proves the runner starts, captures, perceives, executes through the
safety gate, and stops cleanly on the Ctrl+Alt+K kill hotkey and on the
Ctrl+C interrupt path — the exact DesktopRunner wiring, with the
Windows-only stages injected as fakes so it runs anywhere (WSL included):

    python scripts/smoke_desktop_runner.py           # any platform
    python scripts/smoke_desktop_runner.py --live    # Windows: real stages

The "physical" keypress is fed through InputPriorityHook.note_input() —
the same entry point the Windows WH_KEYBOARD_LL callback feeds
(orbital_dive/safety/input_priority.py) — because the low-level hook
ignores injected/synthetic input by design (the T-1560 pattern). Ctrl+C
is exercised through DesktopRunner.interrupt(), the exact call the
runner's SIGINT handler makes.

Checks, in order (each with a fresh runner + session log):

  1. start + capture + perceive + execute: the hook is installed, frames
     flow through the real sink wiring (FrameBuffer + DiffDetector ->
     DeltaContext), the small-VLM ScreenSummarizer produces planner text,
     a scripted plan runs through the gate (pixel click mirrors the agent
     cursor + ripple onto the overlay), and the JSONL log replays.
  2. Ctrl+Alt+K mid-action: the chord lands after the first step of an
     8-step plan; the loop stops (current step finishes, nothing further
     runs), the stop is sticky, session_end reason is 'kill hotkey', and
     capture/overlay/hook tear down cleanly.
  3. Ctrl+C path: interrupt('Ctrl+C') after the first step stops the loop
     with session_end reason 'Ctrl+C' and the same clean teardown.

--live (Windows) swaps in the real DesktopCapture, OverlayLayer and an
installed InputPriorityHook; the planner stays scripted and the executor
backends stay recording fakes, so NO input is injected into your apps.
Stay idle while it runs: human mouse/keyboard activity pauses the agent
by design (user-input priority).

Exit code 0 = every check passed.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import httpx
import numpy as np

from orbital_dive.capture import DesktopCapture, Frame
from orbital_dive.config import LoopConfig, PlannerConfig, Settings, VisionConfig
from orbital_dive.loop import read_session, replay_summary
from orbital_dive.overlay.layer import OverlayLayer
from orbital_dive.perception import ScreenSummarizer
from orbital_dive.planner.strata_client import StrataPlanner
from orbital_dive.safety.input_priority import DEFAULT_KILL_HOTKEY, InputPriorityHook

# Load the runner script as a module (works both as `python scripts/...`
# and when this smoke is imported via importlib from the pytest suite).
_RUNNER_PATH = Path(__file__).resolve().parent / "run_desktop.py"
_spec = importlib.util.spec_from_file_location("run_desktop", _RUNNER_PATH)
assert _spec is not None and _spec.loader is not None
run_desktop = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run_desktop)
DesktopRunner = run_desktop.DesktopRunner

FAILURES: list[str] = []

SUMMARY_TEXT = "Scratch screen: a button and a status label are visible."


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    if not ok:
        FAILURES.append(name)


def press_kill_chord(hook: InputPriorityHook) -> None:
    """Feed the physical Ctrl+Alt+K event sequence through note_input."""
    for vk in DEFAULT_KILL_HOTKEY:
        hook.note_input(vk)


# -- platform-free fakes -------------------------------------------------------------


class FakeCapture:
    """DesktopCapture stand-in: synthetic BGRA frames on a background thread.

    Same contract the runner uses: add_sink / start / stop / running /
    frames_delivered. The picture alternates every ~0.5 s so the real
    DiffDetector emits screen-delta events.
    """

    def __init__(self, fps: float = 30.0, width: int = 64, height: int = 48):
        self.fps = fps
        self.width = width
        self.height = height
        self.frames_delivered = 0
        self._sinks = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def add_sink(self, sink):
        self._sinks.append(sink)

    def start(self):
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        i = 0
        while not self._stop.is_set():
            arr = np.full((self.height, self.width, 4), 32, dtype=np.uint8)
            arr[:, :, 3] = 255
            if (i // 15) % 2:
                arr[10:30, 10:50, :3] = 220
            frame = Frame(width=self.width, height=self.height,
                          timestamp=time.monotonic(), pixels=arr.tobytes())
            self.frames_delivered += 1
            for sink in list(self._sinks):
                sink(frame)
            i += 1
            self._stop.wait(1.0 / self.fps)

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()


class RecordingOverlay:
    """OverlayLayer-compatible stub that records calls (no window)."""

    def __init__(self):
        self.events = []
        self.started = 0
        self.stopped = 0

    def start(self):
        self.started += 1

    def stop(self):
        self.stopped += 1

    @property
    def running(self) -> bool:
        return self.started > self.stopped

    def show_cursor_at(self, x, y):
        self.events.append(("cursor", x, y))

    def hide_cursor(self):
        self.events.append(("hide_cursor",))

    def ripple(self, x, y):
        self.events.append(("ripple", x, y))

    def caption(self, text, *, ttl=None):
        self.events.append(("caption", text))

    def clear_caption(self):
        self.events.append(("clear_caption",))

    def preview(self, text, seconds, *, x=None, y=None):
        self.events.append(("preview", text, seconds))

    def clear_preview(self):
        self.events.append(("clear_preview",))


class CodeHook(InputPriorityHook):
    """The real hook state machine; install/uninstall record instead of
    calling Windows (note_input stays the physical-event entry point)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.install_calls = 0
        self.uninstall_calls = 0

    def install(self, timeout: float = 5.0):
        self.install_calls += 1

    def uninstall(self):
        self.uninstall_calls += 1


class RecordingUIA:
    """Platform-free UIA backend: records actions, injects nothing."""

    def __init__(self):
        self.clicks = []
        self.typed = []

    def click(self, target, *, input_layer=None):
        self.clicks.append(target)
        return True

    def type_text(self, target, text, *, input_layer=None):
        self.typed.append((target, text))
        return True

    def read(self, target):
        return "status: ok"


class FakeInputLayer:
    """Platform-free pixel layer: records coordinates, injects nothing."""

    def __init__(self):
        self.moves = []
        self.clicks = []
        self.typed = []

    def move_to(self, x, y):
        self.moves.append((x, y))

    def click(self, x, y, button="left"):
        self.clicks.append((x, y))

    def scroll(self, amount, *, x=None, y=None):
        pass

    def type_text(self, text):
        self.typed.append(text)

    def press(self, *keys):
        pass


# -- scripted models (real clients over in-process transports) -----------------------


def make_planner(steps: list[dict]) -> StrataPlanner:
    """Real StrataPlanner over a scripted in-process transport (no network)."""
    content = json.dumps({"thought": "run the demo steps", "steps": steps})
    payload = {"choices": [{"message": {"role": "assistant", "content": content},
                            "finish_reason": "stop"}]}

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    cfg = PlannerConfig(endpoint="http://strata.test/v1",
                        retry_backoff=0.0, max_retries=0)
    client = httpx.Client(base_url=cfg.endpoint,
                          transport=httpx.MockTransport(handler))
    return StrataPlanner(cfg, client=client)


def make_summarizer() -> ScreenSummarizer:
    """Real ScreenSummarizer (gating, feed size, PNG encode) over a mock VLM."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "mock-vlm"}]})
        return httpx.Response(200, json={
            "choices": [{"message": {"role": "assistant", "content": SUMMARY_TEXT},
                         "finish_reason": "stop"}]})

    cfg = VisionConfig(endpoint="http://vlm.test/v1",
                       retry_backoff=0.0, max_retries=0)
    client = httpx.Client(base_url=cfg.endpoint,
                          transport=httpx.MockTransport(handler))
    return ScreenSummarizer(cfg, client=client)


# -- runner construction ---------------------------------------------------------------


def build_runner(session_dir: Path, steps: list[dict], *, live: bool):
    settings = Settings()
    settings.loop = LoopConfig(reobserve_settle_seconds=0.0,
                               session_dir=str(session_dir))
    if live:
        capture = DesktopCapture(settings.capture)
        overlay = OverlayLayer()
        hook = InputPriorityHook(idle_seconds=settings.safety.user_idle_seconds)
    else:
        capture = FakeCapture()
        overlay = RecordingOverlay()
        hook = CodeHook(idle_seconds=settings.safety.user_idle_seconds)
    planner = make_planner(steps)
    runner = DesktopRunner(settings, capture=capture, planner=planner,
                           overlay=overlay, hook=hook,
                           uia=RecordingUIA(), input_layer=FakeInputLayer(),
                           summarizer=make_summarizer())
    return runner, capture, overlay, hook


def wait_for_frames(capture, timeout: float = 5.0) -> bool:
    """Block until the capture feed delivers its first frame."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if capture.frames_delivered > 0:
            return True
        time.sleep(0.02)
    return False


def hook_active(hook) -> bool:
    return hook.install_calls > 0 if isinstance(hook, CodeHook) else hook.installed


def hook_released(hook) -> bool:
    return hook.uninstall_calls > 0 if isinstance(hook, CodeHook) else not hook.installed


def log_events(runner) -> list[dict]:
    return read_session(runner.log.path)


# -- scenarios --------------------------------------------------------------------------


def scenario_complete(session_dir: Path, live: bool) -> None:
    print("1. Runner starts, captures, perceives and executes a plan:")
    steps = [
        {"verb": "click", "target": "120,240"},
        {"verb": "type", "target": "Search box", "value": "hello"},
        {"verb": "read", "target": "Status label"},
    ]
    runner, capture, overlay, hook = build_runner(session_dir, steps, live=live)
    try:
        runner.start()
        check("kill hotkey hook active", hook_active(hook))
        check("capture running", capture.running)
        check("overlay running", overlay.running)
        check("frames arriving", wait_for_frames(capture))
        results = runner.run("click the spot, type hello and read the status")
        check("turn completed", len(results) == 1 and results[0].ok
              and results[0].reason == "completed",
              results[0].reason if results else "no turn")
        check("all three steps ran", results and len(results[0].steps) == 3)
        check("frames captured", capture.frames_delivered > 0,
              f"{capture.frames_delivered} frames")
        check("frame buffer fed", len(runner.buffer) > 0
              and runner.buffer.latest_downscaled() is not None)
        check("screen-delta events emitted", len(runner.delta_context) > 0,
              f"{len(runner.delta_context)} events")
        check("VLM summarizer called", runner.summarizer.calls_made >= 1,
              f"{runner.summarizer.calls_made} calls")
        check("perception summary reached the loop",
              results and SUMMARY_TEXT in results[0].observation,
              results[0].observation[:60] if results else "")
        if isinstance(overlay, RecordingOverlay):
            kinds = [e[0] for e in overlay.events]
            check("overlay captions shown", "caption" in kinds)
            check("agent cursor mirrored the click",
                  ("cursor", 120, 240) in overlay.events)
            check("click ripple mirrored", ("ripple", 120, 240) in overlay.events)
            check("pixel click went through the input layer",
                  runner.executor.input_layer.inner.clicks == [(120, 240)])
            check("UIA typing recorded",
                  runner.executor.uia.typed == [("Search box", "hello")])
        runner.close()
        records = log_events(runner)
        events = [r["event"] for r in records]
        for expected in ("session_start", "instruction", "turn_start",
                         "perception", "plan", "step_start", "step_result",
                         "reobserve", "turn_end", "session_end"):
            check(f"log has {expected}", expected in events)
        summary = replay_summary(records)
        check("replay counts every step ok", summary["steps_ok"] == 3
              and summary["steps_failed"] == 0, json.dumps(summary["events"]))
        print(f"  session log: {runner.log.path}")
    finally:
        runner.close()
        runner.planner.close()
        check("capture stopped", not capture.running)
        check("overlay stopped", not overlay.running)
        check("kill hotkey hook released", hook_released(hook))


def scenario_kill_hotkey(session_dir: Path, live: bool) -> None:
    print("2. Ctrl+Alt+K stops the runner mid-action:")
    steps = [{"verb": "click", "target": f"button {i}"} for i in range(8)]
    runner, capture, overlay, hook = build_runner(session_dir, steps, live=live)
    fired = []

    def kill_after_first(action_result):
        if not fired:
            fired.append(True)
            press_kill_chord(hook)

    try:
        runner.start()
        wait_for_frames(capture)
        runner.executor.on_action = kill_after_first
        results = runner.run("click all eight buttons")
        check("kill hotkey latched", hook.killed)
        check("emergency stop fired", runner.stop.stopped
              and runner.stop.reason == "kill hotkey", runner.stop.reason)
        check("frames captured before the kill", capture.frames_delivered > 0,
              f"{capture.frames_delivered} frames")
        check("turn killed", len(results) == 1 and not results[0].ok
              and results[0].reason == "killed",
              results[0].reason if results else "no turn")
        check("current step finished, rest skipped",
              results and len(results[0].steps) == 1 and results[0].steps[0].ok)
        check("no further step executed",
              runner.executor.uia.clicks == ["button 0"],
              str(runner.executor.uia.clicks))
        runner.close()
        records = log_events(runner)
        events = [r["event"] for r in records]
        check("emergency stop logged", "emergency_stop" in events
              and "turn_cancelled" in events)
        stop_rec = next(r for r in records if r["event"] == "emergency_stop")
        check("stop reason is the kill hotkey", stop_rec["reason"] == "kill hotkey")
        check("session ended with the kill reason",
              records[-1]["event"] == "session_end"
              and records[-1]["reason"] == "kill hotkey",
              records[-1].get("reason", ""))
        print(f"  session log: {runner.log.path}")
    finally:
        runner.close()
        runner.planner.close()
        check("capture stopped after kill", not capture.running)
        check("overlay stopped after kill", not overlay.running)
        check("hook released after kill", hook_released(hook))


def scenario_ctrl_c(session_dir: Path, live: bool) -> None:
    print("3. Ctrl+C interrupt path stops the runner cleanly:")
    steps = [{"verb": "click", "target": f"button {i}"} for i in range(8)]
    runner, capture, overlay, hook = build_runner(session_dir, steps, live=live)
    fired = []

    def interrupt_after_first(action_result):
        if not fired:
            fired.append(True)
            # The exact call run_desktop.main's SIGINT handler makes.
            runner.interrupt("Ctrl+C")

    try:
        runner.start()
        wait_for_frames(capture)
        runner.executor.on_action = interrupt_after_first
        results = runner.run("click all eight buttons")
        check("Ctrl+C stop fired", runner.stop.stopped
              and runner.stop.reason == "Ctrl+C", runner.stop.reason)
        check("turn stopped", len(results) == 1 and not results[0].ok
              and results[0].reason == "stopped",
              results[0].reason if results else "no turn")
        check("current step finished, rest skipped",
              results and len(results[0].steps) == 1 and results[0].steps[0].ok)
        check("no further step executed",
              runner.executor.uia.clicks == ["button 0"])
        runner.close()
        records = log_events(runner)
        events = [r["event"] for r in records]
        check("emergency stop logged", "emergency_stop" in events)
        check("session ended with the Ctrl+C reason",
              records[-1]["event"] == "session_end"
              and records[-1]["reason"] == "Ctrl+C",
              records[-1].get("reason", ""))
        print(f"  session log: {runner.log.path}")
    finally:
        runner.close()
        runner.planner.close()
        check("capture stopped after Ctrl+C", not capture.running)
        check("overlay stopped after Ctrl+C", not overlay.running)
        check("hook released after Ctrl+C", hook_released(hook))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true",
                        help="Windows: real DesktopCapture + OverlayLayer + "
                             "installed input hook (no input injected)")
    args = parser.parse_args()

    if args.live and sys.platform != "win32":
        print("--live must run on Windows (capture, overlay, input hooks).")
        return 1

    logging.basicConfig(level=logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")
    mode = "live Windows stages" if args.live else "platform-free fakes"
    print(f"Desktop-runner code check ({mode}); "
          "Ctrl+Alt+K fed via note_input, the physical-event path.")
    if args.live:
        print("Stay idle: human input pauses the agent by design.")

    scenarios = (("complete", scenario_complete),
                 ("kill hotkey", scenario_kill_hotkey),
                 ("Ctrl+C", scenario_ctrl_c))
    with tempfile.TemporaryDirectory(prefix="orbital-dive-runner-") as tmp:
        for name, scenario in scenarios:
            try:
                scenario(Path(tmp) / name, args.live)
            except Exception as exc:
                check(f"{name} scenario raised", False, repr(exc))

    if FAILURES:
        print(f"FAIL: {len(FAILURES)} check(s): {', '.join(FAILURES)}")
        return 1
    print("All desktop-runner checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
