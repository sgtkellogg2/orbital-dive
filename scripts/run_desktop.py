"""Desktop runner: one command wires the whole agent (T-1613).

Run on the Cockpit PC (Windows), NOT inside WSL:

    python scripts/run_desktop.py "open Notepad and type hello"
    python scripts/run_desktop.py "..." --planner-url http://192.168.1.212:8080/v1

Wiring only — every stage is the existing one, no new stage features:

    DesktopCapture -> FrameBuffer + DiffDetector -> DeltaContext
        -> ScreenSummarizer (small VLM, delta-gated per config)
        -> ClosedLoop (planner context -> StrataPlanner -> ReflexExecutor)
        -> DangerousActionGate (overlay captions + preview bubbles)
        -> re-observe, with a JSONL session log under sessions/.

The overlay's agent cursor and click ripples mirror the pixel input
layer (OverlayInputLayer below); captions and dangerous-action preview
bubbles come from the gate. The global Ctrl+Alt+K kill hotkey is
installed for the whole run and fires the loop's sticky emergency stop;
Ctrl+C in the console fires the same clean stop.

Planner API key: ONLY from the ORBITAL_PLANNER_API_KEY environment
variable (applied by config.load_settings()) — never a CLI flag, never
logged. One goal per invocation: the runner submits it, runs one closed
loop turn (perceive -> plan -> gate -> execute -> re-observe) and exits;
a stop mid-turn leaves a replayable session log.

The DesktopRunner class itself is platform-free (the Windows stages are
injected), so scripts/smoke_desktop_runner.py and the pytest suite can
exercise the exact wiring anywhere with fakes.
"""

from __future__ import annotations

import argparse
import signal
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from orbital_dive.capture import DeltaContext, DesktopCapture, DiffDetector, FrameBuffer
from orbital_dive.config import ENV_PLANNER_API_KEY, Settings, load_settings
from orbital_dive.executor import ReflexExecutor, SendInputLayer, UIABackend
from orbital_dive.loop import ClosedLoop, EmergencyStop, SessionLog
from orbital_dive.overlay.layer import OverlayLayer
from orbital_dive.perception import ScreenSummarizer
from orbital_dive.planner.strata_client import StrataPlanner
from orbital_dive.safety.gate import DangerousActionGate
from orbital_dive.safety.input_priority import InputPriorityHook


class OverlayInputLayer:
    """Mirror agent mouse input onto the overlay (agent cursor + ripples).

    Pure glue around the pixel input layer (SendInputLayer): every point
    the agent moves to or clicks is shown on the overlay so the human
    always sees where the agent is acting. Input itself goes through the
    wrapped layer unchanged; typing/keys pass straight through.
    """

    def __init__(self, inner, overlay):
        self.inner = inner
        self.overlay = overlay

    def move_to(self, x: int, y: int):
        self.overlay.show_cursor_at(x, y)
        return self.inner.move_to(x, y)

    def click(self, x: int, y: int, button: str = "left"):
        self.overlay.show_cursor_at(x, y)
        self.overlay.ripple(x, y)
        return self.inner.click(x, y, button=button)

    def scroll(self, amount: int, *, x: int | None = None,
               y: int | None = None):
        if x is not None and y is not None:
            self.overlay.show_cursor_at(x, y)
        return self.inner.scroll(amount, x=x, y=y)

    def type_text(self, text: str):
        return self.inner.type_text(text)

    def press(self, *keys: str):
        return self.inner.press(*keys)


class DesktopRunner:
    """One agent session: capture -> perception -> gate/overlay -> loop.

    The platform stages are injected: ``capture`` (DesktopCapture) and
    ``planner`` (StrataPlanner) are required; ``overlay`` (OverlayLayer),
    ``hook`` (InputPriorityHook), ``stop`` (EmergencyStop), ``uia``,
    ``input_layer``, ``cdp`` and ``summarizer`` default to the real
    stages (overlay=None disables visuals but keeps every safety check).
    The caller owns the planner's lifecycle (close it after the runner).

    start() activates the kill hotkey, the overlay and the capture feed;
    run(goal) submits the goal and runs one closed-loop turn; close()
    tears everything down in reverse order and closes the session log.
    interrupt(reason) is the Ctrl+C path: the same sticky emergency stop
    the kill hotkey uses, safe to call from a signal handler.
    """

    def __init__(self, settings: Settings, *, capture, planner,
                 overlay=None, hook: InputPriorityHook | None = None,
                 stop: EmergencyStop | None = None,
                 uia=None, input_layer=None, cdp=None,
                 summarizer: ScreenSummarizer | None = None,
                 session_dir=None):
        self.settings = settings
        self.capture = capture
        self.planner = planner
        self.overlay = overlay
        self.hook = hook if hook is not None else InputPriorityHook(
            idle_seconds=settings.safety.user_idle_seconds)
        self.stop = stop if stop is not None else EmergencyStop()

        # Capture -> two-tier buffer + per-frame diff -> text delta events.
        self.buffer = FrameBuffer(settings.capture)
        self.detector = DiffDetector(threshold=settings.capture.diff_threshold)
        self.delta_context = DeltaContext()
        capture.add_sink(self._on_frame)

        # Perception: small-VLM summaries, delta-gated per config.
        self.summarizer = summarizer if summarizer is not None else ScreenSummarizer(
            settings.vision, feed_size=settings.capture.downscaled_size)

        # Safety gate with the overlay's captions + preview bubbles.
        self.gate = DangerousActionGate(settings.safety, overlay=overlay,
                                        hook=self.hook)
        if input_layer is not None and overlay is not None:
            input_layer = OverlayInputLayer(input_layer, overlay)
        self.executor = ReflexExecutor(uia=uia, cdp=cdp,
                                       input_layer=input_layer, gate=self.gate)

        self.log = SessionLog(session_dir if session_dir is not None
                              else settings.loop.session_dir)
        self.loop = ClosedLoop(planner, self.executor, settings=settings,
                               buffer=self.buffer, summarizer=self.summarizer,
                               delta_context=self.delta_context,
                               hook=self.hook, stop=self.stop, log=self.log)
        # Production kill wiring (loop/loop.py, smoke_kill_hotkey.py): the
        # global Ctrl+Alt+K chord fires the same sticky emergency stop the
        # Ctrl+C path and the voice stop keyword use.
        self.hook._on_kill = lambda: self.loop.emergency_stop("kill hotkey")

    def _on_frame(self, frame) -> None:
        self.buffer.push(frame)
        self.delta_context.add(self.detector.update_frame(frame))

    # -- lifecycle -----------------------------------------------------------

    def start(self) -> None:
        """Kill hotkey first, then overlay, then the capture feed."""
        self.hook.install()
        if self.overlay is not None:
            self.overlay.start()
        self.capture.start()

    def run(self, goal: str):
        """Submit the goal and run one closed-loop turn for it."""
        self.loop.submit_instruction(goal)
        return self.loop.run(max_turns=1)

    def interrupt(self, reason: str = "Ctrl+C") -> None:
        """Clean stop from any thread (the SIGINT handler calls this)."""
        self.loop.emergency_stop(reason)

    def close(self) -> None:
        """Tear down in reverse start order; safe to call twice."""
        self.capture.stop()
        if self.overlay is not None:
            self.overlay.stop()
        self.hook.uninstall()
        self.summarizer.close()
        self.loop.close()


def build_settings(planner_url: str | None = None) -> Settings:
    """Settings with the env-only API key and an optional endpoint override.

    load_settings() applies ORBITAL_PLANNER_API_KEY (SecretStr, never
    logged); the endpoint override preserves it. There is deliberately
    no API-key CLI flag: argv is visible in process listings and history.
    """
    settings = load_settings()
    if planner_url:
        settings.planner = settings.planner.model_copy(
            update={"endpoint": planner_url})
    return settings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Orbital Dive on the desktop: one goal, one command.")
    parser.add_argument("goal", help="the task for the agent, in quotes")
    parser.add_argument("--planner-url", default=None,
                        help="Strata endpoint (default: config endpoint)")
    args = parser.parse_args(argv)

    if sys.platform != "win32":
        print("The desktop runner must run on Windows (Windows Graphics "
              "Capture, input hooks, overlay); run on the Cockpit PC, not WSL.")
        return 1

    settings = build_settings(args.planner_url)
    planner = StrataPlanner(settings.planner)
    if not planner.health():
        print(f"Planner endpoint unreachable: {settings.planner.endpoint}")
        if settings.planner.api_key is None:
            print(f"hint: if the server requires auth, set "
                  f"{ENV_PLANNER_API_KEY} in the environment and re-run")
        planner.close()
        return 1

    runner = DesktopRunner(
        settings,
        capture=DesktopCapture(settings.capture),
        planner=planner,
        overlay=OverlayLayer(),
        uia=UIABackend(),
        input_layer=SendInputLayer())

    # Ctrl+C fires the same clean emergency stop as the kill hotkey; a
    # second Ctrl+C (already stopping) raises KeyboardInterrupt to force
    # the exit — the finally block still tears everything down.
    def on_sigint(signum, frame):
        if runner.stop.stopped:
            raise KeyboardInterrupt
        runner.interrupt("Ctrl+C")

    previous_handler = signal.signal(signal.SIGINT, on_sigint)
    exit_code = 1
    try:
        runner.start()
        print(f"Goal: {args.goal}")
        print(f"Planner: {settings.planner.endpoint}"
              + (" (API key configured)" if settings.planner.api_key else ""))
        print(f"Session log: {runner.log.path}")
        print("Kill hotkey: Ctrl+Alt+K (any time). Ctrl+C also stops cleanly.")
        results = runner.run(args.goal)
        for result in results:
            print(f"turn {result.turn}: {result.reason}, "
                  f"{len(result.steps)} step(s)")
        if runner.hook.killed or runner.stop.stopped:
            print(f"Stopped: {runner.stop.reason or 'kill hotkey'}")
            exit_code = 0
        elif results and all(r.ok for r in results):
            exit_code = 0
    except KeyboardInterrupt:
        runner.interrupt("Ctrl+C")
        print("Ctrl+C: stopping cleanly.")
        exit_code = 0
    except Exception as exc:
        print(f"FAIL: {exc!r}")
    finally:
        signal.signal(signal.SIGINT, previous_handler)
        runner.close()
        planner.close()
        print("Desktop runner stopped cleanly.")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
