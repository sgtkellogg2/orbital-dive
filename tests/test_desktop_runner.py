"""Desktop-runner wiring tests (T-1613), runnable on any platform.

Drive the real DesktopRunner (scripts/run_desktop.py) with the smoke's
platform-free fakes: fake capture feed, recording overlay/UIA/input
layer, real hook state machine, gate, closed loop, session log, and the
real StrataPlanner/ScreenSummarizer over scripted in-process transports.

The Ctrl+Alt+K chord is fed through InputPriorityHook.note_input() — the
exact entry point the Windows WH_KEYBOARD_LL callback feeds (the T-1560
pattern; the low-level hook ignores synthetic input by design). Ctrl+C
is exercised through DesktopRunner.interrupt(), the exact call the
runner's SIGINT handler makes. The subprocess tests run
scripts/smoke_desktop_runner.py end to end and assert exit code 0.
"""

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

from orbital_dive.config import ENV_PLANNER_API_KEY, LoopConfig, Settings
from orbital_dive.loop import read_session, replay_summary
from orbital_dive.safety.input_priority import DEFAULT_KILL_HOTKEY

_SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, _SCRIPTS / filename)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


runner_mod = _load("run_desktop_under_test", "run_desktop.py")
smoke = _load("smoke_desktop_runner_under_test", "smoke_desktop_runner.py")


def press_kill_chord(hook):
    for vk in DEFAULT_KILL_HOTKEY:
        hook.note_input(vk)


# -- the full flow: start, capture, perceive, execute, log ---------------------------


def test_runner_completes_goal_and_logs_session(tmp_path):
    steps = [
        {"verb": "click", "target": "120,240"},
        {"verb": "type", "target": "Search box", "value": "hello"},
        {"verb": "read", "target": "Status label"},
    ]
    runner, capture, overlay, hook = smoke.build_runner(tmp_path, steps, live=False)
    try:
        runner.start()
        assert hook.install_calls == 1  # kill hotkey active for the run
        assert capture.running and overlay.running
        assert smoke.wait_for_frames(capture)
        results = runner.run("click the spot, type hello and read the status")
        assert len(results) == 1
        assert results[0].ok and results[0].reason == "completed"
        assert len(results[0].steps) == 3
        assert capture.frames_delivered > 0
        assert len(runner.buffer) > 0
        assert runner.buffer.latest_downscaled() is not None
        assert len(runner.delta_context) > 0
        assert runner.summarizer.calls_made >= 1
        assert smoke.SUMMARY_TEXT in results[0].observation
        # Overlay: captions from the gate, cursor + ripple from the click.
        kinds = [e[0] for e in overlay.events]
        assert "caption" in kinds
        assert ("cursor", 120, 240) in overlay.events
        assert ("ripple", 120, 240) in overlay.events
        assert runner.executor.input_layer.inner.clicks == [(120, 240)]
        assert runner.executor.uia.typed == [("Search box", "hello")]
        runner.close()
        records = read_session(runner.log.path)
        events = [r["event"] for r in records]
        for expected in ("session_start", "instruction", "turn_start",
                         "perception", "plan", "step_start", "step_result",
                         "reobserve", "turn_end", "session_end"):
            assert expected in events
        summary = replay_summary(records)
        assert summary["steps_ok"] == 3 and summary["steps_failed"] == 0
    finally:
        runner.close()
        runner.planner.close()
    assert not capture.running and not overlay.running
    assert hook.uninstall_calls >= 1  # close() is safe to call twice


# -- Ctrl+Alt+K mid-action -----------------------------------------------------------


def test_kill_hotkey_stops_runner_mid_action(tmp_path):
    steps = [{"verb": "click", "target": f"button {i}"} for i in range(8)]
    runner, capture, overlay, hook = smoke.build_runner(tmp_path, steps, live=False)
    fired = []

    def kill_after_first(result):
        if not fired:
            fired.append(True)
            press_kill_chord(hook)

    try:
        runner.start()
        runner.executor.on_action = kill_after_first
        results = runner.run("click all eight buttons")
        assert hook.killed
        assert runner.stop.stopped and runner.stop.reason == "kill hotkey"
        assert len(results) == 1
        assert not results[0].ok and results[0].reason == "killed"
        assert len(results[0].steps) == 1 and results[0].steps[0].ok
        assert runner.executor.uia.clicks == ["button 0"]
        runner.close()
        records = read_session(runner.log.path)
        events = [r["event"] for r in records]
        assert "emergency_stop" in events and "turn_cancelled" in events
        stop_rec = next(r for r in records if r["event"] == "emergency_stop")
        assert stop_rec["reason"] == "kill hotkey"
        assert records[-1]["event"] == "session_end"
        assert records[-1]["reason"] == "kill hotkey"
    finally:
        runner.close()
        runner.planner.close()
    assert not capture.running and not overlay.running
    assert hook.uninstall_calls >= 1


# -- Ctrl+C: the SIGINT handler's interrupt path --------------------------------------


def test_ctrl_c_interrupt_stops_runner_cleanly(tmp_path):
    steps = [{"verb": "click", "target": f"button {i}"} for i in range(8)]
    runner, capture, overlay, hook = smoke.build_runner(tmp_path, steps, live=False)
    fired = []

    def interrupt_after_first(result):
        if not fired:
            fired.append(True)
            runner.interrupt("Ctrl+C")  # the exact call main's SIGINT handler makes

    try:
        runner.start()
        runner.executor.on_action = interrupt_after_first
        results = runner.run("click all eight buttons")
        assert runner.stop.stopped and runner.stop.reason == "Ctrl+C"
        assert not hook.killed  # the hotkey path is distinct from Ctrl+C
        assert len(results) == 1
        assert not results[0].ok and results[0].reason == "stopped"
        assert len(results[0].steps) == 1 and results[0].steps[0].ok
        assert runner.executor.uia.clicks == ["button 0"]
        runner.close()
        records = read_session(runner.log.path)
        events = [r["event"] for r in records]
        assert "emergency_stop" in events
        assert records[-1]["event"] == "session_end"
        assert records[-1]["reason"] == "Ctrl+C"
    finally:
        runner.close()
        runner.planner.close()
    assert not capture.running and not overlay.running
    assert hook.uninstall_calls >= 1


# -- overlay input mirror --------------------------------------------------------------


def test_overlay_input_layer_mirrors_and_passes_through():
    overlay = smoke.RecordingOverlay()
    inner = smoke.FakeInputLayer()
    layer = runner_mod.OverlayInputLayer(inner, overlay)
    layer.move_to(10, 20)
    layer.click(30, 40)
    layer.scroll(2, x=50, y=60)
    layer.type_text("hi")
    layer.press("ctrl", "s")
    assert inner.moves == [(10, 20)]
    assert inner.clicks == [(30, 40)]
    assert inner.typed == ["hi"]
    assert ("cursor", 10, 20) in overlay.events
    assert ("cursor", 30, 40) in overlay.events
    assert ("ripple", 30, 40) in overlay.events
    assert ("cursor", 50, 60) in overlay.events
    assert not any(e[0] == "ripple" and e[1:] == (10, 20) for e in overlay.events)


# -- runner without overlay: safety checks stay, visuals off ---------------------------


def test_runner_without_overlay_keeps_safety(tmp_path):
    settings = Settings()
    settings.loop = LoopConfig(reobserve_settle_seconds=0.0,
                               session_dir=str(tmp_path))
    capture = smoke.FakeCapture()
    planner = smoke.make_planner([{"verb": "click", "target": "button 0"}])
    runner = runner_mod.DesktopRunner(
        settings, capture=capture, planner=planner,
        hook=smoke.CodeHook(), uia=smoke.RecordingUIA(),
        summarizer=smoke.make_summarizer())
    try:
        runner.start()
        results = runner.run("click the button")
        assert results[0].ok and runner.executor.uia.clicks == ["button 0"]
        assert runner.gate.overlay is None
    finally:
        runner.close()
        planner.close()
    assert not capture.running


# -- planner API key: env only, never a flag -------------------------------------------


def test_build_settings_key_from_env_and_endpoint_override(monkeypatch):
    monkeypatch.setenv(ENV_PLANNER_API_KEY, "env-secret")
    settings = runner_mod.build_settings("http://strata.test/v1")
    assert settings.planner.endpoint == "http://strata.test/v1"
    assert settings.planner.api_key.get_secret_value() == "env-secret"
    assert "env-secret" not in repr(settings.planner)


def test_build_settings_without_env_has_no_key(monkeypatch):
    monkeypatch.delenv(ENV_PLANNER_API_KEY, raising=False)
    settings = runner_mod.build_settings(None)
    assert settings.planner.api_key is None


# -- end to end: the smoke script and the CLI contract ---------------------------------


def run_script(script: str, *args: str):
    return subprocess.run([sys.executable, str(_SCRIPTS / script), *args],
                          capture_output=True, text=True, timeout=120)


def test_smoke_script_exits_zero():
    proc = run_script("smoke_desktop_runner.py")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "1. Runner starts, captures, perceives and executes a plan:" in proc.stdout
    assert "2. Ctrl+Alt+K stops the runner mid-action:" in proc.stdout
    assert "3. Ctrl+C interrupt path stops the runner cleanly:" in proc.stdout
    assert "All desktop-runner checks passed." in proc.stdout
    assert "kill hotkey fired" in proc.stderr


def test_cli_rejects_api_key_flag():
    proc = run_script("run_desktop.py", "a goal", "--api-key", "x")
    assert proc.returncode == 2
    assert "unrecognized arguments" in proc.stderr


def test_cli_requires_goal():
    proc = run_script("run_desktop.py")
    assert proc.returncode == 2


@pytest.mark.skipif(sys.platform == "win32",
                    reason="main() starts the real runner on Windows")
def test_main_refuses_off_windows():
    proc = run_script("run_desktop.py", "a goal")
    assert proc.returncode == 1
    assert "must run on Windows" in proc.stdout
