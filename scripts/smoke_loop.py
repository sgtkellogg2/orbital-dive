"""Manual smoke test for the closed loop (T-1548) on Windows.

Run on the Cockpit PC, NOT inside WSL:

    python scripts/smoke_loop.py                  # full demo (headless Chrome)
    python scripts/smoke_loop.py --dry-run        # no input at all
    python scripts/smoke_loop.py --planner-url http://192.168.1.212:8080/v1
    python scripts/smoke_loop.py --keep-session   # keep the JSONL log

If --planner-url points at a server that requires an API key, export it
first (read from the environment only — never a CLI flag, never logged):

    $env:ORBITAL_PLANNER_API_KEY = "..."          # PowerShell
    export ORBITAL_PLANNER_API_KEY=...            # bash / WSL

What it does, in order:

  1. Starts a scratch headless Chrome with CDP on a free port and loads a
     test page (input + button + output div). Nothing touches your real
     browser profile; the process is terminated afterwards.
  2. Runs the REAL closed loop — DesktopCapture is NOT needed: perception
     here is the page's DOM text via the reflex read step plus a local
     summarizer stub, the planner is a local OpenAI-compatible mock server
     (or --planner-url for the lab Strata), actions go through the safety
     gate into the CDP backend, and the loop re-observes to verify the
     effect. Every step lands in a JSONL session log.
  3. Budget checks: a plan longer than steps_per_turn is cut at the
     budget; a slow plan is cut by the wall-clock cap.
  4. Emergency stop mid-plan: the stop fires after the first step and the
     rest of the plan must not run; the kill flag is sticky.
  5. Replay: the session log is read back and summarized.

Exit code 0 = every check passed. With --planner-url the demo asks the
real Strata planner; without it a scripted local mock answers, so the
smoke is repeatable with no model server.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pydantic import SecretStr

from orbital_dive.config import ENV_PLANNER_API_KEY, LoopConfig, PlannerConfig, Settings
from orbital_dive.executor import CDPEndpoint, ReflexExecutor, Subgoal, list_targets
from orbital_dive.loop import (
    ClosedLoop,
    EmergencyStop,
    SessionLog,
    read_session,
    replay_summary,
)
from orbital_dive.planner.strata_client import StrataPlanner
from orbital_dive.safety.gate import DangerousActionGate
from orbital_dive.safety.input_priority import InputPriorityHook

FAILURES: list[str] = []

# Placeholder endpoint used when no --planner-url is given: the main flow
# swaps in a scripted local mock for it. An explicit --planner-url (even
# on 127.0.0.1) is always used as-is, so auth-gated local servers work.
MOCK_PLANNER_ENDPOINT = "http://127.0.0.1:1/v1"

PAGE = (
    "<html><body><input id='q' value=''>"
    "<button id='go' onclick=\"document.getElementById('out')"
    ".textContent = 'clicked:' + document.getElementById('q').value\">"
    "Go</button><div id='out'></div></body></html>"
)


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    if not ok:
        FAILURES.append(name)


# -- scripted local planner (OpenAI-compatible) ----------------------------------


class MockPlanner:
    """Tiny local chat/completions server answering scripted action plans.

    Each request pops the next plan from the queue; when the queue is
    empty it answers with an empty plan (the loop treats that as done).
    """

    def __init__(self, plans: list[dict]):
        self.plans = list(plans)
        self.requests: list[dict] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append(body)
                plan = outer.plans.pop(0) if outer.plans else {"thought": "done", "steps": []}
                payload = {
                    "choices": [{
                        "message": {"role": "assistant",
                                    "content": json.dumps(plan)},
                        "finish_reason": "stop",
                    }]
                }
                data = json.dumps(payload).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):  # /models health
                data = b'{"data": [{"id": "mock-planner"}]}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    def start(self):
        self.thread.start()

    def stop(self):
        self.server.shutdown()
        self.server.server_close()


# -- perception stub: DOM text as the screen summary ------------------------------


class DomSummarizer:
    """Perception for the smoke: read the page's visible text via CDP.

    Stands in for the small-VLM ScreenSummarizer (which needs the lab
    vision endpoint); same contract — summarize(frame, delta=, force=)
    returns compact text for the planner context.
    """

    def __init__(self, ep: CDPEndpoint):
        self.ep = ep
        self.calls = 0

    def summarize(self, frame, *, delta=None, force=False) -> str:
        self.calls += 1
        try:
            out = self.ep.read("#out")
            # inputs have no innerText; read the value property via JS
            q = self.ep._evaluate(
                "document.querySelector('#q') ? document.querySelector('#q').value : ''")
            return (f"Test page: input#q value={q!r}, button#go 'Go', "
                    f"output#out text={out!r}.")
        except Exception as exc:
            return f"Test page (read failed: {exc})"


class DomBuffer:
    """Frame-source stub: the loop only needs latest_downscaled()."""

    def latest_downscaled(self):
        return object()  # opaque token; DomSummarizer reads the DOM instead


# -- scratch Chrome ---------------------------------------------------------------


def find_browser() -> str | None:
    candidates = [
        os.path.join(os.environ.get("PROGRAMFILES", r"C:\Program Files"),
                     "Google", "Chrome", "Application", "chrome.exe"),
        os.path.join(os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)"),
                     "Google", "Chrome", "Application", "chrome.exe"),
        os.path.join(os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)"),
                     "Microsoft", "Edge", "Application", "msedge.exe"),
    ]
    return next((p for p in candidates if os.path.exists(p)), None)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class ScratchChrome:
    def __init__(self):
        self.proc = None
        self.port = free_port()
        self.profile = tempfile.mkdtemp(prefix="orbital-dive-loop-")

    def __enter__(self):
        browser = find_browser()
        if browser is None:
            raise RuntimeError("Chrome/Edge not found; install one to run the smoke")
        self.proc = subprocess.Popen([
            browser, "--headless=new", f"--remote-debugging-port={self.port}",
            f"--user-data-dir={self.profile}", "--no-first-run",
            "--no-default-browser-check", "about:blank",
        ])
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            try:
                targets = [t for t in list_targets("127.0.0.1", self.port)
                           if t.get("type") == "page"]
                if targets:
                    self.ws_url = targets[0]["webSocketDebuggerUrl"]
                    return self
            except Exception:
                pass
            time.sleep(0.3)
        raise RuntimeError("scratch Chrome did not expose a CDP page target")

    def __exit__(self, *exc):
        if self.proc is not None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except Exception:
                self.proc.kill()


# -- the demo ----------------------------------------------------------------------


def make_loop(ep, planner_cfg, session_dir, *, loop_cfg=None, stop=None,
              dry_run=False, hook=None):
    settings = Settings()
    settings.planner = planner_cfg
    if loop_cfg is not None:
        settings.loop = loop_cfg
    gate = DangerousActionGate(settings.safety, hook=hook)
    executor = ReflexExecutor(cdp=ep, gate=gate, dry_run=dry_run)
    planner = StrataPlanner(planner_cfg)
    log = SessionLog(session_dir)
    loop = ClosedLoop(
        planner, executor, settings=settings,
        buffer=DomBuffer(), summarizer=DomSummarizer(ep),
        stop=stop, hook=hook, log=log)
    return loop, executor, planner


def smoke_main_flow(ep, planner_cfg, session_dir, dry_run: bool):
    print("1. Closed loop: type -> click -> verify (real CDP input):")
    plans = [{
        "thought": "Type the marker into the input, click Go, read the result.",
        "steps": [
            {"verb": "type", "target": "#q", "value": "orbital-loop"},
            {"verb": "click", "target": "#go"},
            {"verb": "wait", "target": "page", "value": "0" if dry_run else "0.3"},
            {"verb": "read", "target": "#out"},
        ],
    }]
    mock = None
    # An explicit --planner-url means a real model decides the plan: its
    # length is whatever the task needs (the lab Strata plans 3 steps for
    # this page, the scripted mock below always 4). Only the mock path
    # may assert an exact step count.
    real_planner = planner_cfg.endpoint != MOCK_PLANNER_ENDPOINT
    if planner_cfg.endpoint == MOCK_PLANNER_ENDPOINT:
        mock = MockPlanner(plans)
        mock.start()
        planner_cfg = planner_cfg.model_copy(update={"endpoint": mock.base_url})
    loop, executor, planner = make_loop(ep, planner_cfg, session_dir,
                                        dry_run=dry_run)
    try:
        result = loop.run_turn("type orbital-loop into the box and press Go")
        check("turn completed", result.ok and result.reason == "completed",
              f"reason={result.reason}, {len(result.steps)} steps")
        if real_planner:
            check("plan executed steps", len(result.steps) >= 1,
                  f"{len(result.steps)} steps (plan-agnostic)")
        else:
            check("all four steps ran", len(result.steps) == 4)
        if not dry_run:
            out = ep.read("#out")
            check("DOM reflects the actions (re-observe verified)",
                  out == "clicked:orbital-loop", repr(out))
            check("re-observation summary contains the effect",
                  "clicked:orbital-loop" in result.observation,
                  result.observation[:80])
        else:
            check("dry-run executed nothing", ep.read("#out") == "")
        check("perception called pre-decision and post-plan",
              loop.summarizer.calls >= 2, f"{loop.summarizer.calls} calls")
        # session log replay
        loop.close()
        records = read_session(loop.log.path)
        events = [r["event"] for r in records]
        for expected in ("session_start", "turn_start", "plan", "step_start",
                         "step_result", "reobserve", "turn_end"):
            check(f"log has {expected}", expected in events)
        summary = replay_summary(records)
        check("replay counts every executed step ok",
              summary["steps_ok"] == len(result.steps)
              and summary["steps_failed"] == 0,
              f"{summary['steps_ok']} ok of {len(result.steps)} run; "
              + json.dumps(summary["events"]))
        print(f"  session log: {loop.log.path}")
        return loop.log.path
    finally:
        planner.close()
        if mock is not None:
            mock.stop()


def smoke_budgets(ep, planner_cfg, session_dir):
    print("2. Budgets: steps-per-turn and wall-clock caps:")
    long_plan = {"thought": "click many times",
                 "steps": [{"verb": "read", "target": "#out"} for _ in range(10)]}
    mock = MockPlanner([long_plan])
    mock.start()
    cfg = planner_cfg.model_copy(update={"endpoint": mock.base_url})
    loop, executor, planner = make_loop(
        ep, cfg, session_dir, loop_cfg=LoopConfig(steps_per_turn=3))
    try:
        result = loop.run_turn("read ten times")
        check("step budget cuts the plan", result.reason == "step_budget",
              f"{len(result.steps)} steps ran")
        check("exactly steps_per_turn ran", len(result.steps) == 3)
        loop.close()
        records = read_session(loop.log.path)
        cuts = [r for r in records if r["event"] == "budget_cut"]
        check("budget cut logged", len(cuts) == 1 and cuts[0]["kind"] == "steps")
    finally:
        planner.close()
        mock.stop()

    # wall clock: a plan of waits that outruns the cap
    slow_plan = {"thought": "wait a while",
                 "steps": [{"verb": "wait", "target": "page", "value": "0.4"}
                           for _ in range(6)]}
    mock = MockPlanner([slow_plan])
    mock.start()
    cfg = planner_cfg.model_copy(update={"endpoint": mock.base_url})
    loop, executor, planner = make_loop(
        ep, cfg, session_dir,
        loop_cfg=LoopConfig(turn_wall_seconds=1.0, reobserve_settle_seconds=0.0))
    try:
        result = loop.run_turn("wait six times")
        check("wall-clock budget cuts the plan", result.reason == "wall_clock",
              f"{len(result.steps)} steps ran, reason={result.reason}")
        check("cut happened mid-plan, not after it", 0 < len(result.steps) < 6)
        loop.close()
    finally:
        planner.close()
        mock.stop()


def smoke_emergency_stop(ep, planner_cfg, session_dir):
    print("3. Emergency stop mid-plan:")
    plan = {"thought": "a long sequence",
            "steps": [{"verb": "read", "target": "#out"} for _ in range(8)]}
    mock = MockPlanner([plan])
    mock.start()
    cfg = planner_cfg.model_copy(update={"endpoint": mock.base_url})
    stop = EmergencyStop()
    def on_kill():
        stop.stop("kill hotkey")

    hook = InputPriorityHook(on_kill=on_kill)
    loop, executor, planner = make_loop(ep, cfg, session_dir, stop=stop,
                                        hook=hook)
    try:
        original = executor.on_action

        def stop_after_first(result):
            stop.stop("smoke emergency stop")

        executor.on_action = stop_after_first
        result = loop.run_turn("read eight times, but stop after one")
        check("stop cancelled the turn", not result.ok
              and result.reason == "stopped", result.reason)
        check("only the first step ran", len(result.steps) == 1)
        check("stop is sticky", stop.stopped)
        # a second turn must not run either
        result2 = loop.run_turn("this must not run")
        check("sticky stop blocks later turns", not result2.ok
              and len(result2.steps) == 0)
        loop.close()
        records = read_session(loop.log.path)
        events = [r["event"] for r in records]
        check("emergency stop logged once", events.count("emergency_stop") == 1)
        check("turn_cancelled logged", "turn_cancelled" in events)
        summary = replay_summary(records)
        check("replay shows the stop reason",
              summary["last_reason"] == "smoke emergency stop",
              summary["last_reason"])
        print(f"  session log: {loop.log.path}")
    finally:
        planner.close()
        mock.stop()


def smoke_gate(ep, planner_cfg, session_dir):
    print("4. Safety gate inside the loop (irreversible queues for confirm):")
    # The planner's verb vocabulary is click/type/scroll/wait/read, so an
    # irreversible *verb* can't come from a plan directly; force the
    # classification with a gate subclass to exercise the full Phase 5
    # confirmation flow inside the loop: queue -> human reject -> gated,
    # nothing executed. (Guard scoring of risky targets is covered by the
    # safety suite; here we test the loop's handling of a gated outcome.)
    class IrreversibleGate(DangerousActionGate):
        def classify(self, action, target=""):
            return "irreversible", 1.0

    class UntrustedGuard:
        """Always low confidence: forces the human-confirmation queue."""

        def score(self, subgoal):
            return 0.1

    plan = {"thought": "click the button",
            "steps": [{"verb": "click", "target": "#go"}]}
    mock = MockPlanner([plan])
    mock.start()
    cfg = planner_cfg.model_copy(update={"endpoint": mock.base_url})
    settings = Settings()
    settings.planner = cfg
    gate = IrreversibleGate(settings.safety, guard=UntrustedGuard())
    executor = ReflexExecutor(cdp=ep, gate=gate)
    planner = StrataPlanner(cfg)
    loop = ClosedLoop(planner, executor, settings=settings,
                      buffer=DomBuffer(), summarizer=DomSummarizer(ep),
                      log=SessionLog(session_dir))
    try:
        rejected = []

        def watcher():
            for _ in range(500):
                if gate.pending_confirmations():
                    rejected.append(gate.reject_next())
                    return
                time.sleep(0.01)

        t = threading.Thread(target=watcher, daemon=True)
        t.start()
        before = ep.read("#out")
        result = loop.run_turn("click the button")
        t.join(timeout=6)
        check("irreversible step queued for confirmation", len(rejected) == 1)
        check("rejected step did not run",
              not result.ok and bool(result.steps) and result.steps[0].gated,
              result.steps[0].detail if result.steps else "no steps")
        check("DOM unchanged by the rejected step", ep.read("#out") == before)
        loop.close()
        records = read_session(loop.log.path)
        check("gated step logged", any(
            r["event"] == "step_result" and r.get("gated") for r in records))
    finally:
        planner.close()
        mock.stop()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true",
                        help="log intended actions, inject no input")
    parser.add_argument("--planner-url", default=None,
                        help="real Strata endpoint (default: local mock planner)")
    parser.add_argument("--keep-session", action="store_true",
                        help="keep the JSONL session logs (default: temp dir)")
    args = parser.parse_args()

    if sys.platform != "win32":
        print("This smoke test must run on Windows (CDP + input hooks).")
        return 1

    session_dir = (Path("sessions") if args.keep_session
                   else Path(tempfile.mkdtemp(prefix="orbital-dive-loop-")))
    # API key from the environment only (never a CLI flag: argv is visible
    # in process listings and shell history). Blank values count as unset.
    # model_copy below preserves it when swapping in local mock endpoints.
    api_key = os.environ.get(ENV_PLANNER_API_KEY, "").strip() or None
    planner_cfg = PlannerConfig(
        endpoint=args.planner_url or MOCK_PLANNER_ENDPOINT,
        timeout=30.0, max_retries=0,
        api_key=SecretStr(api_key) if api_key else None)
    if args.planner_url:
        probe = StrataPlanner(planner_cfg)
        if not probe.health():
            print(f"Planner endpoint unreachable: {args.planner_url}")
            if not api_key:
                print(f"hint: if the server requires auth, set "
                      f"{ENV_PLANNER_API_KEY} in the environment and re-run")
            return 1
        probe.close()
        print(f"Using real planner: {args.planner_url}"
              + (" (API key configured)" if api_key else ""))

    try:
        with ScratchChrome() as chrome:
            ep = CDPEndpoint(chrome.ws_url)
            ep.connect()
            ep.call("Page.navigate", {"url": "data:text/html," + PAGE})
            time.sleep(1.0)
            check("test page loaded", len(ep.query("#go")) == 1)
            try:
                smoke_main_flow(ep, planner_cfg, session_dir, args.dry_run)
                if not args.dry_run:
                    smoke_budgets(ep, planner_cfg, session_dir)
                    smoke_emergency_stop(ep, planner_cfg, session_dir)
                    smoke_gate(ep, planner_cfg, session_dir)
            finally:
                ep.close()
    except RuntimeError as exc:
        print(f"FAIL: {exc}")
        return 1

    if FAILURES:
        print(f"FAIL: {len(FAILURES)} check(s): {', '.join(FAILURES)}")
        return 1
    print("All closed-loop smoke checks passed.")
    if not args.keep_session:
        print(f"(session logs in {session_dir}; pass --keep-session to keep them "
              f"under ./sessions)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
