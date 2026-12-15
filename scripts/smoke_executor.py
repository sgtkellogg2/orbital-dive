"""Manual smoke test for the Phase 3 executor on Windows (the real runtime).

Run on the Cockpit PC, NOT inside WSL:

    python scripts/smoke_executor.py                 # dry-run + live checks
    python scripts/smoke_executor.py --dry-run       # log only, no input
    python scripts/smoke_executor.py --launch-chrome # also CDP vs scratch Chrome
    python scripts/smoke_executor.py --cdp-port 9222 # CDP vs your own browser

What it does, in order:

  1. Dry-run: a small plan (click / type / scroll / wait / read) is logged
     through the reflex executor with dry_run=True; asserts nothing was
     executed and the safety gate still blocks irreversible verbs.
  2. SendInput live: moves the cursor to a known point, types into a
     scratch Notepad window it opens itself, and reads the text back via
     UIA to prove the keystrokes landed. Closes the window without saving.
  3. UIA live: finds the Notepad edit control by class, reads its value,
     and takes a bounded tree snapshot of the foreground window.
  4. CDP live (with --cdp-port or --launch-chrome): connects to a browser
     with remote debugging enabled, opens a data: page with a button and
     an input, clicks/types through CDP and reads the DOM result back.
     --launch-chrome starts a scratch headless Chrome on a free port with
     a throwaway profile and closes it afterwards.

Exit code 0 = every enabled check passed. The script never touches files
outside its own scratch Notepad window and the optional browser tab.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from orbital_dive.executor import (
    CDPEndpoint,
    ReflexExecutor,
    SendInputLayer,
    Subgoal,
    UIABackend,
    list_targets,
)
from orbital_dive.safety.gate import DangerousActionGate

FAILURES: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    if not ok:
        FAILURES.append(name)


def smoke_dry_run() -> None:
    print("1. Dry-run plan (nothing executes):")
    executed = []

    class SpyInput(SendInputLayer):
        def click(self, x, y, button="left"):
            executed.append(("click", x, y))

        def type_text(self, text):
            executed.append(("type", text))

    ex = ReflexExecutor(uia=UIABackend(), input_layer=SpyInput(), dry_run=True)
    plan = [
        Subgoal("click", "Save button"),
        Subgoal("type", "Search box", "orbital dive"),
        Subgoal("scroll", "Results list", "2"),
        Subgoal("wait", "dialog", "0"),
        Subgoal("read", "Status label"),
    ]
    results = ex.execute_plan(plan)
    check("dry-run plan succeeds", all(r.ok and r.dry_run for r in results),
          f"{len(results)} steps logged")
    check("dry-run executed nothing", executed == [])
    blocked = ex.execute_detailed(Subgoal("delete", "invoice.pdf"))
    check("gate blocks irreversible even in dry-run",
          not blocked.ok and blocked.gated)


def smoke_sendinput_and_uia() -> None:
    print("2. SendInput + UIA live (scratch Notepad):")
    import ctypes
    import ctypes.wintypes

    import uiautomation as auto

    proc = subprocess.Popen(["notepad.exe"])
    time.sleep(1.5)
    uia = UIABackend(search_timeout=3.0)
    layer = SendInputLayer()
    try:
        window = auto.WindowControl(searchDepth=2, SubName="Notepad")
        check("Notepad window found", window.Exists(maxSearchSeconds=5))
        # Focus the window before sending any input. SetFocus alone works
        # from interactive and interop sessions; no foreground assertion —
        # SetForegroundWindow is refused from background sessions and the
        # real invariant is that keystrokes land in the editor (checked
        # below via UIA read-back).
        window.SetFocus()
        time.sleep(0.4)

        # Windows 11 Notepad hosts a RichEditD2D DocumentControl; classic
        # Notepad uses an Edit control. Accept either.
        edit = auto.EditControl(searchFromControl=window, searchDepth=8)
        if not edit.Exists(maxSearchSeconds=2):
            edit = auto.DocumentControl(searchFromControl=window, searchDepth=8)
        check("editor control found", edit.Exists(maxSearchSeconds=2),
              edit.ControlTypeName)
        rect = edit.BoundingRectangle
        cx, cy = rect.xcenter(), rect.ycenter()
        layer.move_to(cx, cy)
        time.sleep(0.2)
        pt = ctypes.wintypes.POINT()
        ctypes.windll.user32.GetCursorPos(ctypes.byref(pt))
        check("cursor moved to target", abs(pt.x - cx) <= 2 and abs(pt.y - cy) <= 2,
              f"({pt.x},{pt.y}) vs ({cx},{cy})")
        layer.click(cx, cy)
        time.sleep(0.2)

        marker = "orbital-dive T-1546 smoke 123"
        layer.type_text(marker)
        time.sleep(0.5)
        text = uia.read(edit)
        check("typed text landed (UIA read-back)", marker in text,
              repr(text[:60]))

        # UIA find by name and by class (real class of the editor).
        info = uia.find(edit.ClassName and f"class:{edit.ClassName}" or "Text editor")
        check("UIA find by class returns info", info is not None,
              info.control_type if info else "none")
        snap = uia.tree_snapshot(max_depth=3, max_nodes=60)
        check("tree snapshot is non-empty text", len(snap) > 0,
              f"{len(snap.splitlines())} lines")

        # reflex end-to-end: type through the executor into the same editor
        ex = ReflexExecutor(uia=uia, input_layer=layer)
        ok = ex.execute(Subgoal("type", f"class:{edit.ClassName}", " via-reflex"))
        time.sleep(0.3)
        after = uia.read(edit)
        check("reflex type step landed", ok and "via-reflex" in after,
              repr(after[-40:]))

        # gate: irreversible verb must not execute
        blocked = ex.execute_detailed(Subgoal("delete", "everything"))
        check("gate blocks delete through reflex", not blocked.ok and blocked.gated)
    finally:
        # close without saving: Alt+F4 then "Don't Save" if prompted
        try:
            auto.SendKeys("{Alt}({F4})", waitTime=0.5)
            dont_save = auto.ButtonControl(searchDepth=6, SubName="Don't Save")
            if dont_save.Exists(maxSearchSeconds=1.5):
                dont_save.Click()
            else:
                no_btn = auto.ButtonControl(searchDepth=6, Name="No")
                if no_btn.Exists(maxSearchSeconds=0.5):
                    no_btn.Click()
        except Exception:
            pass
        time.sleep(0.5)
        if proc.poll() is None:
            proc.terminate()
        print("  Notepad closed (nothing saved).")


def smoke_cdp(port: int) -> None:
    print(f"3. CDP live (browser debug port {port}):")
    try:
        targets = [t for t in list_targets("127.0.0.1", port)
                   if t.get("type") == "page"]
    except Exception as exc:
        check("browser /json/list reachable", False, str(exc))
        return
    check("browser /json/list reachable", True, f"{len(targets)} page targets")
    if not targets:
        check("page target available", False)
        return
    ep = CDPEndpoint(targets[0]["webSocketDebuggerUrl"])
    try:
        ep.connect()
        check("WebSocket connected", True)
        # build our own test page in the tab
        page = (
            "<html><body><input id='q' value=''>"
            "<button id='go' onclick=\"document.getElementById('out')"
            ".textContent = 'clicked:' + document.getElementById('q').value\">"
            "Go</button><div id='out'></div></body></html>"
        )
        ep.call("Page.navigate", {"url": "data:text/html," + page})
        time.sleep(1.0)
        check("query finds button", len(ep.query("#go")) == 1)
        check("type into input", ep.type_text("#q", "hello-cdp"))
        check("click button", ep.click("#go"))
        time.sleep(0.3)
        out = ep.read("#out")
        check("DOM reflects click+type", out == "clicked:hello-cdp", repr(out))
        snap = ep.tree_snapshot(max_nodes=50)
        check("DOM snapshot non-empty", "input#q" in snap, f"{len(snap)} chars")
        # reflex through CDP with a selector target
        ex = ReflexExecutor(cdp=ep)
        r = ex.execute_detailed(Subgoal("read", "#out"))
        check("reflex read via CDP", r.ok and r.backend == "cdp"
              and r.detail == "clicked:hello-cdp")
    finally:
        ep.close()


def _with_scratch_chrome(fn) -> None:
    """Launch a scratch headless Chrome with CDP, run fn(port), close it.

    Uses a throwaway profile under %TEMP% so the user's real browser
    profile is never touched; the process is terminated afterwards.
    """
    import os
    import socket
    import tempfile

    candidates = [
        os.path.join(os.environ.get("PROGRAMFILES", r"C:\Program Files"),
                     "Google", "Chrome", "Application", "chrome.exe"),
        os.path.join(os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)"),
                     "Google", "Chrome", "Application", "chrome.exe"),
        os.path.join(os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)"),
                     "Microsoft", "Edge", "Application", "msedge.exe"),
    ]
    browser = next((p for p in candidates if os.path.exists(p)), None)
    if browser is None:
        check("Chrome/Edge installed for --launch-chrome", False,
              "install Chrome or pass --cdp-port to a running browser")
        return
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    profile = tempfile.mkdtemp(prefix="orbital-dive-cdp-")
    proc = subprocess.Popen([
        browser, "--headless=new", f"--remote-debugging-port={port}",
        f"--user-data-dir={profile}", "--no-first-run",
        "--no-default-browser-check", "about:blank",
    ])
    try:
        time.sleep(3.0)
        fn(port)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true",
                        help="only run the dry-run checks (no input at all)")
    parser.add_argument("--cdp-port", type=int, default=None,
                        help="browser remote-debugging port to exercise CDP")
    parser.add_argument("--launch-chrome", action="store_true",
                        help="launch a scratch headless Chrome with CDP on a "
                             "free port, run the CDP checks, then close it")
    args = parser.parse_args()

    if sys.platform != "win32":
        print("This smoke test must run on Windows (UIA / SendInput).")
        return 1

    smoke_dry_run()
    if not args.dry_run:
        smoke_sendinput_and_uia()
        if args.cdp_port:
            smoke_cdp(args.cdp_port)
        elif args.launch_chrome:
            _with_scratch_chrome(smoke_cdp)

    if FAILURES:
        print(f"FAIL: {len(FAILURES)} check(s): {', '.join(FAILURES)}")
        return 1
    print("All executor smoke checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
