"""Smoke test the Strata planner client against a configurable base URL.

Runs anywhere (no Windows APIs, no hosted services). Point it at the lab's
OpenAI-compatible server, e.g. on the Cockpit PC:

    python scripts/smoke_planner.py --base-url http://192.168.1.212:8080/v1
    python scripts/smoke_planner.py --base-url http://localhost:8080/v1 --model planner

If the endpoint requires an API key, export it first (the key is read from
the environment only — never passed on the command line, logged or echoed):

    export ORBITAL_PLANNER_API_KEY=...        # bash / WSL
    $env:ORBITAL_PLANNER_API_KEY = "..."      # PowerShell

Checks, in order: /models reachability, a non-streaming control turn
(reasoning off), token streaming, and structured action output parsed
into reflex-executor subgoals. Exit code 0 = all checks passed.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pydantic import SecretStr

from orbital_dive.config import ENV_PLANNER_API_KEY, PlannerConfig
from orbital_dive.planner.strata_client import PlannerError, StrataPlanner

CONTEXT = (
    "Screen summary: a text editor is open with unsaved changes; a Save "
    "button is visible in the toolbar. Delta event: cursor moved to the "
    "toolbar. What should the agent do next?"
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://192.168.1.212:8080/v1",
                        help="OpenAI-compatible base URL of the local planner server")
    parser.add_argument("--model", default="planner")
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--reasoning", action="store_true",
                        help="allow reasoning (default: off for control turns)")
    args = parser.parse_args()

    # API key from the environment only (never a CLI flag: argv is visible
    # in process listings and shell history). Blank values count as unset.
    api_key = os.environ.get(ENV_PLANNER_API_KEY, "").strip() or None
    cfg = PlannerConfig(endpoint=args.base_url, model=args.model,
                        timeout=args.timeout, reasoning=args.reasoning,
                        api_key=SecretStr(api_key) if api_key else None)
    failures = 0
    with StrataPlanner(cfg) as planner:
        print(f"[1/4] health: GET {args.base_url}/models"
              + (" (API key configured)" if api_key else ""))
        if planner.health():
            print("      OK")
        else:
            print("      FAIL: endpoint not reachable")
            if not api_key:
                print(f"      hint: if the server requires auth, set "
                      f"{ENV_PLANNER_API_KEY} in the environment and re-run")
            return 1

        print("[2/4] decide (non-streaming, reasoning "
              f"{'on' if args.reasoning else 'off'})")
        t0 = time.monotonic()
        try:
            text = planner.decide(CONTEXT)
            print(f"      OK in {time.monotonic() - t0:.2f}s: {text[:120]!r}")
        except PlannerError as exc:
            print(f"      FAIL: {exc}")
            failures += 1

        print("[3/4] stream_decide (tokens as they arrive)")
        t0 = time.monotonic()
        first_token_at = None
        tokens = 0
        try:
            for _token in planner.stream_decide(CONTEXT):
                if first_token_at is None:
                    first_token_at = time.monotonic() - t0
                tokens += 1
            if tokens == 0:
                raise PlannerError("stream produced no tokens")
            print(f"      OK: {tokens} tokens, first after {first_token_at:.2f}s, "
                  f"total {time.monotonic() - t0:.2f}s")
        except PlannerError as exc:
            print(f"      FAIL: {exc}")
            failures += 1

        print("[4/4] plan_actions (structured steps for the reflex executor)")
        try:
            plan = planner.plan_actions(CONTEXT)
            subgoals = plan.to_subgoals()
            if not subgoals:
                raise PlannerError("plan contained no steps")
            print(f"      OK: thought={plan.thought!r}")
            for sg in subgoals:
                print(f"        - {sg.verb} {sg.target!r} value={sg.value!r}")
        except PlannerError as exc:
            print(f"      FAIL: {exc}")
            failures += 1

    if failures:
        print(f"SMOKE FAILED: {failures} check(s) failed")
        return 1
    print("SMOKE PASSED: all 4 checks OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())