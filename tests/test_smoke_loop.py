"""smoke_loop.py main-flow checks, runnable on any platform (T-1563 rework).

The live lab run (T-1565) showed the real Strata planner correctly plans
3 steps for the smoke page while the scripted mock always plans 4; the
main flow must not hardcode the mock's step count when --planner-url is
used. These tests drive smoke_main_flow with a fake CDP page and a local
OpenAI-compatible mock served at an explicit endpoint (exactly what
--planner-url does), so the plan-agnostic path is covered without
Windows, Chrome or the lab.
"""

import importlib.util
from pathlib import Path

import pytest

from orbital_dive.config import PlannerConfig

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "smoke_loop.py"
_spec = importlib.util.spec_from_file_location("smoke_loop_under_test", _SCRIPT)
assert _spec is not None and _spec.loader is not None
smoke = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(smoke)


class FakePageCDP:
    """The smoke's test page (input#q + button#go + output#out) as a fake
    CDP endpoint: typing sets the input value, clicking Go writes
    'clicked:<value>' into #out — the same contract DomSummarizer and
    the reflex executor use against real Chrome."""

    def __init__(self, *, click_works=True):
        self.q = ""
        self.out = ""
        self.click_works = click_works

    def type_text(self, selector, text, *, append=False):
        if selector == "#q":
            self.q = text
        return True

    def click(self, selector):
        if selector == "#go" and self.click_works:
            self.out = "clicked:" + self.q
        return True

    def read(self, selector):
        return {"#out": self.out, "#q": self.q}.get(selector, "")

    def _evaluate(self, expr):  # DomSummarizer reads input#q's value
        return self.q


@pytest.fixture(autouse=True)
def _reset_failures():
    smoke.FAILURES.clear()
    yield
    smoke.FAILURES.clear()


def _three_step_plan():
    # What the real lab Strata planner answers for this page (T-1565).
    return {"thought": "Type the marker, click Go, read the result.",
            "steps": [
                {"verb": "type", "target": "#q", "value": "orbital-loop"},
                {"verb": "click", "target": "#go"},
                {"verb": "read", "target": "#out"},
            ]}


def test_real_planner_path_is_plan_agnostic(tmp_path):
    """Explicit endpoint (--planner-url) + a 3-step plan: every check
    passes — completion and the verified DOM effect, not a step count."""
    mock = smoke.MockPlanner([_three_step_plan()])
    mock.start()
    try:
        cfg = PlannerConfig(endpoint=mock.base_url, timeout=5.0,
                            max_retries=0)
        smoke.smoke_main_flow(FakePageCDP(), cfg, tmp_path, dry_run=False)
    finally:
        mock.stop()
    assert smoke.FAILURES == []


def test_real_planner_path_still_requires_the_dom_effect(tmp_path):
    """Plan-agnostic must not weaken verification: if the actions leave
    no effect in the DOM, the main flow still fails."""
    mock = smoke.MockPlanner([_three_step_plan()])
    mock.start()
    try:
        cfg = PlannerConfig(endpoint=mock.base_url, timeout=5.0,
                            max_retries=0)
        smoke.smoke_main_flow(FakePageCDP(click_works=False), cfg, tmp_path,
                              dry_run=False)
    finally:
        mock.stop()
    assert "DOM reflects the actions (re-observe verified)" in smoke.FAILURES


def test_mock_path_still_asserts_the_scripted_four_steps(tmp_path):
    """Without --planner-url the scripted mock's exact 4-step plan is
    still asserted (dry-run keeps it platform-free)."""
    cfg = PlannerConfig(endpoint=smoke.MOCK_PLANNER_ENDPOINT, timeout=5.0,
                        max_retries=0)
    smoke.smoke_main_flow(FakePageCDP(), cfg, tmp_path, dry_run=True)
    assert smoke.FAILURES == []
