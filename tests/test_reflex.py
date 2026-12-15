"""Reflex executor tests: pure Python fakes, run on any platform.

Covers the control-surface hierarchy (UIA > DOM/CDP > pixels), the safety
gate on every action, dry-run logging without execution, cancel between
micro-steps, and the per-verb dispatch surface.
"""

import logging
import threading
import time

import pytest

from orbital_dive.config import SafetyConfig
from orbital_dive.executor.reflex import ActionResult, ReflexExecutor, Subgoal
from orbital_dive.safety.gate import DangerousActionGate, Verdict
from orbital_dive.safety.input_priority import InputPriorityHook


class FakeUIA:
    """Records calls; configurable success per verb."""

    def __init__(self, *, click_ok=True, type_ok=True, scroll_ok=True,
                 find_info=None, read_text=""):
        self.calls = []
        self.click_ok = click_ok
        self.type_ok = type_ok
        self.scroll_ok = scroll_ok
        self.find_info = find_info
        self.read_text = read_text

    def find(self, name, **kw):
        self.calls.append(("find", name))
        return self.find_info

    def click(self, element, *, input_layer=None):
        self.calls.append(("click", element))
        return self.click_ok

    def type_text(self, element, text, *, input_layer=None, append=False):
        self.calls.append(("type", element, text))
        return self.type_ok

    def scroll(self, element, amount, *, input_layer=None):
        self.calls.append(("scroll", element, amount))
        return self.scroll_ok

    def read(self, element):
        self.calls.append(("read", element))
        return self.read_text


class FakeCDP:
    def __init__(self, *, click_ok=True, type_ok=True, scroll_ok=True,
                 read_text=""):
        self.calls = []
        self.click_ok = click_ok
        self.type_ok = type_ok
        self.scroll_ok = scroll_ok
        self.read_text = read_text

    def click(self, selector):
        self.calls.append(("click", selector))
        return self.click_ok

    def type_text(self, selector, text, *, append=False):
        self.calls.append(("type", selector, text))
        return self.type_ok

    def scroll(self, selector, amount):
        self.calls.append(("scroll", selector, amount))
        return self.scroll_ok

    def read(self, selector):
        self.calls.append(("read", selector))
        return self.read_text


class FakeInput:
    def __init__(self):
        self.calls = []

    def click(self, x, y, button="left"):
        self.calls.append(("click", x, y))

    def type_text(self, text):
        self.calls.append(("type", text))

    def scroll(self, amount, *, x=None, y=None):
        self.calls.append(("scroll", amount, x, y))

    def move_to(self, x, y):
        self.calls.append(("move", x, y))


class FakeBounds:
    """Stand-in for uia.ElementInfo with a center."""

    def __init__(self, x, y):
        self.center = (x, y)


def make_executor(**kw):
    uia = kw.pop("uia", FakeUIA())
    cdp = kw.pop("cdp", FakeCDP())
    inp = kw.pop("input_layer", FakeInput())
    return ReflexExecutor(uia=uia, cdp=cdp, input_layer=inp, **kw), uia, cdp, inp


# -- hierarchy ------------------------------------------------------------------


def test_native_name_goes_to_uia_first():
    ex, uia, cdp, inp = make_executor()
    result = ex.execute_detailed(Subgoal("click", "Save button"))
    assert result.ok and result.backend == "uia"
    assert uia.calls == [("click", "Save button")]
    assert cdp.calls == [] and inp.calls == []


def test_css_selector_goes_to_cdp_first():
    ex, uia, cdp, inp = make_executor()
    for selector in ("#save", ".btn-primary", "button[type=submit]", "body"):
        result = ex.execute_detailed(Subgoal("click", selector))
        assert result.ok and result.backend == "cdp", selector
    assert all(c[0] == "click" for c in cdp.calls)
    assert uia.calls == []


def test_coordinate_target_goes_straight_to_pixels():
    ex, uia, cdp, inp = make_executor()
    result = ex.execute_detailed(Subgoal("click", "120, 340"))
    assert result.ok and result.backend == "pixels"
    assert inp.calls == [("click", 120, 340)]
    assert uia.calls == [] and cdp.calls == []


def test_cdp_miss_falls_through_to_uia_then_pixels():
    ex, uia, cdp, inp = make_executor(cdp=FakeCDP(click_ok=False),
                                      uia=FakeUIA(click_ok=False,
                                                  find_info=FakeBounds(50, 60)))
    result = ex.execute_detailed(Subgoal("click", "#missing"))
    assert result.ok and result.backend == "pixels"
    assert ("click", "#missing") in cdp.calls
    assert ("click", "#missing") in uia.calls
    assert inp.calls == [("click", 50, 60)]


def test_uia_miss_on_selector_tries_cdp():
    ex, uia, cdp, inp = make_executor(uia=FakeUIA(click_ok=False))
    result = ex.execute_detailed(Subgoal("click", "#save"))
    assert result.ok and result.backend == "cdp"


def test_all_backends_miss_reports_failure():
    ex, uia, cdp, inp = make_executor(uia=FakeUIA(click_ok=False, find_info=None),
                                      cdp=FakeCDP(click_ok=False))
    result = ex.execute_detailed(Subgoal("click", "Nowhere"))
    assert not result.ok
    assert "not found" in result.detail


def test_no_backends_available():
    ex = ReflexExecutor()
    result = ex.execute_detailed(Subgoal("click", "Save"))
    assert not result.ok and "no backend" in result.detail


def test_pixels_without_input_layer_fails_cleanly():
    ex = ReflexExecutor(uia=FakeUIA(click_ok=False))
    result = ex.execute_detailed(Subgoal("click", "10,20"))
    assert not result.ok


# -- verbs ------------------------------------------------------------------------


def test_type_dispatches_value_to_uia():
    ex, uia, cdp, inp = make_executor()
    assert ex.execute(Subgoal("type", "Search box", "orbital dive"))
    assert uia.calls == [("type", "Search box", "orbital dive")]


def test_type_selector_uses_cdp():
    ex, uia, cdp, inp = make_executor()
    assert ex.execute(Subgoal("type", "input[name=q]", "hello"))
    assert cdp.calls == [("type", "input[name=q]", "hello")]


def test_type_coordinates_clicks_then_types():
    ex, uia, cdp, inp = make_executor()
    assert ex.execute(Subgoal("type", "100,200", "hi"))
    assert inp.calls == [("click", 100, 200), ("type", "hi")]


def test_scroll_parses_amount_and_defaults():
    ex, uia, cdp, inp = make_executor()
    assert ex.execute(Subgoal("scroll", "Results list", "5"))
    assert uia.calls == [("scroll", "Results list", 5)]
    assert ex.execute(Subgoal("scroll", "Results list"))
    assert uia.calls[-1] == ("scroll", "Results list", 3)  # default


def test_scroll_pixels_inverts_wheel_sign():
    ex, uia, cdp, inp = make_executor()
    assert ex.execute(Subgoal("scroll", "10,20", "2"))
    assert inp.calls == [("scroll", -2, 10, 20)]


def test_wait_sleeps_and_succeeds():
    ex, uia, cdp, inp = make_executor()
    result = ex.execute_detailed(Subgoal("wait", "dialog", "0.05"))
    assert result.ok and result.backend == "none"
    assert uia.calls == [] and cdp.calls == [] and inp.calls == []


def test_read_prefers_cdp_for_selectors_and_uia_for_names():
    ex, uia, cdp, inp = make_executor(cdp=FakeCDP(read_text="page text"),
                                      uia=FakeUIA(read_text="native text"))
    r1 = ex.execute_detailed(Subgoal("read", "#status"))
    assert r1.ok and r1.backend == "cdp" and r1.detail == "page text"
    r2 = ex.execute_detailed(Subgoal("read", "Status label"))
    assert r2.ok and r2.backend == "uia" and r2.detail == "native text"


def test_read_nothing_found():
    ex, uia, cdp, inp = make_executor()
    result = ex.execute_detailed(Subgoal("read", "Ghost"))
    assert not result.ok


def test_unknown_verb_fails():
    ex, uia, cdp, inp = make_executor()
    result = ex.execute_detailed(Subgoal("format-drive", "C:"))
    assert not result.ok and "unknown verb" in result.detail


def test_backend_exception_is_contained():
    class ExplodingUIA(FakeUIA):
        def click(self, element, *, input_layer=None):
            raise OSError("COM died")

    ex, uia, cdp, inp = make_executor(uia=ExplodingUIA())
    result = ex.execute_detailed(Subgoal("click", "Save"))
    assert not result.ok and "OSError" in result.detail


# -- safety gate --------------------------------------------------------------------


def fast_gate(**cfg_kwargs) -> DangerousActionGate:
    """Real gate with a fake clock/sleep so preview pauses are instant."""
    now = [1000.0]

    def fake_sleep(dt):
        now[0] += dt

    return DangerousActionGate(
        SafetyConfig(**cfg_kwargs),
        hook=InputPriorityHook(idle_seconds=SafetyConfig().user_idle_seconds,
                               clock=lambda: now[0]),
        clock=lambda: now[0], sleep=fake_sleep, poll_interval=0.05)


def test_gate_blocks_irreversible_before_any_backend_call():
    # 'delete invoice 2847' trips the money signal: guard score < 0.6, so
    # it queues for human confirmation. Reject it -> gated, nothing ran.
    gate = fast_gate()
    ex, uia, cdp, inp = make_executor(gate=gate)
    results = []
    t = threading.Thread(target=lambda: results.append(
        ex.execute_detailed(Subgoal("delete", "invoice 2847"))))
    t.start()
    for _ in range(200):
        if gate.pending_confirmations():
            break
        time.sleep(0.01)
    assert gate.pending_confirmations(), "risky step must queue for confirmation"
    gate.reject_next()
    t.join(timeout=5)
    result = results[0]
    assert not result.ok and result.gated
    assert uia.calls == [] and cdp.calls == [] and inp.calls == []
    assert "safety gate" in result.detail


def test_gate_preview_pause_happens_then_executes():
    # 'click' on a button named "Delete draft" is reversible as a verb but
    # risky by target: guard-scored (0.7 >= 0.6), no queue, no preview —
    # it executes. The irreversible-verb preview path is covered by
    # test_gate.py::test_irreversible_runs_after_preview_elapses.
    gate = fast_gate()
    ex, uia, cdp, inp = make_executor(gate=gate)
    result = ex.execute_detailed(Subgoal("click", "Delete draft button"))
    assert result.ok and not result.gated
    assert result.backend == "uia"  # dispatched after the gate cleared it
    assert uia.calls == [("click", "Delete draft button")]
    assert inp.calls == []


def test_kill_during_preview_blocks_step():
    # Force the preview path for a reversible verb by classifying it
    # irreversible; the kill chord during the pause must block the step.
    class PreviewGate(DangerousActionGate):
        def classify(self, action, target=""):
            return "irreversible", 1.0

    now = [1000.0]

    def fake_sleep(dt):
        now[0] += dt

    gate = PreviewGate(
        SafetyConfig(),
        hook=InputPriorityHook(clock=lambda: now[0]),
        clock=lambda: now[0], sleep=fake_sleep, poll_interval=0.05)
    original_sleep = gate._sleep

    def sleep_then_kill(dt):
        original_sleep(dt)
        for vk in (0x11, 0x12, 0x4B):  # Ctrl+Alt+K
            gate.hook.note_input(vk)

    gate._sleep = sleep_then_kill
    ex, uia, cdp, inp = make_executor(gate=gate)
    result = ex.execute_detailed(Subgoal("click", "Save button"))
    assert not result.ok and result.gated
    assert uia.calls == [] and cdp.calls == [] and inp.calls == []


def test_gate_subclass_can_allow_on_second_check():
    class ConfirmingGate:
        """Check-only gate (no run()): exercises the legacy preview path."""

        def __init__(self):
            self.checks = 0

        def check(self, action, target):
            self.checks += 1
            if self.checks > 1:
                return Verdict(allowed=True)
            return Verdict(allowed=False, reason="preview", preview_seconds=0.01)

    gate = ConfirmingGate()
    ex, uia, cdp, inp = make_executor(gate=gate)
    # first attempt blocked (preview shown); a later attempt the gate allows
    assert not ex.execute(Subgoal("delete", "file"))
    assert ex.execute(Subgoal("click", "file"))
    assert gate.checks == 2


def test_custom_gate_allows_everything():
    class OpenGate:
        def check(self, action, target):
            return Verdict(allowed=True)

    ex, uia, cdp, inp = make_executor(gate=OpenGate())
    assert ex.execute(Subgoal("click", "file"))
    assert uia.calls == [("click", "file")]


def test_cancel_between_micro_steps_stops_plan():
    flag = {"cancel": False}
    ex, uia, cdp, inp = make_executor(cancel=lambda: flag["cancel"])

    def observer(result):
        flag["cancel"] = True  # human hits cancel after the first step

    ex.on_action = observer
    out = ex.execute_plan([Subgoal("click", "A"), Subgoal("click", "B")])
    # first step ran; second was cancelled before touching any backend
    assert len(out) == 2 and out[0].ok
    assert not out[1].ok and "cancelled" in out[1].detail
    assert uia.calls == [("click", "A")]


def test_cancel_before_execute_blocks():
    ex, uia, cdp, inp = make_executor(cancel=lambda: True)
    result = ex.execute_detailed(Subgoal("click", "A"))
    assert not result.ok and "cancelled" in result.detail
    assert uia.calls == []


def test_cancel_during_wait():
    flag = {"cancel": False}
    ex, uia, cdp, inp = make_executor(cancel=lambda: flag["cancel"])

    import threading
    timer = threading.Timer(0.02, lambda: flag.update(cancel=True))
    timer.start()
    result = ex.execute_detailed(Subgoal("wait", "x", "5"))
    timer.join()
    assert not result.ok and "cancelled" in result.detail


# -- dry run ---------------------------------------------------------------------------


def test_dry_run_logs_and_executes_nothing(caplog):
    ex, uia, cdp, inp = make_executor(dry_run=True)
    with caplog.at_level(logging.INFO, logger="orbital_dive.executor.reflex"):
        result = ex.execute_detailed(Subgoal("click", "Save button"))
    assert result.ok and result.dry_run and result.backend == "uia"
    assert uia.calls == [] and cdp.calls == [] and inp.calls == []
    assert "[dry-run]" in caplog.text and "Save button" in caplog.text


def test_dry_run_still_respects_gate():
    ex, uia, cdp, inp = make_executor(dry_run=True)
    result = ex.execute_detailed(Subgoal("delete", "file"))
    assert not result.ok and result.gated and not result.dry_run


def test_dry_run_plan_reports_backends_for_each_step():
    ex, uia, cdp, inp = make_executor(dry_run=True)
    out = ex.execute_plan([
        Subgoal("click", "Save"),
        Subgoal("type", "#q", "hi"),
        Subgoal("click", "5,6"),
        Subgoal("wait", "x", "0"),
    ])
    assert [r.backend for r in out] == ["uia", "cdp", "pixels", "none"]
    assert all(r.dry_run and r.ok for r in out)
    assert uia.calls == [] and cdp.calls == [] and inp.calls == []


# -- result plumbing ----------------------------------------------------------------------


def test_last_result_and_observer_hook():
    seen = []
    ex, uia, cdp, inp = make_executor(on_action=seen.append)
    ex.execute(Subgoal("click", "OK"))
    assert ex.last_result is seen[-1]
    assert isinstance(seen[-1], ActionResult) and seen[-1].ok


def test_observer_exception_does_not_break_execution():
    def bad_observer(result):
        raise ValueError("observer bug")

    ex, uia, cdp, inp = make_executor(on_action=bad_observer)
    assert ex.execute(Subgoal("click", "OK"))


def test_execute_plan_stops_on_first_failure():
    ex, uia, cdp, inp = make_executor(uia=FakeUIA(click_ok=False))
    out = ex.execute_plan([Subgoal("click", "A"), Subgoal("click", "B")])
    assert len(out) == 1 and not out[0].ok
