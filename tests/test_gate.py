"""Gate tests: classification, preview pause, confirmation queue, kill.

All timing is fake (injectable clock/sleep), so the suite runs instantly
on any platform. The overlay is a recording stub with the OverlayLayer
preview/caption surface; the hook is driven via note_input().
"""

import threading

import pytest

from orbital_dive.config import SafetyConfig
from orbital_dive.executor.reflex import ReflexExecutor, Subgoal
from orbital_dive.overlay.scene import OverlayScene
from orbital_dive.safety.gate import DangerousActionGate, gated_micro_steps
from orbital_dive.safety.input_priority import DEFAULT_KILL_HOTKEY, InputPriorityHook


class RecordingOverlay:
    """OverlayLayer-compatible stub that records calls."""

    def __init__(self):
        self.events = []
        self.scene = OverlayScene()

    def preview(self, text, seconds, *, x=None, y=None):
        self.events.append(("preview", text, seconds))
        self.scene.set_preview(text, seconds, x=x, y=y)

    def clear_preview(self):
        self.events.append(("clear_preview",))
        self.scene.clear_preview()

    def caption(self, text, *, ttl=None):
        self.events.append(("caption", text))

    def clear_caption(self):
        self.events.append(("clear_caption",))


def make_gate(t0=1000.0, **cfg_kwargs):
    """Gate with fake clock/sleep; returns (gate, now-holder, overlay)."""
    now = [t0]
    overlay = RecordingOverlay()
    cfg = SafetyConfig(**cfg_kwargs)
    hook = InputPriorityHook(idle_seconds=cfg.user_idle_seconds, clock=lambda: now[0])

    def fake_sleep(dt):
        now[0] += dt

    gate = DangerousActionGate(cfg, overlay=overlay, hook=hook,
                               clock=lambda: now[0], sleep=fake_sleep,
                               poll_interval=0.05)
    return gate, now, overlay


def fire_kill(hook):
    for vk in DEFAULT_KILL_HOTKEY:
        hook.note_input(vk)


# -- classification -----------------------------------------------------------


@pytest.mark.parametrize("verb", ["delete", "send", "pay", "publish", "overwrite", "install"])
def test_irreversible_verbs_blocked_with_preview(verb):
    gate, _, _ = make_gate()
    v = gate.check(f"{verb} thing", "target")
    assert v.allowed is False
    assert v.preview_seconds == 3.0
    assert "irreversible" in v.reason


@pytest.mark.parametrize("alias,canonical", [
    ("remove", "delete"), ("erase", "delete"), ("uninstall", "install"),
    ("submit", "send"), ("purchase", "pay"), ("transfer", "pay"),
])
def test_aliases_classify_as_irreversible(alias, canonical):
    gate, _, _ = make_gate()
    assert gate.check(f"{alias} x", "y").allowed is False


def test_reversible_actions_pass():
    gate, _, _ = make_gate()
    for action in ("click button", "type text", "scroll down", "wait", "read page"):
        assert gate.check(action, "ok").allowed is True


def test_risky_target_flagged_but_allowed():
    gate, _, _ = make_gate()
    v = gate.check("click button", "Delete account permanently")
    assert v.allowed is True
    assert v.risk >= 0.5
    assert "risky" in v.reason


def test_check_is_case_insensitive():
    gate, _, _ = make_gate()
    assert gate.check("DELETE FILE", "x").allowed is False
    assert gate.check("", "").allowed is True


# -- preview pause --------------------------------------------------------------


def test_irreversible_runs_after_preview_elapses():
    gate, now, overlay = make_gate()
    ran = []
    # 'overwrite' of a plain file scores 0.65 under the heuristic guard
    # (>= 0.6): preview path, no confirmation queue. Riskier targets
    # (money, credentials) queue instead — tested further below.
    outcome = gate.run(Subgoal("overwrite", "notes.txt"), lambda s: ran.append(s) or True)
    assert outcome.executed and not outcome.cancelled
    assert len(ran) == 1
    assert now[0] == pytest.approx(1003.0, abs=0.06)  # 3s preview waited
    kinds = [e[0] for e in overlay.events]
    assert kinds[0] == "preview" and "clear_preview" in kinds
    assert "notes.txt" in overlay.events[0][1]
    assert overlay.scene.preview is None  # bubble cleared afterwards


def test_user_input_during_preview_cancels():
    gate, now, overlay = make_gate()
    original_sleep = gate._sleep

    def sleep_then_type(dt):
        original_sleep(dt)
        if now[0] >= 1001.0:
            gate.hook.note_input(0x41)  # human starts typing mid-preview

    gate._sleep = sleep_then_type
    ran = []
    outcome = gate.run(Subgoal("overwrite", "report.docx"), lambda s: ran.append(s) or True)
    assert not outcome.executed and outcome.cancelled
    assert ran == []
    assert "user input" in outcome.detail
    assert overlay.scene.preview is None


def test_kill_during_preview_stops():
    gate, now, _ = make_gate()
    original_sleep = gate._sleep

    def sleep_then_kill(dt):
        original_sleep(dt)
        if now[0] >= 1000.5:
            fire_kill(gate.hook)

    gate._sleep = sleep_then_kill
    outcome = gate.run(Subgoal("overwrite", "vendor.db"), lambda s: True)
    assert outcome.killed and not outcome.executed


def test_preview_cancel_disabled_by_config():
    gate, now, _ = make_gate(cancel_on_user_input=False)
    original_sleep = gate._sleep

    def sleep_then_type(dt):
        original_sleep(dt)
        gate.hook.note_input(0x41)

    gate._sleep = sleep_then_type
    # pause_on_user_input would still yield after preview; disable both
    gate.cfg.pause_on_user_input = False
    outcome = gate.run(Subgoal("overwrite", "file"), lambda s: True)
    assert outcome.executed


def test_no_overlay_still_gates():
    gate, now, _ = make_gate()
    gate.overlay = None
    outcome = gate.run(Subgoal("overwrite", "file"), lambda s: True)
    assert outcome.executed
    assert now[0] >= 1003.0


# -- guard scoring + confirmation queue --------------------------------------------


def test_low_confidence_queues_for_confirmation():
    gate, _, _ = make_gate()
    # 'pay' with money signals scores far below 0.6 under the heuristic guard
    results = []
    t = threading.Thread(target=lambda: results.append(
        gate.run(Subgoal("pay", "invoice $500 wire transfer"), lambda s: True)))
    t.start()
    for _ in range(200):
        if gate.pending_confirmations():
            break
        threading.Event().wait(0.01)
    pending = gate.pending_confirmations()
    assert len(pending) == 1 and pending[0].verb == "pay"
    approved = gate.approve_next()
    t.join(timeout=5)
    assert approved is not None and approved.verb == "pay"
    assert results[0].executed and not results[0].cancelled
    assert gate.pending_confirmations() == []


def test_rejected_confirmation_cancels():
    gate, _, _ = make_gate()
    results = []
    t = threading.Thread(target=lambda: results.append(
        gate.run(Subgoal("send", "password reset to all users"), lambda s: True)))
    t.start()
    for _ in range(200):
        if gate.pending_confirmations():
            break
        threading.Event().wait(0.01)
    gate.reject_next()
    t.join(timeout=5)
    assert not results[0].executed and results[0].cancelled
    assert "rejected" in results[0].detail


def test_confirmation_times_out_unapproved():
    gate, now, _ = make_gate(confirm_timeout_seconds=2.0)

    # Deterministic timeout: each poll of the confirmation event advances
    # the fake clock, so no background ticker races the polling loop.
    class AdvancingEvent(threading.Event):
        def wait(self, timeout=None):
            now[0] += 0.5
            return super().wait(0)

    import orbital_dive.safety.gate as gate_mod
    from unittest import mock

    real_pending = gate_mod._PendingConfirmation

    def advancing_pending(subgoal, verdict):
        pending = real_pending(subgoal, verdict)
        pending.event = AdvancingEvent()
        return pending

    with mock.patch.object(gate_mod, "_PendingConfirmation", advancing_pending):
        outcome = gate.run(Subgoal("pay", "$999 wire"), lambda s: True)
    assert outcome.timed_out and outcome.cancelled and not outcome.executed
    assert gate.pending_confirmations() == []


def test_kill_while_queued():
    gate, _, _ = make_gate()
    results = []
    t = threading.Thread(target=lambda: results.append(
        gate.run(Subgoal("pay", "$500 wire"), lambda s: True)))
    t.start()
    for _ in range(200):
        if gate.pending_confirmations():
            break
        threading.Event().wait(0.01)
    fire_kill(gate.hook)
    t.join(timeout=5)
    assert results[0].killed and not results[0].executed


def test_high_confidence_irreversible_skips_queue():
    gate, _, _ = make_gate()
    # plain overwrite of a named file: heuristic 0.65 >= 0.6 -> preview only
    outcome = gate.run(Subgoal("overwrite", "draft.txt"), lambda s: True)
    assert outcome.executed
    assert not outcome.verdict.needs_confirmation


def test_low_confidence_irreversible_queues_instead_of_preview():
    gate, _, overlay = make_gate()
    # 'install' with credential/privilege signals scores < 0.6: the guard
    # escalates it from preview-only to explicit human confirmation.
    results = []
    sg = Subgoal("install", "setup.exe", "admin password required")
    t = threading.Thread(target=lambda: results.append(gate.run(sg, lambda s: True)))
    t.start()
    for _ in range(200):
        if gate.pending_confirmations():
            break
        threading.Event().wait(0.01)
    assert gate.pending_confirmations() == [sg]
    assert not any(e[0] == "preview" for e in overlay.events)  # queue, not preview
    gate.approve_next()
    t.join(timeout=5)
    assert results[0].executed


def test_guard_all_actions_scores_reversible_too():
    gate, _, _ = make_gate(guard_all_actions=True)
    outcome = gate.run(Subgoal("click", ""), lambda s: True)  # blind click
    assert outcome.verdict.risk > 0.0


# -- user-input priority before steps ------------------------------------------------


def test_agent_yields_while_human_active():
    gate, now, _ = make_gate()
    gate.hook.note_input(None)  # human is using the mouse
    ran_at = []

    def run_step(s):
        ran_at.append(now[0])
        return True

    original_sleep = gate._sleep
    ticks = []

    def sleep_and_release(dt):
        original_sleep(dt)
        ticks.append(dt)
        if len(ticks) == 5:
            now[0] += 10.0  # human goes idle

    gate._sleep = sleep_and_release
    outcome = gate.run(Subgoal("click", "OK"), run_step)
    assert outcome.executed
    assert len(ticks) >= 5  # paused, did not barge in
    assert ran_at[0] >= 1010.0


def test_killed_before_start_never_runs():
    gate, _, _ = make_gate()
    fire_kill(gate.hook)
    ran = []
    outcome = gate.run(Subgoal("click", "OK"), lambda s: ran.append(s) or True)
    assert outcome.killed and ran == []


def test_step_returning_false_is_cancelled():
    gate, _, _ = make_gate()
    outcome = gate.run(Subgoal("click", "OK"), lambda s: False)
    assert not outcome.executed and outcome.cancelled


# -- micro-step cancellation -----------------------------------------------------------


def test_gated_micro_steps_cancel_between_slices():
    hook = InputPriorityHook()
    done = []

    def run_one(step):
        done.append(step)
        if len(done) == 2:
            fire_kill(hook)
        return True

    ok = gated_micro_steps(hook, ["a", "b", "c", "d"], run_one,
                           sleep=lambda dt: None)
    assert not ok
    assert done == ["a", "b"]  # c, d never ran


def test_gated_micro_steps_pause_for_human_then_resume():
    now = [0.0]
    hook = InputPriorityHook(idle_seconds=1.0, clock=lambda: now[0])
    hook.note_input(None)
    done = []
    sleeps = []

    def fake_sleep(dt):
        sleeps.append(dt)
        now[0] += dt

    ok = gated_micro_steps(hook, ["a", "b"], lambda s: done.append(s) or True,
                           sleep=fake_sleep)
    assert ok and done == ["a", "b"]
    assert sleeps  # waited for the human before the first slice


def test_run_one_false_stops_sequence():
    hook = InputPriorityHook()
    done = []
    ok = gated_micro_steps(hook, [1, 2, 3],
                           lambda s: done.append(s) or s != 2,
                           sleep=lambda dt: None)
    assert not ok and done == [1, 2]


# -- executor wiring -----------------------------------------------------------------


class StubExecutor(ReflexExecutor):
    """ReflexExecutor with a recording backend instead of Phase 3 input."""

    def __init__(self, gate):
        super().__init__(gate=gate)
        self.calls = []

    def _run_one(self, step):
        self.calls.append(step)
        return True


def test_executor_routes_through_gate():
    gate, now, overlay = make_gate()
    ex = StubExecutor(gate)
    assert ex.execute(Subgoal("click", "Save")) is True
    assert len(ex.calls) == 1
    assert ex.execute(Subgoal("overwrite", "old.log")) is True
    assert now[0] >= 1003.0  # preview pause happened inside execute()
    assert any(e[0] == "preview" for e in overlay.events)


def test_executor_cancel_between_typed_chunks():
    gate, _, _ = make_gate()
    ex = StubExecutor(gate)
    text = "x" * 48  # 3 chunks of 16
    original = ex._run_one

    def run_one(step):
        original(step)
        if len(ex.calls) == 1:
            fire_kill(gate.hook)
        return True

    ex._run_one = run_one
    assert ex.execute(Subgoal("type", "editor", text)) is False
    assert len(ex.calls) == 1  # remaining chunks cancelled
    assert "".join(c.value for c in ex.calls) == "x" * 16


def test_executor_without_gate_still_runs():
    ex = StubExecutor(gate=None)
    assert ex.execute(Subgoal("click", "OK")) is True
    assert len(ex.calls) == 1
