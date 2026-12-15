"""ClosedLoop tests: the full perception->planner->executor->re-observe
cycle with fakes, budgets, emergency stop, voice intake and JSONL logging.

Pure Python, any platform: the planner is a real StrataPlanner over an
httpx MockTransport; perception/executor/voice are recording fakes; time
is injectable so budget and settle tests never wait in real time.
"""

import json
import threading
import time

import httpx
import pytest

from orbital_dive.capture.delta import DeltaContext, ScreenDelta
from orbital_dive.config import LoopConfig, PlannerConfig, Settings
from orbital_dive.executor.reflex import ActionResult, ReflexExecutor, Subgoal
from orbital_dive.loop import (
    ClosedLoop,
    EmergencyStop,
    SessionLog,
    read_session,
    replay_summary,
)
from orbital_dive.planner.strata_client import PlannerError, StrataPlanner
from orbital_dive.safety.gate import DangerousActionGate
from orbital_dive.safety.input_priority import DEFAULT_KILL_HOTKEY, InputPriorityHook
from orbital_dive.voice.events import (
    BargeIn,
    FinalTranscript,
    PartialTranscript,
    StopKeyword,
)


# -- fakes ---------------------------------------------------------------------


class FakeFrame:
    def __init__(self, tag="frame"):
        self.tag = tag


class FakeBuffer:
    def __init__(self):
        self.frame = FakeFrame()

    def latest_downscaled(self):
        return self.frame


class FakeSummarizer:
    """Records calls; returns a scripted sequence of summaries."""

    def __init__(self, summaries=None):
        self.summaries = list(summaries or ["screen state A"])
        self.calls = []

    def summarize(self, frame, *, delta=None, force=False):
        self.calls.append({"force": force, "delta": delta})
        if len(self.summaries) > 1:
            return self.summaries.pop(0)
        return self.summaries[0]


class FakeExecutor:
    """Records subgoals; configurable per-step results and side effects."""

    def __init__(self, results=None, on_step=None):
        self.calls = []
        self.results = list(results) if results else None
        self.on_step = on_step
        self.cancel = None
        self.last_result = None

    def execute_detailed(self, subgoal):
        self.calls.append(subgoal)
        if self.on_step is not None:
            self.on_step(len(self.calls), subgoal)
        if self.results:
            result = self.results.pop(0)
        else:
            result = ActionResult(ok=True, backend="fake",
                                  detail=f"did {subgoal.verb}")
        self.last_result = result
        return result


class FakeVoice:
    def __init__(self):
        self.sinks = []
        self.activity = []
        self.cancelled = 0

    def add_event_sink(self, sink):
        self.sinks.append(sink)

    def emit(self, event):
        for sink in self.sinks:
            sink(event)

    def set_agent_activity(self, *, talking=None, acting=None):
        self.activity.append({"talking": talking, "acting": acting})

    def cancel_speech(self):
        self.cancelled += 1


def plan_response(steps, thought="because"):
    content = json.dumps({"thought": thought, "steps": steps})
    return {"choices": [{"message": {"role": "assistant", "content": content},
                         "finish_reason": "stop"}]}


def make_planner(responses):
    """Real StrataPlanner over MockTransport; responses is a list of
    completion dicts (or Exception instances to raise)."""
    queue = list(responses)
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        item = queue.pop(0) if queue else plan_response([])
        if isinstance(item, Exception):
            raise item
        return httpx.Response(200, json=item)

    cfg = PlannerConfig(endpoint="http://strata.test/v1", retry_backoff=0.0,
                        max_retries=0)
    client = httpx.Client(base_url=cfg.endpoint,
                          transport=httpx.MockTransport(handler))
    return StrataPlanner(cfg, client=client), seen


class FakeClock:
    def __init__(self, t0=1000.0):
        self.now = t0
        self.sleeps = []

    def __call__(self):
        return self.now

    def sleep(self, dt):
        self.sleeps.append(dt)
        self.now += dt


def make_loop(tmp_path, *, steps=None, executor=None, summarizer=None,
              clock=None, loop_cfg=None, voice=None, hook=None,
              planner_responses=None, log=True, **kw):
    steps = steps if steps is not None else [
        {"verb": "click", "target": "Save button"},
        {"verb": "read", "target": "Status label"},
    ]
    planner, seen = make_planner(planner_responses or [plan_response(steps)])
    executor = executor if executor is not None else FakeExecutor()
    settings = Settings()
    if loop_cfg is not None:
        settings.loop = loop_cfg
    clock = clock if clock is not None else FakeClock()
    session_log = SessionLog(tmp_path / "session.jsonl") if log else None
    loop = ClosedLoop(
        planner, executor, settings=settings,
        buffer=FakeBuffer(),
        summarizer=summarizer if summarizer is not None else FakeSummarizer(),
        voice=voice, hook=hook, log=session_log,
        clock=clock, sleep=clock.sleep, **kw)
    return loop, executor, planner, seen, clock


# -- the full cycle --------------------------------------------------------------


def test_turn_runs_perceive_plan_execute_reobserve(tmp_path):
    summarizer = FakeSummarizer(["before: empty doc", "after: doc saved"])
    loop, executor, planner, seen, clock = make_loop(
        tmp_path, summarizer=summarizer)
    result = loop.run_turn("save the document")
    assert result.ok and result.reason == "completed"
    assert [s.verb for s in executor.calls] == ["click", "read"]
    # pre-decision force + post-plan re-observe force
    assert summarizer.calls[0]["force"] is True
    assert summarizer.calls[-1]["force"] is True
    assert result.observation == "after: doc saved"
    # planner got text only: instruction + summary in the context
    context = seen[0]["messages"][1]["content"]
    assert "save the document" in context
    assert "before: empty doc" in context
    assert seen[0]["model"] == "planner"
    loop.close()


def test_turn_logs_every_stage_to_jsonl(tmp_path):
    loop, executor, _, _, _ = make_loop(tmp_path)
    loop.run_turn("save the document")
    loop.close()
    records = read_session(tmp_path / "session.jsonl")
    events = [r["event"] for r in records]
    assert events[0] == "session_start"
    assert events[1] == "turn_start"
    for expected in ("planner_context", "plan", "step_start", "step_result",
                     "reobserve", "turn_end"):
        assert expected in events, expected
    assert events.count("step_result") == 2
    step_results = [r for r in records if r["event"] == "step_result"]
    assert all(r["ok"] and r["backend"] == "fake" for r in step_results)
    assert records[-1]["event"] == "turn_end" and records[-1]["ok"] is True
    # seq strictly increasing, ts monotonic
    assert [r["seq"] for r in records] == list(range(1, len(records) + 1))
    assert all(a["ts"] <= b["ts"] for a, b in zip(records, records[1:]))


def test_history_feeds_next_turn_context(tmp_path):
    planner, seen = make_planner([
        plan_response([{"verb": "click", "target": "A"}]),
        plan_response([{"verb": "click", "target": "B"}]),
    ])
    executor = FakeExecutor()
    clock = FakeClock()
    loop = ClosedLoop(planner, executor, buffer=FakeBuffer(),
                      summarizer=FakeSummarizer(),
                      log=SessionLog(tmp_path / "s.jsonl"),
                      clock=clock, sleep=clock.sleep)
    loop.run_turn("first task")
    loop.run_turn("second task")
    second_context = seen[1]["messages"][1]["content"]
    assert "[turn 1]" in second_context
    assert "first task" in second_context
    assert "click 'A' -> ok" in second_context
    loop.close()


def test_delta_events_reach_planner_context(tmp_path):
    deltas = DeltaContext()
    deltas.add(ScreenDelta(kind="dialog", region=(0, 0, 100, 100),
                           changed_fraction=0.2))
    planner, seen = make_planner([plan_response([])])
    clock = FakeClock()
    loop = ClosedLoop(planner, FakeExecutor(), delta_context=deltas,
                      buffer=FakeBuffer(), summarizer=FakeSummarizer(),
                      clock=clock, sleep=clock.sleep)
    loop.run_turn("handle the dialog")
    assert "dialog or popup appeared" in seen[0]["messages"][1]["content"]
    loop.close()


# -- budgets -----------------------------------------------------------------------


def test_steps_per_turn_budget_cuts_long_plan(tmp_path):
    steps = [{"verb": "click", "target": f"button {i}"} for i in range(10)]
    loop, executor, _, _, _ = make_loop(
        tmp_path, steps=steps, loop_cfg=LoopConfig(steps_per_turn=3))
    result = loop.run_turn("click everything")
    assert result.reason == "step_budget"
    assert len(executor.calls) == 3  # exactly the budget ran
    assert len(result.steps) == 3
    loop.close()
    records = read_session(tmp_path / "session.jsonl")
    cuts = [r for r in records if r["event"] == "budget_cut"]
    assert len(cuts) == 1 and cuts[0]["kind"] == "steps" and cuts[0]["limit"] == 3


def test_wall_clock_budget_cuts_between_steps(tmp_path):
    clock = FakeClock()
    steps = [{"verb": "click", "target": f"b{i}"} for i in range(5)]

    def slow_step(n, subgoal):
        clock.now += 10.0  # each step takes 10s of wall clock

    executor = FakeExecutor(on_step=slow_step)
    loop, _, _, _, _ = make_loop(
        tmp_path, steps=steps, executor=executor, clock=clock,
        loop_cfg=LoopConfig(turn_wall_seconds=25.0,
                            reobserve_settle_seconds=0.0))
    result = loop.run_turn("slow task")
    assert result.reason == "wall_clock"
    # steps at t=0,10,20 run; before step 4 elapsed=30 >= 25 -> cut
    assert len(executor.calls) == 3
    loop.close()
    records = read_session(tmp_path / "session.jsonl")
    cuts = [r for r in records if r["event"] == "budget_cut"]
    assert cuts[0]["kind"] == "wall_clock"


def test_budget_never_interrupts_a_step_mid_flight(tmp_path):
    clock = FakeClock()
    ran = []

    def step(n, subgoal):
        ran.append(subgoal.target)
        clock.now += 100.0  # blows the wall budget DURING the step

    executor = FakeExecutor(on_step=step)
    loop, _, _, _, _ = make_loop(
        tmp_path, steps=[{"verb": "click", "target": "only"}],
        executor=executor, clock=clock,
        loop_cfg=LoopConfig(turn_wall_seconds=1.0,
                            reobserve_settle_seconds=0.0))
    result = loop.run_turn("one step")
    assert ran == ["only"]  # the in-flight step completed
    assert len(result.steps) == 1 and result.steps[0].ok
    loop.close()


# -- emergency stop ------------------------------------------------------------------


def test_emergency_stop_between_steps_cancels_turn(tmp_path):
    stop = EmergencyStop()

    def stop_after_first(n, subgoal):
        if n == 1:
            stop.stop("test stop")

    executor = FakeExecutor(on_step=stop_after_first)
    steps = [{"verb": "click", "target": f"b{i}"} for i in range(4)]
    loop, _, _, _, _ = make_loop(tmp_path, steps=steps, executor=executor,
                                 stop=stop)
    result = loop.run_turn("keep clicking")
    assert not result.ok and result.reason == "stopped"
    assert len(executor.calls) == 1  # second step never started
    loop.close()
    records = read_session(tmp_path / "session.jsonl")
    assert any(r["event"] == "emergency_stop" for r in records)
    assert any(r["event"] == "turn_cancelled" for r in records)


def test_emergency_stop_mid_step_via_executor_cancel(tmp_path):
    # A real ReflexExecutor with a fake backend: the stop fires during the
    # first step's observer hook; the chained cancel must block step two.
    stop = EmergencyStop()
    calls = []

    class RecordingUIA:
        def click(self, target, *, input_layer=None):
            calls.append(target)
            return True

    executor = ReflexExecutor(uia=RecordingUIA(),
                              gate=DangerousActionGate())
    loop, _, _, _, _ = make_loop(
        tmp_path, steps=[{"verb": "click", "target": "A"},
                         {"verb": "click", "target": "B"}],
        executor=executor, stop=stop)
    original = executor.on_action

    def observer(result):
        stop.stop("mid-plan stop")

    executor.on_action = observer
    result = loop.run_turn("two clicks")
    assert calls == ["A"]  # B blocked by the chained cancel
    assert not result.ok and result.reason == "stopped"
    loop.close()


def test_stop_is_sticky_across_turns(tmp_path):
    stop = EmergencyStop()
    loop, executor, _, _, _ = make_loop(tmp_path, stop=stop)
    stop.stop("before any turn")
    result = loop.run_turn("should not run")
    assert not result.ok and result.reason == "stopped"
    assert executor.calls == []
    loop.close()


def test_kill_hotkey_cancels_loop(tmp_path):
    stop = EmergencyStop()

    def on_kill():
        stop.stop("kill hotkey")

    hook = InputPriorityHook(on_kill=on_kill)
    steps = [{"verb": "click", "target": f"b{i}"} for i in range(4)]

    def kill_after_first(n, subgoal):
        if n == 1:
            for vk in DEFAULT_KILL_HOTKEY:
                hook.note_input(vk)

    executor = FakeExecutor(on_step=kill_after_first)
    loop, _, _, _, _ = make_loop(tmp_path, steps=steps, executor=executor,
                                 hook=hook, stop=stop)
    result = loop.run_turn("keep clicking")
    assert not result.ok and result.reason == "killed"
    assert len(executor.calls) == 1
    assert stop.stopped  # the hotkey fired the emergency stop too
    loop.close()


def test_wait_for_instruction_exits_on_stop(tmp_path):
    clock = FakeClock()
    loop, _, _, _, _ = make_loop(tmp_path, clock=clock)

    def stop_soon():
        time.sleep(0.05)
        loop.emergency_stop("idle stop")

    t = threading.Thread(target=stop_soon)
    t.start()
    assert loop.wait_for_instruction(timeout=5.0) is None
    t.join()
    loop.close()


# -- voice intake ----------------------------------------------------------------------


def test_voice_final_becomes_instruction(tmp_path):
    voice = FakeVoice()
    loop, executor, _, _, _ = make_loop(tmp_path, voice=voice)
    voice.emit(FinalTranscript(text="open the settings"))
    assert loop.wait_for_instruction(timeout=0.1) == "open the settings"
    loop.close()
    records = read_session(tmp_path / "session.jsonl")
    assert any(r["event"] == "voice_final" for r in records)
    assert any(r["event"] == "instruction" and r["source"] == "submit"
               for r in records)


def test_voice_stop_keyword_fires_emergency_stop(tmp_path):
    voice = FakeVoice()
    loop, executor, _, _, _ = make_loop(tmp_path, voice=voice)
    voice.emit(StopKeyword(keyword="stop", text="stop now"))
    assert loop.stop.stopped
    assert "stop" in loop.stop.reason
    assert voice.cancelled == 1
    loop.close()
    records = read_session(tmp_path / "session.jsonl")
    assert any(r["event"] == "voice_stop_keyword" for r in records)
    assert any(r["event"] == "emergency_stop" for r in records)


def test_voice_barge_in_logged_and_activity_tracked(tmp_path):
    voice = FakeVoice()
    loop, _, _, _, _ = make_loop(tmp_path, voice=voice)
    voice.emit(BargeIn())
    loop.run_turn("a task")
    assert any(a["acting"] is True for a in voice.activity)
    assert voice.activity[-1]["acting"] is False
    loop.close()
    records = read_session(tmp_path / "session.jsonl")
    assert any(r["event"] == "voice_barge_in" for r in records)


def test_partials_do_not_become_instructions(tmp_path):
    voice = FakeVoice()
    loop, _, _, _, _ = make_loop(tmp_path, voice=voice)
    voice.emit(PartialTranscript(text="open the"))
    assert loop.wait_for_instruction(timeout=0.05) is None
    loop.close()


# -- failure paths -----------------------------------------------------------------------


def test_planner_error_ends_turn_cleanly(tmp_path):
    loop, executor, _, _, _ = make_loop(
        tmp_path, planner_responses=[httpx.ConnectError("no route")])
    result = loop.run_turn("do something")
    assert not result.ok and result.reason == "planner_error"
    assert executor.calls == []
    loop.close()
    records = read_session(tmp_path / "session.jsonl")
    assert any(r["event"] == "planner_error" for r in records)
    assert records[-1]["event"] == "turn_end"


def test_failed_step_stops_plan_and_is_logged(tmp_path):
    executor = FakeExecutor(results=[
        ActionResult(ok=True, backend="fake"),
        ActionResult(ok=False, backend="uia", detail="element not found"),
        ActionResult(ok=True, backend="fake"),
    ])
    steps = [{"verb": "click", "target": t} for t in ("A", "B", "C")]
    loop, _, _, _, _ = make_loop(tmp_path, steps=steps, executor=executor)
    result = loop.run_turn("three clicks")
    assert not result.ok and result.reason == "step_failed"
    assert [s.target for s in executor.calls] == ["A", "B"]  # C never ran
    loop.close()
    records = read_session(tmp_path / "session.jsonl")
    failed = [r for r in records if r["event"] == "step_result" and not r["ok"]]
    assert len(failed) == 1 and failed[0]["detail"] == "element not found"


def test_empty_plan_is_no_steps(tmp_path):
    loop, executor, _, _, _ = make_loop(tmp_path, steps=[])
    result = loop.run_turn("nothing to do")
    assert result.reason == "no_steps" and result.ok
    assert executor.calls == []
    loop.close()


def test_gated_step_stops_plan(tmp_path):
    executor = FakeExecutor(results=[
        ActionResult(ok=False, gated=True,
                     detail="blocked by safety gate: irreversible"),
    ])
    # Planner verbs are click/type/scroll/wait/read; danger lives in the
    # target ("Delete account" button), which the gate guard-scores.
    loop, _, _, _, _ = make_loop(
        tmp_path, steps=[{"verb": "click", "target": "Delete account button"}],
        executor=executor)
    result = loop.run_turn("delete it")
    assert not result.ok and result.reason == "step_failed"
    loop.close()
    records = read_session(tmp_path / "session.jsonl")
    assert any(r["event"] == "step_result" and r["gated"] for r in records)


# -- run() loop ---------------------------------------------------------------------------


def test_run_processes_queued_instructions_until_cap(tmp_path):
    planner, seen = make_planner([
        plan_response([{"verb": "click", "target": "A"}]),
        plan_response([{"verb": "click", "target": "B"}]),
        plan_response([{"verb": "click", "target": "C"}]),
    ])
    clock = FakeClock()
    executor = FakeExecutor()
    loop = ClosedLoop(planner, executor, buffer=FakeBuffer(),
                      summarizer=FakeSummarizer(),
                      log=SessionLog(tmp_path / "s.jsonl"),
                      clock=clock, sleep=clock.sleep)
    loop.submit_instruction("task one")
    loop.submit_instruction("task two")
    loop.submit_instruction("task three")
    results = loop.run(max_turns=2)
    assert len(results) == 2
    assert [r.instruction for r in results] == ["task one", "task two"]
    assert [s.target for s in executor.calls] == ["A", "B"]
    loop.close()
    records = read_session(tmp_path / "s.jsonl")
    assert records[0]["event"] == "session_start"
    assert records[-1]["event"] == "session_end"
    assert records[-1]["turns"] == 2


def test_run_stops_on_emergency_stop(tmp_path):
    planner, _ = make_planner([
        plan_response([{"verb": "click", "target": "A"}]),
    ])
    clock = FakeClock()
    stop = EmergencyStop()
    executor = FakeExecutor(on_step=lambda n, s: stop.stop("mid-run"))
    loop = ClosedLoop(planner, executor, buffer=FakeBuffer(),
                      summarizer=FakeSummarizer(), stop=stop,
                      log=SessionLog(tmp_path / "s.jsonl"),
                      clock=clock, sleep=clock.sleep)
    loop.submit_instruction("task one")
    loop.submit_instruction("task two")
    results = loop.run()
    assert len(results) == 1  # second instruction never ran
    assert loop.stop.stopped
    loop.close()
    summary = replay_summary(read_session(tmp_path / "s.jsonl"))
    assert summary["last_reason"] == "mid-run"


def test_submit_ignores_blank(tmp_path):
    loop, _, _, _, _ = make_loop(tmp_path)
    loop.submit_instruction("   ")
    assert loop.wait_for_instruction(timeout=0.05) is None
    loop.close()


def test_loop_without_perception_still_runs(tmp_path):
    planner, seen = make_planner([
        plan_response([{"verb": "wait", "target": "x", "value": "0"}])])
    clock = FakeClock()
    executor = FakeExecutor()
    loop = ClosedLoop(planner, executor, clock=clock, sleep=clock.sleep)
    result = loop.run_turn("no camera")
    assert result.ok
    assert "CURRENT INSTRUCTION: no camera" in seen[0]["messages"][1]["content"]
    loop.close()
