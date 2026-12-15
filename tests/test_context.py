"""PlannerContext tests: rolling text state, history bounds, trimming.

Pure Python, any platform. DeltaContext/VoiceContext are the real ones
(they are platform-free); no capture or mic needed.
"""

from orbital_dive.capture.delta import DeltaContext, ScreenDelta
from orbital_dive.config import LoopConfig
from orbital_dive.loop.context import PlannerContext, StepRecord, TurnRecord
from orbital_dive.voice.events import FinalTranscript, VoiceContext


def make_turn(n, instruction="do the thing", ok=True):
    return TurnRecord(
        turn=n, instruction=instruction, thought=f"thought {n}",
        steps=[StepRecord(verb="click", target="Save", ok=ok, backend="uia")],
        observation="screen changed", stop_reason="completed")


def test_render_includes_instruction_summary_events_history():
    deltas = DeltaContext()
    deltas.add(ScreenDelta(kind="dialog", region=(10, 20, 100, 50),
                           changed_fraction=0.1))
    voice = VoiceContext()
    voice.add(FinalTranscript(text="open the file"))
    ctx = PlannerContext(delta_context=deltas, voice_context=voice)
    ctx.set_instruction("open the file")
    ctx.set_summary("Notepad is open with an empty document.")
    ctx.add_turn(make_turn(1))
    text = ctx.render()
    assert "CURRENT INSTRUCTION: open the file" in text
    assert "Notepad is open" in text
    assert "[screen-delta] dialog or popup appeared" in text
    assert "[voice] user said: open the file" in text
    assert "[turn 1]" in text and "click 'Save' -> ok via uia" in text


def test_render_without_instruction_says_wait():
    ctx = PlannerContext()
    assert "wait for the user" in ctx.render()


def test_failed_step_detail_in_history():
    ctx = PlannerContext()
    turn = TurnRecord(turn=1, instruction="x", steps=[
        StepRecord(verb="click", target="Missing", ok=False,
                   backend="uia", detail="element not found")])
    ctx.add_turn(turn)
    text = ctx.render()
    assert "FAILED" in text and "element not found" in text


def test_history_bounded_by_max_history():
    cfg = LoopConfig(context_max_history=3)
    ctx = PlannerContext(cfg)
    for n in range(1, 8):
        ctx.add_turn(make_turn(n))
    assert [t.turn for t in ctx.history()] == [5, 6, 7]
    text = ctx.render()
    assert "[turn 4]" not in text and "[turn 7]" in text


def test_render_trims_oldest_history_over_char_budget():
    cfg = LoopConfig(context_max_chars=400, context_max_history=50)
    ctx = PlannerContext(cfg)
    ctx.set_instruction("short task")
    ctx.set_summary("short summary")
    for n in range(1, 21):
        ctx.add_turn(make_turn(n, instruction="a longer instruction " * 3))
    text = ctx.render()
    assert len(text) <= 400 + len("\n[context truncated]")
    # current instruction and summary survive; oldest history dropped
    assert "CURRENT INSTRUCTION: short task" in text
    assert "short summary" in text
    assert "[turn 1]" not in text


def test_render_hard_truncates_when_head_alone_over_budget():
    cfg = LoopConfig(context_max_chars=50)
    ctx = PlannerContext(cfg)
    ctx.set_instruction("x" * 200)
    text = ctx.render()
    assert text.endswith("[context truncated]")
    assert len(text) <= 50 + len("\n[context truncated]")


def test_thread_safe_updates():
    import threading
    ctx = PlannerContext()
    def writer():
        for n in range(100):
            ctx.set_summary(f"summary {n}")
            ctx.add_turn(make_turn(n))
    threads = [threading.Thread(target=writer) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert ctx.summary.startswith("summary ")
    assert len(ctx.history()) <= ctx.cfg.context_max_history
