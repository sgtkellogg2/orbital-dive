"""Voice stage tests: pure Python + numpy, run on any platform.

Covers the energy VAD state machine, voice event text surface, stop-keyword
matching, sentence splitting for TTS streaming, the partial clock, barge-in
decision logic, and the hardware-wrapper API surfaces without starting
mic/Whisper/Kokoro (those need Windows and are covered by the smoke script).
"""

import sys
import threading

import numpy as np
import pytest

from orbital_dive.config import VoiceConfig, load_settings
from orbital_dive.voice import (
    AgentActivity,
    BargeIn,
    BargeInController,
    EnergyVad,
    FinalTranscript,
    MicCapture,
    PartialClock,
    PartialTranscript,
    SentenceTts,
    SpeechEnd,
    SpeechStart,
    StopKeyword,
    StreamingStt,
    VadConfig,
    VoiceContext,
    VoicePipeline,
    block_rms,
    find_stop_keyword,
    resample,
    resolve_backend_root,
    split_sentences,
)
from orbital_dive.voice import backend as voice_backend
from orbital_dive.voice.config import TtsConfig


def loud_block(n=1600, level=0.1):
    return np.full(n, level, dtype=np.float32)


def quiet_block(n=1600):
    return np.zeros(n, dtype=np.float32)


# -- config --------------------------------------------------------------------


def test_voice_settings_defaults():
    s = load_settings()
    assert s.voice.mic.sample_rate == 16000
    assert s.voice.stt.model == "tiny"
    assert s.voice.stt.device == "cpu"          # keep planner VRAM free
    assert s.voice.vad.rms_threshold > 0
    assert "stop" in s.voice.barge_in.stop_keywords


def test_voice_config_nested_override():
    cfg = VoiceConfig(stt={"model": "base"}, vad={"silence_blocks": 10})
    assert cfg.stt.model == "base"
    assert cfg.vad.silence_blocks == 10
    assert cfg.mic.sample_rate == 16000         # untouched


# -- block_rms / EnergyVad -------------------------------------------------------


def test_block_rms():
    assert block_rms(np.zeros(100, dtype=np.float32)) == 0.0
    assert block_rms(np.array([], dtype=np.float32)) == 0.0
    rms = block_rms(np.full(1600, 0.1, dtype=np.float32))
    assert rms == pytest.approx(0.1, abs=1e-6)


def test_vad_silence_emits_nothing():
    vad = EnergyVad()
    for i in range(20):
        assert vad.feed(quiet_block(), timestamp=i * 0.1) is None
    assert not vad.active
    assert vad.utterance is None


def test_vad_onset_requires_consecutive_loud_blocks():
    vad = EnergyVad(VadConfig(onset_blocks=2))
    assert vad.feed(loud_block(), timestamp=0.0) is None   # 1 loud: not yet
    assert vad.feed(quiet_block(), timestamp=0.1) is None  # reset run
    assert vad.feed(loud_block(), timestamp=0.2) is None   # 1 loud again
    tr = vad.feed(loud_block(), timestamp=0.3)             # 2 loud: onset
    assert tr is not None and tr.kind == "start"
    assert vad.active


def test_vad_offset_after_silence_run():
    vad = EnergyVad(VadConfig(onset_blocks=1, silence_blocks=3))
    assert vad.feed(loud_block(), timestamp=0.0).kind == "start"
    assert vad.feed(quiet_block(), timestamp=0.1) is None
    assert vad.feed(quiet_block(), timestamp=0.2) is None
    tr = vad.feed(quiet_block(), timestamp=0.3)
    assert tr is not None and tr.kind == "end" and not tr.forced
    assert not vad.active


def test_vad_loud_resets_quiet_run():
    vad = EnergyVad(VadConfig(onset_blocks=1, silence_blocks=3))
    vad.feed(loud_block(), timestamp=0.0)
    vad.feed(quiet_block(), timestamp=0.1)
    vad.feed(quiet_block(), timestamp=0.2)
    assert vad.feed(loud_block(), timestamp=0.3) is None   # quiet run reset
    assert vad.active
    assert vad.feed(quiet_block(), timestamp=0.4) is None
    assert vad.feed(quiet_block(), timestamp=0.5) is None
    assert vad.feed(quiet_block(), timestamp=0.6).kind == "end"


def test_vad_preroll_included_in_utterance():
    vad = EnergyVad(VadConfig(onset_blocks=2, preroll_blocks=3))
    vad.feed(quiet_block(), timestamp=0.0)
    vad.feed(quiet_block(), timestamp=0.1)
    vad.feed(loud_block(), timestamp=0.2)
    tr = vad.feed(loud_block(), timestamp=0.3)      # onset
    assert tr is not None and tr.kind == "start"
    audio = vad.utterance
    # preroll deque held [quiet, quiet, loud] before onset; _start copies it
    # then the onset block itself is NOT re-added (it was the last preroll entry)
    assert audio is not None
    assert audio.size == 3 * 1600


def test_vad_take_utterance_clears():
    vad = EnergyVad(VadConfig(onset_blocks=1, silence_blocks=1))
    vad.feed(loud_block(), timestamp=0.0)
    vad.feed(quiet_block(), timestamp=0.1)     # end
    audio = vad.take_utterance()
    assert audio is not None and audio.size == 2 * 1600
    assert vad.take_utterance() is None
    assert vad.utterance_seconds == 0.0


def test_vad_max_utterance_forces_end():
    vad = EnergyVad(VadConfig(onset_blocks=1, max_utterance_seconds=0.5))
    vad.feed(loud_block(), timestamp=0.0)      # start
    for i in range(1, 10):
        tr = vad.feed(loud_block(), timestamp=i * 0.1)
        if tr is not None:
            break
    assert tr is not None and tr.kind == "end" and tr.forced
    assert not vad.active


def test_vad_reset():
    vad = EnergyVad(VadConfig(onset_blocks=1))
    vad.feed(loud_block(), timestamp=0.0)
    assert vad.active
    vad.reset()
    assert not vad.active and vad.utterance is None


def test_vad_validation():
    with pytest.raises(ValueError):
        EnergyVad(VadConfig(rms_threshold=0.0))
    with pytest.raises(ValueError):
        EnergyVad(VadConfig(onset_blocks=0))
    with pytest.raises(ValueError):
        EnergyVad(VadConfig(silence_blocks=0))


# -- events ----------------------------------------------------------------------


def test_event_describe_text_only():
    assert SpeechStart().describe().startswith("[voice]")
    assert PartialTranscript(text="open the").describe() == "[voice-partial] open the"
    assert FinalTranscript(text="open the browser").describe() == "[voice] user said: open the browser"
    assert SpeechEnd().describe().startswith("[voice]")
    assert BargeIn().describe().startswith("[voice]")
    assert "stop" in StopKeyword(keyword="stop", text="stop that").describe()


def test_find_stop_keyword_word_boundary():
    kws = ["stop", "cancel", "never mind"]
    assert find_stop_keyword("Stop the task.", kws) == "stop"
    assert find_stop_keyword("please CANCEL that", kws) == "cancel"
    assert find_stop_keyword("Never mind, do X", kws) == "never mind"
    assert find_stop_keyword("I stopped by", kws) is None      # "stopped" != "stop"
    assert find_stop_keyword("nonstop flight", kws) is None    # substring, no boundary
    assert find_stop_keyword("", kws) is None


def test_voice_context_rolling_and_render():
    ctx = VoiceContext(max_events=3)
    ctx.add(None)
    assert len(ctx) == 0 and ctx.render() == ""
    for i in range(5):
        ctx.add(FinalTranscript(text=f"cmd {i}", timestamp=float(i)))
    assert len(ctx) == 3
    assert [e.text for e in ctx.events()] == ["cmd 2", "cmd 3", "cmd 4"]
    assert ctx.render().count("[voice]") == 3
    ctx.clear()
    assert len(ctx) == 0


def test_voice_context_thread_safety_smoke():
    ctx = VoiceContext()
    errors = []

    def writer():
        try:
            for i in range(200):
                ctx.add(PartialTranscript(text=f"p{i}", timestamp=float(i)))
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    def reader():
        try:
            for _ in range(200):
                ctx.render()
                ctx.events()
                len(ctx)
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=writer), threading.Thread(target=reader)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    assert not errors
    assert all(not t.is_alive() for t in threads)


# -- split_sentences ---------------------------------------------------------------


def test_split_sentences_complete():
    assert split_sentences("One. Two! Three?") == (["One.", "Two!", "Three?"], "")


def test_split_sentences_trailing_partial():
    assert split_sentences("One. Two and") == (["One."], "Two and")


def test_split_sentences_empty_and_whitespace():
    assert split_sentences("") == ([], "")
    assert split_sentences("   ") == ([], "")


def test_split_sentences_no_ender():
    assert split_sentences("no ender here") == ([], "no ender here")


def test_split_sentences_custom_enders():
    assert split_sentences("One; Two;", enders=";") == (["One;", "Two;"], "")


def test_split_sentences_incremental_buffering():
    """Simulate planner token streaming: flush sentences as enders arrive."""
    buf = ""
    spoken = []
    for token in ["Hello", " there.", " How", " are", " you?", " Fine"]:
        buf += token
        sentences, partial = split_sentences(buf)
        spoken.extend(sentences)
        buf = partial
    assert spoken == ["Hello there.", "How are you?"]
    assert buf == "Fine"                      # held until flush


# -- PartialClock -------------------------------------------------------------------


def test_partial_clock_interval():
    clock = PartialClock(0.5, min_audio_seconds=0.3)
    assert not clock.due(0.0, 0.1)            # too little audio
    assert clock.due(0.0, 0.4)                # first due
    assert not clock.due(0.2, 0.6)            # within interval
    assert clock.due(0.5, 0.9)                # interval elapsed
    assert not clock.due(0.6, 1.0)
    clock.reset()
    assert clock.due(0.6, 1.0)                # reset allows immediate


def test_partial_clock_validation():
    with pytest.raises(ValueError):
        PartialClock(0.0)


# -- BargeInController ----------------------------------------------------------------


def test_barge_in_pauses_when_agent_busy():
    activity = AgentActivity(talking=True)
    cancelled = []
    ctrl = BargeInController(activity=activity, cancel_tts=lambda: cancelled.append(1))
    events = ctrl.on_speech_start(timestamp=1.0)
    kinds = [type(e).__name__ for e in events]
    assert kinds == ["SpeechStart", "BargeIn"]
    assert cancelled == [1]
    assert ctrl.barge_ins == 1


def test_barge_in_no_pause_when_idle():
    ctrl = BargeInController(activity=AgentActivity())
    events = ctrl.on_speech_start()
    assert [type(e).__name__ for e in events] == ["SpeechStart"]
    assert ctrl.barge_ins == 0


def test_barge_in_acting_also_pauses():
    ctrl = BargeInController(activity=AgentActivity(acting=True))
    events = ctrl.on_speech_start()
    assert any(isinstance(e, BargeIn) for e in events)


def test_barge_in_pause_disabled():
    from orbital_dive.voice import BargeInConfig
    ctrl = BargeInController(BargeInConfig(pause_on_speech=False),
                             activity=AgentActivity(talking=True))
    events = ctrl.on_speech_start()
    assert not any(isinstance(e, BargeIn) for e in events)


def test_stop_keyword_on_final_cancels():
    cancelled = []
    ctrl = BargeInController(cancel_tts=lambda: cancelled.append(1))
    events = ctrl.on_final("Stop the current task.", timestamp=2.0)
    kinds = [type(e).__name__ for e in events]
    assert kinds == ["StopKeyword", "FinalTranscript", "SpeechEnd"]
    assert events[0].keyword == "stop"
    assert cancelled == [1]
    assert ctrl.stop_keywords == 1


def test_partial_never_triggers_stop():
    ctrl = BargeInController()
    events = ctrl.on_partial("stop", timestamp=1.0)
    assert [type(e).__name__ for e in events] == ["PartialTranscript"]
    assert ctrl.stop_keywords == 0


def test_final_without_keyword_is_instruction():
    ctrl = BargeInController()
    events = ctrl.on_final("open the browser", timestamp=3.0, duration=1.5)
    kinds = [type(e).__name__ for e in events]
    assert kinds == ["FinalTranscript", "SpeechEnd"]
    assert events[0].text == "open the browser"
    assert events[0].duration == 1.5


def test_empty_final_emits_speech_end_only():
    ctrl = BargeInController()
    events = ctrl.on_final("   ", timestamp=4.0)
    assert [type(e).__name__ for e in events] == ["SpeechEnd"]


def test_empty_partial_emits_nothing():
    ctrl = BargeInController()
    assert ctrl.on_partial("", timestamp=1.0) == []
    assert ctrl.on_partial("   ", timestamp=1.0) == []


# -- hardware wrapper API surfaces (no Windows backend) --------------------------------


def test_mic_construct_and_validation():
    mic = MicCapture()
    assert mic.block_samples == 1600
    assert not mic.running
    with pytest.raises(ValueError):
        MicCapture({"sample_rate": 0})
    with pytest.raises(ValueError):
        MicCapture({"block_ms": 0})


def test_mic_start_requires_windows():
    mic = MicCapture()
    if sys.platform == "win32":
        pytest.skip("Windows mic start is covered by the smoke script")
    with pytest.raises(RuntimeError, match="Windows"):
        mic.start()
    mic.stop()                                # safe when never started
    assert not mic.running


def test_stt_construct_and_validation():
    stt = StreamingStt()
    assert not stt.loaded
    with pytest.raises(ValueError):
        StreamingStt({"partial_interval": 0})


def test_stt_load_requires_windows():
    stt = StreamingStt()
    if sys.platform == "win32":
        pytest.skip("Windows model load is covered by the smoke script")
    with pytest.raises(RuntimeError, match="Windows"):
        stt.load()
    stt.close()                               # safe when never loaded


def test_tts_construct():
    tts = SentenceTts()
    assert not tts.running
    assert not tts.speaking
    assert tts.sentences_spoken == 0


def test_tts_start_requires_windows():
    tts = SentenceTts()
    if sys.platform == "win32":
        pytest.skip("Windows Kokoro start is covered by the smoke script")
    with pytest.raises(RuntimeError, match="Windows"):
        tts.start()
    tts.stop()                                # safe when never started
    assert not tts.running


def test_tts_speak_buffers_before_start():
    """speak() splits and queues even before start(); no audio off-Windows."""
    tts = SentenceTts()
    tts.speak("One. Two! Three and")
    assert tts._buffer == "Three and"
    assert tts._queue.qsize() == 2
    tts.flush()
    assert tts._queue.qsize() == 3
    assert tts._buffer == ""


def test_tts_cancel_clears_buffer():
    tts = SentenceTts()
    tts.speak("Partial text without ender")
    assert tts._buffer != ""
    tts.cancel()
    assert tts._buffer == ""


def test_tts_new_speech_clears_pending_cancel():
    """A stop on the previous turn must not swallow the next turn's speech."""
    tts = SentenceTts()
    tts.speak("Old turn sentence.")
    tts.cancel()                       # barge-in / stop keyword on old turn
    assert tts._cancel.is_set()
    tts.speak("New turn sentence.")    # fresh turn clears the pending cancel
    assert not tts._cancel.is_set()
    assert tts._queue.get_nowait() == "New turn sentence."
    tts.speak_sentence("Direct sentence.")
    assert not tts._cancel.is_set()


def test_pipeline_construct():
    pipe = VoicePipeline()
    assert not pipe.running
    assert pipe.context is not None
    assert pipe.activity.busy is False


def test_pipeline_start_requires_windows():
    pipe = VoicePipeline()
    if sys.platform == "win32":
        pytest.skip("Windows pipeline start is covered by the smoke script")
    with pytest.raises(RuntimeError, match="Windows"):
        pipe.start()
    pipe.stop()                               # safe when never started
    assert not pipe.running


def test_pipeline_event_sink_registration():
    pipe = VoicePipeline()
    seen = []
    pipe.add_event_sink(seen.append)
    pipe._emit(SpeechStart(timestamp=1.0))
    assert len(seen) == 1
    assert len(pipe.context) == 1


def test_pipeline_set_activity():
    pipe = VoicePipeline()
    pipe.set_agent_activity(talking=True, acting=True)
    assert pipe.activity.busy
    pipe.set_agent_activity(talking=False)
    assert pipe.activity.acting and not pipe.activity.talking


# -- backend resolution (max_headroom reuse) ----------------------------------------


def test_resolve_backend_root_explicit(tmp_path):
    (tmp_path / "providers").mkdir()
    (tmp_path / "core").mkdir()
    root = resolve_backend_root(str(tmp_path))
    assert root == tmp_path


def test_resolve_backend_root_missing_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="max_headroom"):
        resolve_backend_root(str(tmp_path))


def test_resolve_backend_root_env_override(tmp_path, monkeypatch):
    (tmp_path / "providers").mkdir()
    (tmp_path / "core").mkdir()
    monkeypatch.setenv(voice_backend.ENV_BACKEND_PATH, str(tmp_path))
    assert resolve_backend_root(None) == tmp_path


def test_resolve_backend_root_default_is_lab_path(monkeypatch):
    monkeypatch.delenv(voice_backend.ENV_BACKEND_PATH, raising=False)
    # Default points at the lab checkout; resolution only validates shape, so
    # assert the constant rather than requiring the path to exist on this box.
    assert voice_backend.DEFAULT_BACKEND_PATH.endswith("max_headroom")


def test_backend_load_requires_windows(tmp_path):
    (tmp_path / "providers").mkdir()
    (tmp_path / "core").mkdir()
    if sys.platform == "win32":
        pytest.skip("Windows engine load is covered by the smoke script")
    with pytest.raises(RuntimeError, match="Windows"):
        voice_backend.load_kokoro(tmp_path, voice="af_heart", speed=1.0)
    with pytest.raises(RuntimeError, match="Windows"):
        voice_backend.load_whisper(tmp_path, model="tiny", device="cpu", language="en")
    with pytest.raises(RuntimeError, match="Windows"):
        voice_backend.load_echo_guard(tmp_path)


# -- Kokoro TTS config + resample ----------------------------------------------------


def test_tts_config_kokoro_defaults():
    cfg = TtsConfig()
    assert cfg.voice == "af_heart"
    assert cfg.speed == 1.0
    assert cfg.lang == "en-us"
    assert cfg.silent is False


def test_tts_config_silent_and_nested_override():
    cfg = VoiceConfig(tts={"silent": True, "voice": "am_michael"})
    assert cfg.tts.silent is True
    assert cfg.tts.voice == "am_michael"
    assert cfg.tts.speed == 1.0          # untouched


def test_resample_identity_and_length():
    a = np.linspace(-1, 1, 2400, dtype=np.float32)
    assert resample(a, 24000, 24000) is a or np.array_equal(resample(a, 24000, 24000), a)
    out = resample(a, 24000, 16000)
    assert out.size == 1600
    assert out.dtype == np.float32
    # endpoints preserved (linear interp, endpoint=False keeps first sample)
    assert out[0] == pytest.approx(a[0], abs=1e-6)


def test_resample_empty():
    assert resample(np.zeros(0, dtype=np.float32), 24000, 16000).size == 0


def test_tts_silent_construct_no_backend():
    # Construction is platform-free and does not touch the backend.
    tts = SentenceTts(TtsConfig(silent=True))
    assert not tts.running
    assert tts.last_audio is None


# -- echo-guard barge-in gating (fake guard, no Windows) ------------------------------


class FakeEchoGuard:
    """Stands in for max_headroom core.echo.EchoGuard in headless tests."""

    def __init__(self, user_blocks: set[int], required: int = 2):
        self.user_blocks = user_blocks   # call indices that are a real voice
        self.required_blocks = required
        self.reset_calls = 0
        self._calls = 0

    def is_user_speech(self, samples, sr, level, when=None):
        idx = self._calls
        self._calls += 1
        return idx in self.user_blocks

    def note_output(self, *a, **k):
        pass

    def reset(self):
        self.reset_calls += 1


def _feed_blocks(pipe, n, level=0.1):
    from orbital_dive.voice.mic import AudioBlock
    for i in range(n):
        pipe._on_block(AudioBlock(samples=loud_block(level=level),
                                  timestamp=i * 0.1, sample_rate=16000))


class FakeStt:
    """Headless stand-in for StreamingStt (no Windows/model load)."""

    def transcribe(self, audio, *, is_final=False, timestamp=None):
        from orbital_dive.voice.stt import Transcript
        return Transcript(text="", timestamp=timestamp or 0.0,
                          duration=audio.size / 16000, is_final=is_final)

    def load(self):
        pass

    def close(self):
        pass


def _gating_pipe(user_blocks, required=2, talking=True):
    # Default onset_blocks=2: VAD onset lands on the 2nd loud block, by which
    # time the echo guard has judged two blocks (matching required_blocks=2).
    pipe = VoicePipeline()
    pipe.stt = FakeStt()                       # avoid real model load on finalize
    pipe._echo_guard = FakeEchoGuard(user_blocks=user_blocks, required=required)
    pipe._echo_required = required
    pipe.set_agent_activity(talking=talking)
    return pipe


def test_barge_in_gated_by_echo_guard_self_echo():
    # Agent talking; every mic block is self-echo (guard says not user).
    pipe = _gating_pipe(user_blocks=set(), required=2, talking=True)
    seen = []
    pipe.add_event_sink(seen.append)
    _feed_blocks(pipe, 6)
    assert not any(isinstance(e, BargeIn) for e in seen)
    assert pipe.barge_in.barge_ins == 0


def test_barge_in_passes_when_guard_hears_user():
    # Agent talking; guard calls blocks 0.. a different voice. The run reaches
    # the required count by VAD onset (block 1) -> barge-in fires.
    pipe = _gating_pipe(user_blocks={0, 1, 2, 3, 4, 5}, required=2, talking=True)
    seen = []
    pipe.add_event_sink(seen.append)
    _feed_blocks(pipe, 6)
    assert any(isinstance(e, BargeIn) for e in seen)
    assert pipe.barge_in.barge_ins == 1


def test_barge_in_ungated_when_agent_idle():
    # Guard present but agent not talking: onset always passes (no gating).
    pipe = _gating_pipe(user_blocks=set(), required=2, talking=False)
    seen = []
    pipe.add_event_sink(seen.append)
    _feed_blocks(pipe, 3)
    assert any(isinstance(e, SpeechStart) for e in seen)


def test_barge_in_ungated_without_guard():
    # No guard loaded (headless): onset passes even while talking.
    pipe = VoicePipeline(VoiceConfig(vad={"onset_blocks": 1}))
    pipe.stt = FakeStt()
    assert pipe._echo_guard is None
    pipe.set_agent_activity(talking=True)
    seen = []
    pipe.add_event_sink(seen.append)
    _feed_blocks(pipe, 3)
    assert any(isinstance(e, BargeIn) for e in seen)
