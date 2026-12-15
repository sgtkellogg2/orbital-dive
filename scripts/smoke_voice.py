"""Manual smoke test for the Phase 1 voice stage on Windows.

Run on the Cockpit PC, NOT inside WSL:

    python scripts/smoke_voice.py --self-test          # headless, no mic needed
    python scripts/smoke_voice.py --seconds 20         # live mic + TTS
    python scripts/smoke_voice.py --model base         # bigger Whisper model

--self-test synthesizes speech with SAPI, feeds it through the real
VAD -> streaming STT path (no microphone), and checks:

  1. Partials arrive while the utterance is in progress.
  2. The final transcript matches the spoken sentence.
  3. A stop keyword produces a StopKeyword event.
  4. Sentence-level TTS speaks each sentence and barge-in cancel stops it.

Live mode (default) opens the mic and prints voice events as you speak;
it also speaks a greeting via sentence TTS so you can test barge-in by
talking over it. Say "stop" to see the cancel event.

Exit code 0 = all checks passed. Nothing is written to disk.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from orbital_dive.config import load_settings
from orbital_dive.voice import (
    BargeIn,
    FinalTranscript,
    PartialTranscript,
    SpeechStart,
    StopKeyword,
    VoicePipeline,
)


def synth_speech(text: str) -> np.ndarray:
    """SAPI -> mono float32 16 kHz numpy (no disk). Windows only."""
    import win32com.client

    voice = win32com.client.Dispatch("SAPI.SpVoice")
    stream = win32com.client.Dispatch("SAPI.SpMemoryStream")
    fmt = win32com.client.Dispatch("SAPI.SpAudioFormat")
    fmt.Type = 22  # SAFT22kHz16BitMono
    stream.Format = fmt
    voice.AudioOutputStream = stream
    voice.Speak(text, 0)
    pcm = np.frombuffer(bytes(stream.GetData()), dtype=np.int16)
    audio = pcm.astype(np.float32) / 32768.0
    idx = np.linspace(0, len(audio) - 1, int(len(audio) * 16000 / 22050))
    return np.interp(idx, np.arange(len(audio)), audio).astype(np.float32)


def self_test(model: str) -> int:
    cfg = load_settings().voice
    cfg = cfg.model_copy(update={"stt": cfg.stt.model_copy(update={"model": model})})
    pipe = VoicePipeline(cfg)
    events = []
    pipe.add_event_sink(events.append)
    pipe.stt.load()
    print(f"Whisper {model} loaded.")

    # 1+2: partials + final on a normal instruction
    speech = synth_speech("Please open the browser and search for weather in Boston.")
    silence = np.zeros(8000, dtype=np.float32)
    audio = np.concatenate([silence, speech, silence])
    t0 = time.monotonic()
    pipe.feed_audio(audio, start_time=t0)
    partials = [e for e in events if isinstance(e, PartialTranscript)]
    finals = [e for e in events if isinstance(e, FinalTranscript)]
    print(f"  partials={len(partials)} finals={len(finals)}")
    for p in partials:
        print(f"    [partial] {p.text}")
    ok = True
    if not partials:
        print("FAIL: no partials emitted")
        ok = False
    if not finals:
        print("FAIL: no final transcript")
        ok = False
    else:
        final_text = finals[-1].text.lower()
        print(f"  final: {finals[-1].text!r}")
        if "browser" not in final_text or "boston" not in final_text:
            print("FAIL: final transcript missing expected words")
            ok = False

    # 3: stop keyword
    events.clear()
    pipe.context.clear()
    stop_speech = synth_speech("Stop the current task.")
    pipe.feed_audio(np.concatenate([silence, stop_speech, silence]),
                    start_time=time.monotonic())
    stops = [e for e in events if isinstance(e, StopKeyword)]
    if not stops:
        print("FAIL: stop keyword not detected")
        ok = False
    else:
        print(f"  stop keyword: {stops[0].keyword!r} in {stops[0].text!r}")

    # 4: sentence TTS + barge-in cancel
    pipe.tts.start()
    spoken = []
    pipe.tts.add_sink(lambda s, c: spoken.append((s, c)))
    pipe.tts.speak("First sentence plays. Second sentence gets cut off. Third never plays.")
    time.sleep(2.8)  # first sentence ~2.5s, second playing
    pipe.tts.cancel()
    pipe.tts.wait_idle(timeout=3.0)
    time.sleep(0.3)
    completed = [s for s, c in spoken if c]
    cancelled = [s for s, c in spoken if not c]
    print(f"  TTS completed={len(completed)} cancelled={len(cancelled)}")
    if not completed:
        print("FAIL: no sentence completed before cancel")
        ok = False
    if not cancelled:
        print("FAIL: cancel did not stop/drop any sentence")
        ok = False
    # recovery: speak again after cancel
    spoken.clear()
    pipe.tts.speak_sentence("Recovery works.")
    pipe.tts.wait_idle(timeout=5.0)
    if not any(c for _, c in spoken):
        print("FAIL: TTS did not recover after cancel")
        ok = False
    else:
        print("  TTS recovery OK")

    # 5: barge-in while the agent is talking -> pause + TTS cancel + stop keyword
    events.clear()
    pipe.context.clear()
    pipe.set_agent_activity(talking=True)
    pipe.tts.speak_sentence("A long agent sentence that should be interrupted by the user.")
    time.sleep(0.3)  # TTS now speaking
    barge_speech = synth_speech("Stop that right now.")
    pipe.feed_audio(np.concatenate([silence, barge_speech, silence]),
                    start_time=time.monotonic())
    barges = [e for e in events if isinstance(e, BargeIn)]
    stops2 = [e for e in events if isinstance(e, StopKeyword)]
    pipe.tts.wait_idle(timeout=3.0)
    print(f"  barge-ins={len(barges)} stop-keywords={len(stops2)} "
          f"tts-cancelled={pipe.tts.sentences_cancelled}")
    if not barges:
        print("FAIL: speech during TTS did not trigger barge-in")
        ok = False
    if not stops2:
        print("FAIL: stop keyword during barge-in not detected")
        ok = False
    if pipe.tts.speaking:
        print("FAIL: TTS still speaking after barge-in")
        ok = False
    pipe.tts.stop()
    pipe.stop()
    print("SELF-TEST", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def live(seconds: float, model: str) -> int:
    cfg = load_settings().voice
    cfg = cfg.model_copy(update={"stt": cfg.stt.model_copy(update={"model": model})})
    pipe = VoicePipeline(cfg)

    def on_event(event):
        print(f"  {event.describe()}")
        if isinstance(event, StopKeyword):
            print("  -> orchestrator would cancel the current action sequence")
        elif isinstance(event, BargeIn):
            print("  -> orchestrator would pause the loop")

    pipe.add_event_sink(on_event)
    try:
        pipe.start()
    except Exception as exc:
        print(f"FAIL: pipeline start: {exc!r}")
        return 1
    print(f"Voice pipeline live ({model}). Speak into the mic; say 'stop' to cancel.")
    # Greet via sentence TTS so the user can barge-in over it.
    pipe.speak("Hello. I am listening. Talk over me to test barge in, or say stop to cancel.")
    pipe.flush_speech()
    t_end = time.monotonic() + seconds
    try:
        while time.monotonic() < t_end:
            time.sleep(0.5)
            # keep activity.talking in sync with TTS state
            pipe.set_agent_activity(talking=pipe.tts.speaking)
    except KeyboardInterrupt:
        pass
    finally:
        pipe.stop()
    n_finals = sum(1 for e in pipe.context.events() if isinstance(e, FinalTranscript))
    n_partials = sum(1 for e in pipe.context.events() if isinstance(e, PartialTranscript))
    print(f"Done: {n_partials} partials, {n_finals} finals, "
          f"{pipe.barge_in.barge_ins} barge-ins, {pipe.barge_in.stop_keywords} stop keywords.")
    if pipe.mic.blocks_delivered == 0:
        print("FAIL: no mic blocks delivered")
        return 1
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true",
                        help="headless check: SAPI-synthesized audio through VAD+STT")
    parser.add_argument("--seconds", type=float, default=20.0)
    parser.add_argument("--model", default=None, help="Whisper model (default tiny)")
    args = parser.parse_args()
    if sys.platform != "win32":
        print("This smoke test must run on Windows (mic, Whisper, SAPI).")
        return 1
    model = args.model or load_settings().voice.stt.model
    if args.self_test:
        return self_test(model)
    return live(args.seconds, model)


if __name__ == "__main__":
    raise SystemExit(main())
