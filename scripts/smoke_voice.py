"""Silent smoke test for the Phase 1 voice stage on Windows.

Run on the Cockpit PC under max_headroom's agent/.venv (it provides Kokoro,
faster-whisper and the echo guard), NOT inside WSL:

    C:\\Users\\sgtke\\code\\max_headroom\\agent\\.venv\\Scripts\\python.exe \
        scripts\\smoke_voice.py --self-test

NO audible output: TTS runs in silent mode (synthesis only, no output device),
and checks inspect buffers/durations/energies and write WAV files. This is the
development-time check the human asked for — never win32com/SAPI speak, never
audio playback.

--self-test synthesizes speech with the reused Kokoro engine, feeds it through
the real VAD -> streaming STT path (no microphone), and checks:

  1. Partials arrive while the utterance is in progress.
  2. The final transcript matches the spoken sentence.
  3. A stop keyword produces a StopKeyword event.
  4. Sentence-level TTS synthesizes each sentence (silent) and barge-in cancel
     drops the queue; recovery speaks again after cancel.
  5. Barge-in while the agent is talking pauses the loop and cancels TTS.
  6. The real self-echo guard rejects the agent's own audio played back into
     the mic, but detects a distinct user voice (silent buffer comparison).

WAV files for the synthesized sentences are written to --wav-dir (default: a
temp folder) so they can be inspected offline. Exit code 0 = all checks passed.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from orbital_dive.config import load_settings
from orbital_dive.voice import (
    BargeIn,
    FinalTranscript,
    PartialTranscript,
    StopKeyword,
    VoicePipeline,
    resample,
)


def write_wav(path: Path, samples: np.ndarray, rate: int) -> None:
    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)


def synth_speech(pipe: VoicePipeline, text: str) -> tuple[np.ndarray, int]:
    """Kokoro -> mono float32 (silent, no playback). Returns (audio, rate)."""
    samples, sr = pipe.tts._kokoro.create(
        text, voice=pipe.cfg.tts.voice, speed=pipe.cfg.tts.speed, lang=pipe.cfg.tts.lang
    )
    return np.asarray(samples, dtype=np.float32).reshape(-1), sr


def audio_stats(a: np.ndarray, sr: int) -> str:
    rms = float(np.sqrt(np.mean(np.square(a)))) if a.size else 0.0
    peak = float(np.max(np.abs(a))) if a.size else 0.0
    return f"dur={a.size / sr:.2f}s rms={rms:.4f} peak={peak:.3f}"


def self_test(model: str, wav_dir: Path) -> int:
    cfg = load_settings().voice
    cfg = cfg.model_copy(update={
        "stt": cfg.stt.model_copy(update={"model": model}),
        "tts": cfg.tts.model_copy(update={"silent": True}),  # NO playback
    })
    pipe = VoicePipeline(cfg)
    events = []
    pipe.add_event_sink(events.append)
    spoken = []
    pipe.tts.add_sink(lambda s, c: spoken.append((s, c)))  # before start: no race
    pipe.stt.load()
    pipe.tts.start()                 # silent: loads Kokoro, opens no device
    print(f"Whisper {model} + Kokoro loaded (silent).")
    ok = True
    wav_dir.mkdir(parents=True, exist_ok=True)

    # 1+2: partials + final on a normal instruction
    text = "Please open the browser and search for weather in Boston."
    speech, sr = synth_speech(pipe, text)
    write_wav(wav_dir / "instruction.wav", speech, sr)
    print(f"  synth instruction: {audio_stats(speech, sr)}")
    speech16 = resample(speech, sr, 16000)
    silence = np.zeros(8000, dtype=np.float32)
    audio = np.concatenate([silence, speech16, silence])
    pipe.feed_audio(audio, start_time=time.monotonic())
    partials = [e for e in events if isinstance(e, PartialTranscript)]
    finals = [e for e in events if isinstance(e, FinalTranscript)]
    print(f"  partials={len(partials)} finals={len(finals)}")
    for p in partials:
        print(f"    [partial] {p.text}")
    if not partials:
        print("FAIL: no partials emitted"); ok = False
    if not finals:
        print("FAIL: no final transcript"); ok = False
    else:
        final_text = finals[-1].text.lower()
        print(f"  final: {finals[-1].text!r}")
        if "browser" not in final_text or "boston" not in final_text:
            print("FAIL: final transcript missing expected words"); ok = False

    # 3: stop keyword
    events.clear(); pipe.context.clear()
    stop_speech, sr = synth_speech(pipe, "Stop the current task.")
    write_wav(wav_dir / "stop.wav", stop_speech, sr)
    pipe.feed_audio(np.concatenate([silence, resample(stop_speech, sr, 16000), silence]),
                    start_time=time.monotonic())
    stops = [e for e in events if isinstance(e, StopKeyword)]
    if not stops:
        print("FAIL: stop keyword not detected"); ok = False
    else:
        print(f"  stop keyword: {stops[0].keyword!r} in {stops[0].text!r}")

    # 4: sentence TTS (silent synthesis) + barge-in cancel + recovery
    spoken.clear()
    pipe.tts.speak("First sentence plays. Second sentence gets cut off. Third never plays.")
    pipe.tts.wait_idle(timeout=15.0)
    completed = [s for s, c in spoken if c]
    print(f"  TTS synthesized={len(completed)} (silent)")
    if len(completed) != 3:
        print("FAIL: expected 3 sentences synthesized"); ok = False
    if pipe.tts.last_audio is None or pipe.tts.last_audio.size == 0:
        print("FAIL: no synthesized audio buffer"); ok = False
    else:
        print(f"  last sentence buffer: {audio_stats(pipe.tts.last_audio, pipe.tts.last_sample_rate)}")
    # cancel drops queued sentences
    spoken.clear()
    pipe.tts.speak("One. Two. Three. Four.")
    pipe.tts.cancel()
    pipe.tts.wait_idle(timeout=10.0)
    cancelled = [s for s, c in spoken if not c]
    print(f"  TTS cancelled-on-barge-in={len(cancelled)}")
    if not cancelled:
        print("FAIL: cancel did not drop any queued sentence"); ok = False
    # recovery
    spoken.clear()
    pipe.tts.speak_sentence("Recovery works.")
    pipe.tts.wait_idle(timeout=10.0)
    if not any(c for _, c in spoken):
        print("FAIL: TTS did not recover after cancel"); ok = False
    else:
        print("  TTS recovery OK")

    # 5: barge-in while the agent is talking -> pause + TTS cancel
    events.clear(); pipe.context.clear()
    pipe.set_agent_activity(talking=True)
    barge_speech, sr = synth_speech(pipe, "Stop that right now.")
    pipe.feed_audio(np.concatenate([silence, resample(barge_speech, sr, 16000), silence]),
                    start_time=time.monotonic())
    barges = [e for e in events if isinstance(e, BargeIn)]
    stops2 = [e for e in events if isinstance(e, StopKeyword)]
    print(f"  barge-ins={len(barges)} stop-keywords={len(stops2)}")
    if not barges:
        print("FAIL: speech during TTS did not trigger barge-in"); ok = False
    if not stops2:
        print("FAIL: stop keyword during barge-in not detected"); ok = False

    # 6: real self-echo guard (silent). Feed Kokoro output to the guard and
    # check the mic hearing that SAME audio back is rejected as self-echo,
    # while a DIFFERENT sentence is detected as a user voice. This is the
    # acoustic heart of barge-in: no playback, pure buffer comparison.
    from orbital_dive.voice import backend
    root = backend.resolve_backend_root(cfg.backend_path)
    guard = backend.load_echo_guard(root)
    echo_a, sr_a = synth_speech(pipe, "The quick brown fox jumps over the lazy dog near the river bank.")
    echo_b, sr_b = synth_speech(pipe, "Please open the browser and search for weather in Boston today.")
    write_wav(wav_dir / "echo_self.wav", echo_a, sr_a)
    write_wav(wav_dir / "echo_user.wav", echo_b, sr_b)
    out_blk = max(1, int(sr_a * 0.05))
    mic_blk = max(1, int(16000 * 0.05))
    a16 = resample(echo_a, sr_a, 16000)
    b16 = resample(echo_b, sr_b, 16000)
    t = 0.0
    echo_called = 0
    n_out = echo_a.size // out_blk
    for i in range(n_out):
        out = echo_a[i * out_blk:(i + 1) * out_blk]
        lvl = float(np.sqrt(np.mean(np.square(out))))
        guard.note_output(out, sr_a, lvl, when=t)
        mic = a16[i * mic_blk:(i + 1) * mic_blk]
        mlvl = float(np.sqrt(np.mean(np.square(mic)))) if mic.size else 0.0
        if guard.is_user_speech(mic, 16000, mlvl, when=t):
            echo_called += 1
        t += 0.05
    user_called = 0
    n_user = min(20, b16.size // mic_blk)
    for i in range(n_user):
        mic = b16[i * mic_blk:(i + 1) * mic_blk]
        mlvl = float(np.sqrt(np.mean(np.square(mic))))
        if guard.is_user_speech(mic, 16000, mlvl, when=t):
            user_called += 1
        t += 0.05
    print(f"  echo-guard: self-echo called-user={echo_called}/{n_out} "
          f"distinct-voice called-user={user_called}/{n_user} "
          f"(required_blocks={guard.required_blocks})")
    if echo_called > 0:
        print("FAIL: echo guard mistook self-echo for a user voice"); ok = False
    if user_called == 0:
        print("FAIL: echo guard did not detect a distinct user voice"); ok = False

    pipe.tts.stop()
    pipe.stop()
    print(f"WAV files written to {wav_dir}")
    print("SELF-TEST", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true",
                        help="headless silent check: Kokoro audio through VAD+STT")
    parser.add_argument("--model", default=None, help="Whisper model (default tiny)")
    parser.add_argument("--wav-dir", default=None,
                        help="where to write synthesized WAV files (default: temp)")
    args = parser.parse_args()
    if sys.platform != "win32":
        print("This smoke test must run on Windows (Kokoro, Whisper, mic).")
        return 1
    if not args.self_test:
        print("Only --self-test is supported (silent; no audible playback during development).")
        return 1
    model = args.model or load_settings().voice.stt.model
    wav_dir = Path(args.wav_dir) if args.wav_dir else Path(tempfile.mkdtemp(prefix="orbital_voice_"))
    return self_test(model, wav_dir)


if __name__ == "__main__":
    raise SystemExit(main())
