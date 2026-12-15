"""Voice stage knobs: mic capture, VAD, streaming STT, sentence TTS, barge-in.

Phase 1 latency polish. Defaults follow the design doc: local Whisper
streaming (no cloud STT), sentence-level TTS so speech starts before the
planner finishes, and barge-in that pauses the loop on user speech.

The STT and TTS engines are reused from the max_headroom voice avatar on the
Cockpit PC (Kokoro neural TTS + faster-whisper STT); ``backend_path`` points
at that checkout. The STT model runs on CPU int8 by default so it never
starves the conversational model's VRAM budget; ``device="cuda"`` is available
when the CUDA runtime libraries are present. Kokoro likewise prefers CUDA via
onnxruntime-gpu and falls back to CPU.
"""

from pydantic import BaseModel, Field


class MicConfig(BaseModel):
    sample_rate: int = 16000         # Whisper expects 16 kHz mono float32
    block_ms: int = 100              # callback block size (1600 samples)
    device: int | str | None = None  # sounddevice index/name; None = default


class VadConfig(BaseModel):
    rms_threshold: float = 0.01      # block RMS above this = speech
    onset_blocks: int = 2            # consecutive loud blocks to start (200 ms)
    silence_blocks: int = 6          # consecutive quiet blocks to end (600 ms)
    preroll_blocks: int = 5          # quiet blocks kept before onset (500 ms)
    max_utterance_seconds: float = 30.0  # hard cap; force-finalize beyond


class SttConfig(BaseModel):
    model: str = "tiny"              # faster-whisper model size (tiny/base/...)
    device: str = "cpu"              # cpu keeps VRAM free for the planner
    compute_type: str = "int8"
    language: str = "en"             # fixed language skips detection latency
    beam_size: int = 1               # greedy: fastest partials
    partial_interval: float = 0.5    # seconds between partial re-transcribes
    no_speech_threshold: float = 0.6  # drop segments likelier silence than speech


class TtsConfig(BaseModel):
    # Kokoro neural TTS (reused from max_headroom). ``voice`` is a Kokoro voice
    # name (af_heart, am_michael, bf_emma, ...); ``speed`` is 0.5..2.0.
    voice: str = "af_heart"
    speed: float = 1.0
    lang: str = "en-us"              # espeak-ng phonemizer locale
    # Optional explicit model/voices files; None = the pipecat cache the avatar
    # already populated (~/.cache/pipecat/kokoro-onnx).
    model_path: str | None = None
    voices_path: str | None = None
    sentence_enders: str = ".!?"     # flush buffered tokens on these
    # Playback: sounddevice output device (None = default). ``silent`` skips
    # playback entirely (synthesis only) for headless/silent testing.
    output_device: int | str | None = None
    silent: bool = False


class BargeInConfig(BaseModel):
    stop_keywords: list[str] = Field(
        default_factory=lambda: ["stop", "cancel", "never mind"]
    )
    pause_on_speech: bool = True     # SpeechStart while agent active -> pause
    cancel_tts_on_barge_in: bool = True
    # Self-echo guard (max_headroom core.echo): while the agent speaks, ignore
    # mic blocks that are just its own voice returning through the speakers.
    echo_guard: bool = True


class VoiceConfig(BaseModel):
    # max_headroom checkout root providing the Kokoro/Whisper/echo engines.
    # None = $ORBITAL_VOICE_BACKEND, else the lab default path.
    backend_path: str | None = None
    mic: MicConfig = MicConfig()
    vad: VadConfig = VadConfig()
    stt: SttConfig = SttConfig()
    tts: TtsConfig = TtsConfig()
    barge_in: BargeInConfig = BargeInConfig()
