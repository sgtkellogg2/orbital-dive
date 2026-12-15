"""Voice stage knobs: mic capture, VAD, streaming STT, sentence TTS, barge-in.

Phase 1 latency polish. Defaults follow the design doc: local Whisper
streaming (no cloud STT), sentence-level TTS so speech starts before the
planner finishes, and barge-in that pauses the loop on user speech.

The STT model runs on CPU int8 by default so it never starves the
conversational model's VRAM budget; ``device="cuda"`` is available when
the CUDA runtime libraries are present.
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
    voice: str | None = None         # SAPI voice name substring; None = default
    rate: int = 0                    # -10..10
    volume: int = 100                # 0..100
    poll_ms: int = 50                # completion poll granularity (barge-in latency)
    sentence_enders: str = ".!?"     # flush buffered tokens on these


class BargeInConfig(BaseModel):
    stop_keywords: list[str] = Field(
        default_factory=lambda: ["stop", "cancel", "never mind"]
    )
    pause_on_speech: bool = True     # SpeechStart while agent active -> pause
    cancel_tts_on_barge_in: bool = True


class VoiceConfig(BaseModel):
    mic: MicConfig = MicConfig()
    vad: VadConfig = VadConfig()
    stt: SttConfig = SttConfig()
    tts: TtsConfig = TtsConfig()
    barge_in: BargeInConfig = BargeInConfig()
