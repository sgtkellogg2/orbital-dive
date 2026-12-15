"""Phase 1 voice: streaming STT partials, sentence-level TTS, barge-in.

Pipeline wiring: MicCapture -> EnergyVad -> StreamingStt (partials + final)
-> VoiceEvents for the orchestrator (T-1548). SentenceTts speaks planner
output sentence-by-sentence; BargeInController pauses the loop on user
speech and cancels actions on a stop keyword.

Pure decision logic (VAD, events, barge-in, sentence splitting, partial
clock) is platform-free and unit-tested anywhere. The hardware/model
wrappers (mic, Whisper, SAPI) construct on any platform but start()/load()
require Windows — same convention as the capture stage.
"""

from .barge import AgentActivity, BargeInController
from .config import (
    BargeInConfig,
    MicConfig,
    SttConfig,
    TtsConfig,
    VadConfig,
    VoiceConfig,
)
from .events import (
    BargeIn,
    FinalTranscript,
    PartialTranscript,
    SpeechEnd,
    SpeechStart,
    StopKeyword,
    VoiceContext,
    VoiceEvent,
    VoiceEventSink,
    find_stop_keyword,
)
from .mic import AudioBlock, MicCapture
from .pipeline import VoicePipeline
from .stt import PartialClock, StreamingStt, Transcript
from .tts import SentenceTts, split_sentences
from .vad import EnergyVad, VadTransition, block_rms

__all__ = [
    "AgentActivity", "AudioBlock", "BargeIn", "BargeInConfig",
    "BargeInController", "EnergyVad", "FinalTranscript", "MicCapture",
    "MicConfig", "PartialClock", "PartialTranscript", "SentenceTts",
    "SpeechEnd", "SpeechStart", "StopKeyword", "StreamingStt", "SttConfig",
    "Transcript", "TtsConfig", "VadConfig", "VadTransition", "VoiceConfig",
    "VoiceContext", "VoiceEvent", "VoiceEventSink", "VoicePipeline",
    "block_rms", "find_stop_keyword", "split_sentences",
]
