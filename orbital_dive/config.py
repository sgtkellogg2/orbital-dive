"""Central knobs: frame rates, resolutions, model endpoints, budgets.

Values follow the design doc: capture native, feed downscaled, gate the
VLM on change, keep the 2B vision model inside a 2-4 GB VRAM budget so it
never starves the conversational model. Voice (Phase 1) defaults live in
voice/config.py and are attached here so load_settings() returns one object.
"""

from pydantic import BaseModel

from .voice.config import VoiceConfig


class CaptureConfig(BaseModel):
    fps: float = 5.0                 # 2-10 fps rolling capture
    native_seconds_kept: float = 2.0 # native frames kept for crops
    downscaled_size: tuple[int, int] = (1920, 1080)  # feed size for the VLM
    diff_threshold: float = 0.02     # fraction of changed pixels = an event


class VisionConfig(BaseModel):
    endpoint: str = "http://192.168.1.212:8080/v1"  # local model server
    model: str = "2b-vision"
    max_hz: float = 2.0              # real VLM inference budget
    timeout: float = 30.0            # seconds per request (connect/read/write/pool)
    max_retries: int = 1             # retries for transient failures (5xx/429/network)
    retry_backoff: float = 0.5       # base seconds, doubles per attempt
    max_tokens: int = 256            # summaries stay compact: text only to planner
    temperature: float = 0.2


class OcrConfig(BaseModel):
    tesseract_cmd: str = ""          # empty = PATH / default Windows install dir
    lang: str = "eng"
    psm: int = 6                     # assume a uniform block of text (crop ROI)
    min_upscale_height: int = 32     # tiny crops upscaled before OCR (never downscaled)


class PlannerConfig(BaseModel):
    endpoint: str = "http://192.168.1.212:8080/v1"  # Strata
    model: str = "planner"
    reasoning: bool = False          # control turns stay near-instant
    timeout: float = 30.0            # seconds per request (connect/read/write/pool)
    max_retries: int = 2             # retries for transient failures (5xx/429/network)
    retry_backoff: float = 0.5       # base seconds, doubles per attempt
    max_tokens: int = 1024
    temperature: float = 0.2


class SafetyConfig(BaseModel):
    gate_pause_seconds: float = 3.0  # preview time before irreversible actions
    cancel_between_micro_actions: bool = True


class Settings(BaseModel):
    capture: CaptureConfig = CaptureConfig()
    vision: VisionConfig = VisionConfig()
    ocr: OcrConfig = OcrConfig()
    planner: PlannerConfig = PlannerConfig()
    safety: SafetyConfig = SafetyConfig()
    voice: VoiceConfig = VoiceConfig()


def load_settings() -> Settings:
    """Load settings; env-var overrides come later (Phase 2)."""
    return Settings()
