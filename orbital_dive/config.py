"""Central knobs: frame rates, resolutions, model endpoints, budgets.

Values follow the design doc: capture native, feed downscaled, gate the
VLM on change, keep the 2B vision model inside a 2-4 GB VRAM budget so it
never starves the conversational model. Voice (Phase 1) defaults live in
voice/config.py and are attached here so load_settings() returns one object.

Secrets never live in this repo: the planner API key is supplied via the
ORBITAL_PLANNER_API_KEY environment variable (see PlannerConfig.api_key).
"""

import os

from pydantic import BaseModel, SecretStr

from .voice.config import VoiceConfig

# Env override for the planner API key (T-1563). Read from the environment
# only — never committed, logged or echoed.
ENV_PLANNER_API_KEY = "ORBITAL_PLANNER_API_KEY"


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
    # Optional API key for the Strata endpoint (sent as Authorization: Bearer).
    # None = no auth header. Set it in config, or override via the
    # ORBITAL_PLANNER_API_KEY env var (applied by load_settings()). SecretStr
    # keeps the value out of reprs, dumps and logs.
    api_key: SecretStr | None = None
    reasoning: bool = False          # control turns stay near-instant
    timeout: float = 30.0            # seconds per request (connect/read/write/pool)
    max_retries: int = 2             # retries for transient failures (5xx/429/network)
    retry_backoff: float = 0.5       # base seconds, doubles per attempt
    max_tokens: int = 1024
    temperature: float = 0.2


class GuardConfig(BaseModel):
    endpoint: str = "http://192.168.1.212:8080/v1"  # local model server
    model: str = "guard"
    timeout: float = 5.0             # guard calls must stay fast; fallback on timeout


class SafetyConfig(BaseModel):
    gate_pause_seconds: float = 3.0  # preview time before irreversible actions
    cancel_between_micro_actions: bool = True
    user_idle_seconds: float = 1.5   # human input counts as active until this idle
    pause_on_user_input: bool = True # yield the desktop while the human is active
    cancel_on_user_input: bool = True  # input during a preview pause cancels it
    guard_min_confidence: float = 0.6  # below this, queue for human confirmation
    guard_all_actions: bool = False  # score reversible actions too (slower)
    confirm_timeout_seconds: float = 120.0  # queued actions expire unapproved


class LoopConfig(BaseModel):
    """Closed-loop budgets and session-log knobs (T-1548)."""

    steps_per_turn: int = 8          # max planner steps executed per turn
    turn_wall_seconds: float = 60.0  # wall-clock cap per turn (checked between steps)
    max_turns: int = 0               # run_turns() cap; 0 = until stopped
    reobserve_settle_seconds: float = 0.4  # let the screen settle after a plan
    idle_poll_seconds: float = 0.2   # wait-for-instruction poll interval
    context_max_chars: int = 6000    # planner context budget (text only)
    context_max_history: int = 12    # turn records kept in the context
    session_dir: str = "sessions"    # JSONL session logs (git-ignored)


class Settings(BaseModel):
    capture: CaptureConfig = CaptureConfig()
    vision: VisionConfig = VisionConfig()
    ocr: OcrConfig = OcrConfig()
    planner: PlannerConfig = PlannerConfig()
    safety: SafetyConfig = SafetyConfig()
    guard: GuardConfig = GuardConfig()
    voice: VoiceConfig = VoiceConfig()
    loop: LoopConfig = LoopConfig()


def load_settings() -> Settings:
    """Load settings with env-var overrides.

    Currently only the planner API key is overridden: a non-empty
    ORBITAL_PLANNER_API_KEY wins over any config value. The key is read
    from the environment only — never committed, logged or echoed.
    """
    settings = Settings()
    env_key = os.environ.get(ENV_PLANNER_API_KEY, "").strip()
    if env_key:
        settings.planner = settings.planner.model_copy(
            update={"api_key": SecretStr(env_key)})
    return settings
