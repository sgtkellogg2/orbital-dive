"""Bridge to the max_headroom voice pipeline (the lab's working STT/TTS).

The Cockpit PC already runs a local, offline voice avatar (max_headroom) with
a Kokoro neural TTS and a faster-whisper STT, plus a self-echo guard. Phase 1
voice reuses those engines rather than rolling its own synthesis/recognition:
this module locates the max_headroom checkout, puts its CUDA DLLs on the
loader path, and hands back the loaded engines. Nothing here synthesizes or
recognizes on its own — it only imports and constructs what max_headroom
already ships.

Resolution order for the checkout root:
  1. ``VoiceConfig.backend_path`` (explicit override),
  2. ``ORBITAL_VOICE_BACKEND`` environment variable,
  3. the lab default ``C:\\Users\\sgtke\\code\\max_headroom``.

The heavy engines (kokoro_onnx / pipecat / faster_whisper) live in
max_headroom's ``agent/.venv``. The voice stage is meant to run under that
interpreter (see scripts/setup.ps1 and the README voice section); importing
this module never pulls them in — only ``load_*`` does, and only on Windows.
Construction and path resolution are platform-free and unit-testable.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

logger = logging.getLogger(__name__)

# Lab default: the voice avatar app on the Cockpit PC.
DEFAULT_BACKEND_PATH = r"C:\Users\sgtke\code\max_headroom"
ENV_BACKEND_PATH = "ORBITAL_VOICE_BACKEND"


def resolve_backend_root(explicit: str | None = None) -> Path:
    """Return the max_headroom checkout root (no import, no Windows needed).

    Raises FileNotFoundError when the path does not look like a max_headroom
    checkout (missing providers/ or core/), so a misconfigured path fails loud
    at load time rather than as a confusing ImportError deep in a wrapper.
    """
    candidate = explicit or os.environ.get(ENV_BACKEND_PATH) or DEFAULT_BACKEND_PATH
    root = Path(candidate).expanduser()
    if not (root / "providers").is_dir() or not (root / "core").is_dir():
        raise FileNotFoundError(
            f"max_headroom voice backend not found at {root!r} "
            f"(expected providers/ and core/). Set VoiceConfig.backend_path "
            f"or ${ENV_BACKEND_PATH} to the checkout root."
        )
    return root


def _require_windows(what: str) -> None:
    if sys.platform != "win32":
        raise RuntimeError(
            f"{what} requires Windows (the voice engines run on the Cockpit "
            f"PC); run on Windows, not inside WSL."
        )


def _ensure_on_path(root: Path) -> None:
    """Make ``core`` / ``providers`` importable from the max_headroom root."""
    for p in (str(root), str(root / "agent")):
        if p not in sys.path:
            sys.path.insert(0, p)


def _add_cuda_dlls(root: Path) -> None:
    """Put pip-installed CUDA DLLs on the Windows loader path.

    onnxruntime-gpu / ctranslate2 report a GPU even when cublas64_12.dll is
    not findable; the nvidia-* wheels drop DLLs under site-packages/nvidia/*/bin.
    Mirrors max_headroom agent/run.py:add_nvidia_dlls. Best-effort: a CPU-only
    install simply has no nvidia/ folder and this is a no-op.
    """
    site = root / "agent" / ".venv" / "Lib" / "site-packages" / "nvidia"
    if not site.exists():
        # Fall back to the running interpreter's site-packages (when orbital
        # runs inside max_headroom's venv, sys.prefix already points there).
        site = Path(sys.prefix) / "Lib" / "site-packages" / "nvidia"
    if not site.exists():
        return
    bins = [p for p in site.glob("*/bin") if p.is_dir()]
    bins += [p for p in site.glob("*/lib") if p.is_dir()]
    for folder in bins:
        os.environ["PATH"] = str(folder) + os.pathsep + os.environ.get("PATH", "")
        try:
            os.add_dll_directory(str(folder))
        except (OSError, AttributeError):
            pass


def prepare_backend(root: Path) -> None:
    """Idempotent: path + CUDA DLL setup before importing any engine."""
    _ensure_on_path(root)
    _add_cuda_dlls(root)


def load_kokoro(root: Path, *, voice: str, speed: float,
                model_path: str | None = None, voices_path: str | None = None):
    """Construct max_headroom's Kokoro TTS service and return its engine.

    Returns the ``kokoro_onnx.Kokoro`` object (``svc._kokoro``) — the same
    object the avatar's TTS holds — so synthesis goes through the exact model
    and voice the lab already uses. ``model_path``/``voices_path`` default to
    the pipecat cache (``~/.cache/pipecat/kokoro-onnx``) the avatar populated.
    """
    _require_windows("Kokoro TTS")
    prepare_backend(root)
    try:
        from pipecat.services.kokoro.tts import KokoroTTSService
    except ImportError as exc:
        raise RuntimeError(
            "Kokoro TTS unavailable: pipecat/kokoro_onnx not importable. Run "
            "the voice stage under max_headroom's agent/.venv (see README)."
        ) from exc
    # kokoro-onnx otherwise tries TensorRT first, fails, and lands on CPU.
    # Prefer CUDA when present (the avatar runs it on the 3080); CPU otherwise.
    try:
        import onnxruntime as ort
        if "CUDAExecutionProvider" in ort.get_available_providers():
            os.environ.setdefault("ONNX_PROVIDER", "CUDAExecutionProvider")
    except ImportError:
        pass
    kwargs = {}
    if model_path:
        kwargs["model_path"] = model_path
    if voices_path:
        kwargs["voices_path"] = voices_path
    svc = KokoroTTSService(
        settings=KokoroTTSService.Settings(voice=voice, speed=speed), **kwargs
    )
    return svc._kokoro


def load_whisper(root: Path, *, model: str, device: str, language: str):
    """Construct max_headroom's local Whisper STT provider (no cloud).

    Returns a ``providers.stt_whisper.WhisperSTT`` configured for the local
    backend. Its ``_model`` (a faster_whisper.WhisperModel) is loaded lazily
    via ``_ensure_model``; the wrapper drives that and the segment generator.
    """
    _require_windows("Whisper STT")
    prepare_backend(root)
    try:
        from providers.stt_whisper import WhisperSTT
    except ImportError as exc:
        raise RuntimeError(
            "Whisper STT unavailable: max_headroom providers not importable. "
            "Run the voice stage under max_headroom's agent/.venv (see README)."
        ) from exc
    return WhisperSTT({
        "backend": "local",
        "model": model,
        "device": device,
        "language": language,
    })


def load_echo_guard(root: Path):
    """Return a fresh max_headroom ``core.echo.EchoGuard`` (self-echo guard).

    The guard tells the user's voice apart from the agent's own TTS coming
    back through the speakers, so barge-in does not trigger on self-echo.
    """
    _require_windows("Echo guard")
    prepare_backend(root)
    from core.echo import EchoGuard
    return EchoGuard()
