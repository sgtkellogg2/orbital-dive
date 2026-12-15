# Orbital Dive setup on Windows (the real runtime).
# Run from the repo root: powershell -File scripts/setup.ps1
$ErrorActionPreference = "Stop"
python --version
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
pytest

# Voice (Phase 1) reuses the max_headroom voice avatar's engines (Kokoro neural
# TTS + local Whisper STT + self-echo guard). Those heavy engines live in
# max_headroom's agent\.venv, NOT this venv. Run the voice stage / silent smoke
# under that interpreter, e.g.:
#   C:\Users\sgtke\code\max_headroom\agent\.venv\Scripts\python.exe scripts\smoke_voice.py --self-test
# Point ORBITAL_VOICE_BACKEND (or VoiceConfig.backend_path) at the checkout if
# it is not the lab default C:\Users\sgtke\code\max_headroom. See README.
