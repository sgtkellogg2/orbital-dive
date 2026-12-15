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
