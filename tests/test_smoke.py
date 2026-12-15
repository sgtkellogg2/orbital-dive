"""Smoke tests that pass on any platform (Windows APIs are stubs)."""

from orbital_dive import __version__
from orbital_dive.config import load_settings
from orbital_dive.safety.gate import DangerousActionGate


def test_version():
    assert __version__ == "0.1.0"


def test_settings_defaults():
    s = load_settings()
    assert 2.0 <= s.capture.fps <= 10.0
    assert s.capture.downscaled_size[0] <= 1920


def test_gate_blocks_irreversible():
    gate = DangerousActionGate()
    assert gate.check("delete file", "x").allowed is False
    assert gate.check("click button", "ok").allowed is True
