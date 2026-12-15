"""Smoke tests that pass on any platform (Windows APIs are stubs)."""

from orbital_dive import __version__
from orbital_dive.config import ENV_PLANNER_API_KEY, PlannerConfig, load_settings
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


# -- planner API key (T-1563) ---------------------------------------------------


def test_planner_api_key_default_none(monkeypatch):
    monkeypatch.delenv(ENV_PLANNER_API_KEY, raising=False)
    assert load_settings().planner.api_key is None


def test_planner_api_key_from_env(monkeypatch):
    monkeypatch.setenv(ENV_PLANNER_API_KEY, "test-key-from-env")
    s = load_settings()
    assert s.planner.api_key.get_secret_value() == "test-key-from-env"


def test_planner_api_key_env_overrides_config(monkeypatch):
    monkeypatch.setenv(ENV_PLANNER_API_KEY, "env-wins")
    # Even when a config value exists, the env override wins on load.
    s = load_settings()
    s.planner = PlannerConfig(api_key="from-config")
    assert load_settings().planner.api_key.get_secret_value() == "env-wins"


def test_planner_api_key_config_without_env(monkeypatch):
    monkeypatch.delenv(ENV_PLANNER_API_KEY, raising=False)
    s = load_settings()
    assert s.planner.api_key is None
    cfg = PlannerConfig(api_key="from-config")
    assert cfg.api_key.get_secret_value() == "from-config"


def test_planner_api_key_blank_env_ignored(monkeypatch):
    monkeypatch.setenv(ENV_PLANNER_API_KEY, "   ")
    assert load_settings().planner.api_key is None


def test_planner_api_key_never_in_repr_or_dump():
    cfg = PlannerConfig(api_key="super-secret-value")
    assert "super-secret-value" not in repr(cfg)
    assert "super-secret-value" not in str(cfg.model_dump())
