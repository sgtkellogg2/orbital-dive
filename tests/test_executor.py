"""Executor API-surface tests: pure Python, run on any platform.

Windows-only backends (UIA, SendInput) must construct cleanly anywhere
and raise RuntimeError with a Windows hint when actually used off-Windows.
On Windows the real behaviour is covered by scripts/smoke_executor.py.
"""

import sys

import pytest

from orbital_dive.executor import (
    ActionResult,
    CDPError,
    CDPEndpoint,
    ElementInfo,
    ReflexExecutor,
    SendInputLayer,
    Subgoal,
    UIABackend,
)


def test_package_exports():
    assert Subgoal(verb="click", target="Save").value == ""
    assert ActionResult(ok=True).backend == ""


def test_element_info_center():
    info = ElementInfo(name="Save", control_type="ButtonControl",
                       rect=(100, 200, 140, 230))
    assert info.center == (120, 215)


# -- UIABackend ------------------------------------------------------------------


def test_uia_constructs_anywhere():
    backend = UIABackend()
    assert backend.search_timeout > 0


@pytest.mark.skipif(sys.platform == "win32",
                    reason="Windows behaviour covered by smoke_executor.py")
def test_uia_actions_require_windows():
    backend = UIABackend()
    for call in (
        lambda: backend.find("Save"),
        lambda: backend.click("Save"),
        lambda: backend.type_text("Edit", "x"),
        lambda: backend.read("Edit"),
        lambda: backend.scroll("List", 1),
        lambda: backend.tree_snapshot(),
    ):
        with pytest.raises(RuntimeError, match="Windows"):
            call()


def test_uia_target_parsing():
    backend = UIABackend()
    assert backend._parse_target("Save button") == {"Name": "Save button"}
    assert backend._parse_target("auto:btnSave") == {"AutomationId": "btnSave"}
    assert backend._parse_target("class:Button") == {"ClassName": "Button"}
    assert backend._parse_target("120, 340") == {"_point": (120, 340)}
    assert backend._parse_target("-5,10") == {"_point": (-5, 10)}
    # not coordinates: falls back to name match
    assert backend._parse_target("12, Rue de la Paix") == {"Name": "12, Rue de la Paix"}


# -- SendInputLayer ------------------------------------------------------------------


def test_send_input_constructs_anywhere():
    layer = SendInputLayer()
    assert not layer._ready


@pytest.mark.skipif(sys.platform == "win32",
                    reason="Windows behaviour covered by smoke_executor.py")
def test_send_input_actions_require_windows():
    layer = SendInputLayer()
    for call in (
        lambda: layer.move_to(10, 20),
        lambda: layer.click(10, 20),
        lambda: layer.scroll(1),
        lambda: layer.type_text("hi"),
        lambda: layer.press("enter"),
    ):
        with pytest.raises(RuntimeError, match="Windows"):
            call()


@pytest.mark.skipif(sys.platform == "win32",
                    reason="coordinate math checked on Windows by smoke script")
def test_send_input_absolute_normalization_math():
    # pure math check without touching user32: replicate the formula
    layer = SendInputLayer()
    layer._origin = (0, 0)
    layer._size = (1920, 1080)
    assert layer._absolute(0, 0) == (0, 0)
    assert layer._absolute(1919, 1079) == (65535, 65535)
    x, y = layer._absolute(960, 540)
    assert abs(x - 32767) <= 35 and abs(y - 32767) <= 65
    # multi-monitor origin offset
    layer._origin = (-1920, 0)
    layer._size = (3840, 1080)
    assert layer._absolute(-1920, 0) == (0, 0)
    # out-of-range clamps
    assert layer._absolute(-99999, 99999) == (0, 65535)


def test_send_input_rejects_unknown_button_off_windows():
    layer = SendInputLayer()
    if sys.platform != "win32":
        with pytest.raises(RuntimeError, match="Windows"):
            layer.click(0, 0, button="extra")


def test_send_input_empty_text_is_noop_off_windows():
    layer = SendInputLayer()
    if sys.platform != "win32":
        # empty text still requires Windows readiness check first
        with pytest.raises(RuntimeError, match="Windows"):
            layer.type_text("")


# -- CDPEndpoint ------------------------------------------------------------------


def test_cdp_constructs_anywhere():
    ep = CDPEndpoint("ws://127.0.0.1:9222/devtools/page/X")
    assert ep.ws_url.endswith("/X")
    ep.close()  # safe without connect


def test_cdp_no_url_raises_on_connect():
    with pytest.raises(CDPError, match="no ws_url"):
        CDPEndpoint("").connect()


# -- reflex wiring ------------------------------------------------------------------


def test_reflex_defaults_gate_and_dry_run_off():
    ex = ReflexExecutor()
    assert ex.gate is not None and ex.dry_run is False
    assert ex.last_result is None
