"""Input-priority hook tests: state machine is platform-free (any OS).

Covers activity/idle windows, the kill chord (sticky, resettable),
wait_until_idle, injected-input semantics via note_input, and the
Windows-only install() error surface off-Windows.
"""

import sys
import threading

import pytest

from orbital_dive.safety.input_priority import (
    DEFAULT_KILL_HOTKEY,
    VK_CONTROL,
    VK_K,
    VK_MENU,
    InputPriorityHook,
)


def clock_hook(t0: float = 100.0, idle: float = 1.5):
    now = [t0]
    hook = InputPriorityHook(idle_seconds=idle, clock=lambda: now[0])
    return hook, now


# -- activity window -----------------------------------------------------------


def test_inactive_before_any_input():
    hook, _ = clock_hook()
    assert not hook.user_is_active()
    assert not hook.killed


def test_mouse_activity_expires_after_idle():
    hook, now = clock_hook(idle=1.5)
    hook.note_input(None)  # mouse move
    assert hook.user_is_active()
    now[0] += 1.49
    assert hook.user_is_active()
    now[0] += 0.02
    assert not hook.user_is_active()


def test_new_input_extends_activity():
    hook, now = clock_hook(idle=1.0)
    hook.note_input(None)
    now[0] += 0.8
    hook.note_input(0x41)  # 'A' keydown
    now[0] += 0.8
    assert hook.user_is_active()  # restarted by the keypress
    now[0] += 0.3
    assert not hook.user_is_active()


def test_key_up_counts_as_activity_but_not_press():
    hook, now = clock_hook()
    hook.note_input(VK_K, key_up=True)
    assert hook.user_is_active()
    assert not hook.killed  # a lone K release is not the chord


# -- kill chord ------------------------------------------------------------------


def test_kill_chord_fires_and_is_sticky():
    hook, now = clock_hook()
    fired = []
    hook._on_kill = lambda: fired.append(True)
    for vk in DEFAULT_KILL_HOTKEY[:-1]:
        hook.note_input(vk)
        assert not hook.killed
    hook.note_input(DEFAULT_KILL_HOTKEY[-1])
    assert hook.killed
    assert fired == [True]
    # sticky even after keys released and time passes
    for vk in DEFAULT_KILL_HOTKEY:
        hook.note_input(vk, key_up=True)
    now[0] += 100
    assert hook.killed
    assert fired == [True]  # callback fires exactly once


def test_chord_requires_all_keys_simultaneously():
    hook, _ = clock_hook()
    hook.note_input(VK_CONTROL)
    hook.note_input(VK_CONTROL, key_up=True)
    hook.note_input(VK_MENU)
    hook.note_input(VK_K)  # Ctrl was released: no kill
    assert not hook.killed


def test_reset_kill_clears_state():
    hook, _ = clock_hook()
    for vk in DEFAULT_KILL_HOTKEY:
        hook.note_input(vk)
    assert hook.killed
    hook.reset_kill()
    assert not hook.killed
    # chord can fire again after reset
    for vk in DEFAULT_KILL_HOTKEY:
        hook.note_input(vk)
    assert hook.killed


def test_custom_hotkey():
    hook, _ = clock_hook()
    hook = InputPriorityHook(kill_hotkey=(0x70,))  # F1 alone
    hook.note_input(0x70)
    assert hook.killed


def test_on_kill_exception_does_not_break_hook():
    hook, _ = clock_hook()

    def boom():
        raise ValueError("callback bug")

    hook._on_kill = boom
    for vk in DEFAULT_KILL_HOTKEY:
        hook.note_input(vk)
    assert hook.killed  # kill still latched despite callback failure


# -- wait_until_idle ---------------------------------------------------------------


def test_wait_until_idle_returns_when_human_stops():
    hook, now = clock_hook(idle=1.0)
    hook.note_input(None)

    def fake_sleep(dt):
        now[0] += dt

    assert hook.wait_until_idle(poll_interval=0.1, sleep=fake_sleep)
    assert not hook.user_is_active()


def test_wait_until_idle_aborts_on_kill():
    hook, now = clock_hook(idle=10.0)
    hook.note_input(None)
    calls = []

    def fake_sleep(dt):
        calls.append(dt)
        now[0] += dt
        if len(calls) == 3:
            for vk in DEFAULT_KILL_HOTKEY:
                hook.note_input(vk)

    assert not hook.wait_until_idle(poll_interval=0.1, sleep=fake_sleep)


# -- thread safety -----------------------------------------------------------------


def test_concurrent_note_input_and_readers():
    hook = InputPriorityHook()
    errors = []

    def writer():
        try:
            for i in range(1000):
                hook.note_input(None)
                hook.note_input(0x41 + (i % 26))
                hook.note_input(0x41 + (i % 26), key_up=True)
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    def reader():
        try:
            for _ in range(1000):
                hook.user_is_active()
                _ = hook.killed
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=writer), threading.Thread(target=reader)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    assert not errors
    assert all(not t.is_alive() for t in threads)


# -- install surface -----------------------------------------------------------------


def test_install_requires_windows():
    hook = InputPriorityHook()
    if sys.platform == "win32":
        pytest.skip("Windows install is covered by the live smoke script")
    with pytest.raises(RuntimeError, match="Windows"):
        hook.install()
    hook.uninstall()  # safe when never installed
    assert not hook.installed
