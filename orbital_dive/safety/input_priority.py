"""User-input priority hooks and the global kill hotkey (Phase 5).

When the human touches mouse or keyboard, the agent yields immediately;
cancels take effect between micro-actions. The kill hotkey (default
Ctrl+Alt+K) stops the agent loop mid-action from anywhere on the desktop.

Windows implementation: a dedicated thread installs WH_KEYBOARD_LL and
WH_MOUSE_LL low-level hooks (they see input system-wide, before any app)
and pumps messages so the callbacks fire. Every event is passed through
unchanged — the hook observes, it never swallows input. Agent-generated
input (SendInput) carries LLMHF_INJECTED / LLKHF_INJECTED flags and is
ignored, so the agent never pauses itself.

The state machine (pause while active, resume after idle, sticky kill) is
platform-free and unit-tested anywhere with an injectable clock; only
``install()`` needs Windows.
"""

from __future__ import annotations

import logging
import sys
import threading
import time
from typing import Callable

logger = logging.getLogger(__name__)

# Virtual-key codes for the default kill chord Ctrl+Alt+K.
VK_CONTROL = 0x11
VK_MENU = 0x12  # Alt
VK_K = 0x4B
DEFAULT_KILL_HOTKEY = (VK_CONTROL, VK_MENU, VK_K)


class InputPriorityHook:
    """Tracks human input activity and the global kill hotkey.

    ``user_is_active()`` is True from the first human input event until
    ``idle_seconds`` have passed with no further events. ``killed`` is
    sticky once the kill chord fires; ``reset_kill()`` clears it for a new
    session. ``note_input()`` is the platform-free entry point the Windows
    hook callbacks (and tests) feed events into.
    """

    def __init__(
        self,
        idle_seconds: float = 1.5,
        *,
        kill_hotkey: tuple[int, ...] = DEFAULT_KILL_HOTKEY,
        clock: Callable[[], float] = time.monotonic,
        on_kill: Callable[[], None] | None = None,
    ):
        self.idle_seconds = idle_seconds
        self.kill_hotkey = tuple(kill_hotkey)
        self._clock = clock
        self._on_kill = on_kill
        self._lock = threading.Lock()
        self._last_input: float | None = None
        self._killed = False
        self._pressed: set[int] = set()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._installed = threading.Event()
        self._install_error: Exception | None = None

    # -- state machine (platform-free) --------------------------------------

    def note_input(self, vk_code: int | None = None, *, key_up: bool = False) -> None:
        """Record one human input event; check the kill chord on keys.

        Mouse events pass ``vk_code=None``. Key events update the pressed
        set; when every key of the kill chord is down at once, kill fires.
        """
        fire = False
        with self._lock:
            self._last_input = self._clock()
            if vk_code is not None:
                if key_up:
                    self._pressed.discard(vk_code)
                else:
                    self._pressed.add(vk_code)
                    if not self._killed and all(k in self._pressed for k in self.kill_hotkey):
                        self._killed = True
                        fire = True
        if fire:
            logger.warning("kill hotkey fired: stopping agent loop")
            if self._on_kill is not None:
                try:
                    self._on_kill()
                except Exception:
                    logger.exception("on_kill callback failed")

    def user_is_active(self) -> bool:
        with self._lock:
            last = self._last_input
        return last is not None and (self._clock() - last) < self.idle_seconds

    @property
    def killed(self) -> bool:
        with self._lock:
            return self._killed

    def reset_kill(self) -> None:
        with self._lock:
            self._killed = False
            self._pressed.clear()

    def wait_until_idle(self, poll_interval: float = 0.05,
                        sleep: Callable[[float], None] = time.sleep) -> bool:
        """Block while the human is active. False if killed while waiting."""
        while self.user_is_active():
            if self.killed:
                return False
            sleep(poll_interval)
        return not self.killed

    # -- Windows low-level hooks ----------------------------------------------

    @property
    def installed(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def install(self, timeout: float = 5.0) -> None:
        """Start the low-level input hook thread (Windows only).

        Blocks until the hooks are installed (or fails). Raises
        RuntimeError off-Windows or when SetWindowsHookEx fails.
        """
        if sys.platform != "win32":
            raise RuntimeError(
                "InputPriorityHook requires Windows (low-level input hooks); "
                "run on the Cockpit PC, not inside WSL."
            )
        if self.installed:
            return
        self._stop.clear()
        self._installed.clear()
        self._install_error = None
        self._thread = threading.Thread(target=self._hook_thread,
                                        name="input-priority-hook", daemon=True)
        self._thread.start()
        if not self._installed.wait(timeout):
            self.uninstall()
            raise RuntimeError("input hook thread did not start in time")
        if self._install_error is not None:
            self.uninstall()
            raise RuntimeError(f"failed to install input hooks: {self._install_error}")

    def uninstall(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def __enter__(self) -> "InputPriorityHook":
        self.install()
        return self

    def __exit__(self, *exc) -> None:
        self.uninstall()

    def _hook_thread(self) -> None:
        """Install WH_KEYBOARD_LL + WH_MOUSE_LL and pump messages.

        All Win32 calls live on this thread: low-level hooks require a
        message loop on the installing thread. Callbacks only record
        state (note_input) and always call CallNextHookEx so input flows
        through untouched.
        """
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32

        WH_KEYBOARD_LL = 13
        WH_MOUSE_LL = 14
        WM_KEYDOWN, WM_KEYUP = 0x0100, 0x0101
        WM_SYSKEYDOWN, WM_SYSKEYUP = 0x0104, 0x0105
        LLKHF_INJECTED = 0x10
        LLMHF_INJECTED = 0x01
        PM_REMOVE = 1

        class KBDLLHOOKSTRUCT(ctypes.Structure):
            _fields_ = [("vkCode", wintypes.DWORD), ("scanCode", wintypes.DWORD),
                        ("flags", wintypes.DWORD), ("time", wintypes.DWORD),
                        ("dwExtraInfo", ctypes.c_void_p)]

        class MSLLHOOKSTRUCT(ctypes.Structure):
            _fields_ = [("pt", wintypes.POINT), ("mouseData", wintypes.DWORD),
                        ("flags", wintypes.DWORD), ("time", wintypes.DWORD),
                        ("dwExtraInfo", ctypes.c_void_p)]

        LRESULT = ctypes.c_ssize_t
        HOOKPROC = ctypes.WINFUNCTYPE(LRESULT, ctypes.c_int, wintypes.WPARAM,
                                      wintypes.LPARAM)
        # 64-bit-safe signatures (default restype c_int truncates handles).
        user32.SetWindowsHookExW.argtypes = [ctypes.c_int, HOOKPROC,
                                             wintypes.HINSTANCE, wintypes.DWORD]
        user32.SetWindowsHookExW.restype = wintypes.HHOOK
        user32.CallNextHookEx.argtypes = [wintypes.HHOOK, ctypes.c_int,
                                          wintypes.WPARAM, wintypes.LPARAM]
        user32.CallNextHookEx.restype = LRESULT
        user32.UnhookWindowsHookEx.argtypes = [wintypes.HHOOK]
        user32.UnhookWindowsHookEx.restype = wintypes.BOOL
        user32.PeekMessageW.argtypes = [ctypes.POINTER(wintypes.MSG), wintypes.HWND,
                                        ctypes.c_uint, ctypes.c_uint, ctypes.c_uint]
        user32.MsgWaitForMultipleObjects.argtypes = [wintypes.DWORD, ctypes.c_void_p,
                                                     wintypes.BOOL, wintypes.DWORD,
                                                     wintypes.DWORD]
        kernel32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
        kernel32.GetModuleHandleW.restype = wintypes.HMODULE

        hook = self

        def keyboard_proc(n_code, w_param, l_param):
            if n_code >= 0:
                info = ctypes.cast(l_param, ctypes.POINTER(KBDLLHOOKSTRUCT)).contents
                if not info.flags & LLKHF_INJECTED:  # ignore agent SendInput
                    hook.note_input(info.vkCode,
                                    key_up=w_param in (WM_KEYUP, WM_SYSKEYUP))
            return user32.CallNextHookEx(None, n_code, w_param, l_param)

        def mouse_proc(n_code, w_param, l_param):
            if n_code >= 0:
                info = ctypes.cast(l_param, ctypes.POINTER(MSLLHOOKSTRUCT)).contents
                if not info.flags & LLMHF_INJECTED:
                    hook.note_input(None)
            return user32.CallNextHookEx(None, n_code, w_param, l_param)

        # Keep references alive for the lifetime of the hooks.
        kb_cb, ms_cb = HOOKPROC(keyboard_proc), HOOKPROC(mouse_proc)
        hmod = kernel32.GetModuleHandleW(None)
        kb_hook = user32.SetWindowsHookExW(WH_KEYBOARD_LL, kb_cb, hmod, 0)
        ms_hook = user32.SetWindowsHookExW(WH_MOUSE_LL, ms_cb, hmod, 0) if kb_hook else None
        if not kb_hook or not ms_hook:
            err = kernel32.GetLastError()
            if kb_hook:
                user32.UnhookWindowsHookEx(kb_hook)
            if ms_hook:
                user32.UnhookWindowsHookEx(ms_hook)
            self._install_error = OSError(f"SetWindowsHookEx failed (error {err})")
            self._installed.set()
            return

        self._installed.set()
        msg = wintypes.MSG()
        QS_ALLINPUT = 0x04FF
        try:
            while not self._stop.is_set():
                # Wait for messages or the stop event's timeout tick; the
                # hooks fire during this wait on the same thread.
                user32.MsgWaitForMultipleObjects(0, None, False, 50, QS_ALLINPUT)
                while user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, PM_REMOVE):
                    user32.TranslateMessage(ctypes.byref(msg))
                    user32.DispatchMessageW(ctypes.byref(msg))
        finally:
            user32.UnhookWindowsHookEx(kb_hook)
            user32.UnhookWindowsHookEx(ms_hook)
