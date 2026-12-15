"""OS-level input layer via SendInput (Phase 3).

The reflex executor needs OS-level input, not just browser automation.
Coordinates come from UIA element bounds or vision, never blind.
Must run on Windows itself, not inside WSL.

pywin32 exposes no SendInput binding, so the Win32 INPUT structures are
built with ctypes and injected through user32.SendInput — one batched
call per gesture so a click is atomic in the input stream. Absolute
mouse coordinates are normalized over the virtual desktop (all monitors)
so multi-monitor layouts work; typing uses KEYEVENTF_UNICODE so any
character lands regardless of keyboard layout.

The module imports no Windows-only packages at import time; every public
method raises RuntimeError off-Windows so callers can be written and
tested anywhere.
"""

from __future__ import annotations

import sys

# Win32 constants (win32con values, kept local so this module has no
# import-time Windows dependency).
_INPUT_MOUSE = 0
_INPUT_KEYBOARD = 1
_MOUSEEVENTF_MOVE = 0x0001
_MOUSEEVENTF_LEFTDOWN = 0x0002
_MOUSEEVENTF_LEFTUP = 0x0004
_MOUSEEVENTF_RIGHTDOWN = 0x0008
_MOUSEEVENTF_RIGHTUP = 0x0010
_MOUSEEVENTF_MIDDLEDOWN = 0x0020
_MOUSEEVENTF_MIDDLEUP = 0x0040
_MOUSEEVENTF_WHEEL = 0x0800
_MOUSEEVENTF_ABSOLUTE = 0x8000
_MOUSEEVENTF_VIRTUALDESK = 0x4000
_KEYEVENTF_KEYUP = 0x0002
_KEYEVENTF_UNICODE = 0x0004
_VK_SHIFT = 0x10
_VK_CONTROL = 0x11
_VK_MENU = 0x12  # Alt
_VK_ESCAPE = 0x1B
_VK_RETURN = 0x0D
_VK_TAB = 0x09
_VK_BACK = 0x08
_VK_DELETE = 0x2E
_VK_HOME = 0x24
_VK_END = 0x23
_VK_PRIOR = 0x21  # Page Up
_VK_NEXT = 0x22   # Page Down
_VK_UP = 0x26
_VK_DOWN = 0x28
_VK_LEFT = 0x25
_VK_RIGHT = 0x27
_SM_XVIRTUALSCREEN = 76
_SM_YVIRTUALSCREEN = 77
_SM_CXVIRTUALSCREEN = 78
_SM_CYVIRTUALSCREEN = 79
_WHEEL_DELTA = 120

_BUTTON_FLAGS = {
    "left": (_MOUSEEVENTF_LEFTDOWN, _MOUSEEVENTF_LEFTUP),
    "right": (_MOUSEEVENTF_RIGHTDOWN, _MOUSEEVENTF_RIGHTUP),
    "middle": (_MOUSEEVENTF_MIDDLEDOWN, _MOUSEEVENTF_MIDDLEUP),
}

# Named keys accepted by press(); anything else must be a single character.
_NAMED_KEYS = {
    "enter": _VK_RETURN, "return": _VK_RETURN, "tab": _VK_TAB,
    "escape": _VK_ESCAPE, "esc": _VK_ESCAPE, "backspace": _VK_BACK,
    "delete": _VK_DELETE, "home": _VK_HOME, "end": _VK_END,
    "pageup": _VK_PRIOR, "pagedown": _VK_NEXT,
    "up": _VK_UP, "down": _VK_DOWN, "left": _VK_LEFT, "right": _VK_RIGHT,
    "shift": _VK_SHIFT, "ctrl": _VK_CONTROL, "control": _VK_CONTROL,
    "alt": _VK_MENU,
}


def _require_windows() -> None:
    if sys.platform != "win32":
        raise RuntimeError(
            "SendInputLayer requires Windows (user32.SendInput); "
            "run on the Cockpit PC, not inside WSL."
        )


class SendInputLayer:
    """Coordinate-based mouse/keyboard injection for the pixel fallback.

    Safe to construct on any platform; every action method requires
    Windows. Coordinates are physical screen pixels (the process is made
    per-monitor DPI aware on first use so they match capture/UIA bounds).
    """

    def __init__(self):
        self._ready = False
        self._origin = (0, 0)
        self._size = (1, 1)

    # -- win32 plumbing ------------------------------------------------------

    def _ensure_ready(self) -> None:
        _require_windows()
        if self._ready:
            return
        import ctypes
        import ctypes.wintypes as wt

        class MOUSEINPUT(ctypes.Structure):
            _fields_ = [("dx", wt.LONG), ("dy", wt.LONG),
                        ("mouseData", wt.DWORD), ("dwFlags", wt.DWORD),
                        ("time", wt.DWORD), ("dwExtraInfo", wt.PULONG)]

        class KEYBDINPUT(ctypes.Structure):
            _fields_ = [("wVk", wt.WORD), ("wScan", wt.WORD),
                        ("dwFlags", wt.DWORD), ("time", wt.DWORD),
                        ("dwExtraInfo", wt.PULONG)]

        class HARDWAREINPUT(ctypes.Structure):
            _fields_ = [("uMsg", wt.DWORD), ("wParamL", wt.WORD),
                        ("wParamH", wt.WORD)]

        class _INPUTUnion(ctypes.Union):
            _fields_ = [("mi", MOUSEINPUT), ("ki", KEYBDINPUT),
                        ("hi", HARDWAREINPUT)]

        class INPUT(ctypes.Structure):
            _anonymous_ = ("union",)
            _fields_ = [("type", wt.DWORD), ("union", _INPUTUnion)]

        self._ctypes = ctypes
        self._INPUT = INPUT
        self._MOUSEINPUT = MOUSEINPUT
        self._KEYBDINPUT = KEYBDINPUT

        user32 = ctypes.windll.user32
        user32.SendInput.argtypes = [wt.UINT, ctypes.POINTER(INPUT), ctypes.c_int]
        user32.SendInput.restype = wt.UINT
        user32.GetSystemMetrics.argtypes = [ctypes.c_int]
        user32.GetSystemMetrics.restype = ctypes.c_int
        self._user32 = user32

        # Per-monitor DPI awareness so our coordinates match UIA bounds
        # and captured frames on scaled displays. Best effort: a process
        # can only set awareness once; later calls fail harmlessly.
        try:
            user32.SetProcessDpiAwarenessContext.argtypes = [ctypes.c_void_p]
            user32.SetProcessDpiAwarenessContext.restype = ctypes.c_void_p
            user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))  # PER_MONITOR_AWARE_V2
        except (AttributeError, OSError):
            try:
                ctypes.windll.shcore.SetProcessDpiAwareness(2)
            except (AttributeError, OSError):
                pass

        self._origin = (user32.GetSystemMetrics(_SM_XVIRTUALSCREEN),
                        user32.GetSystemMetrics(_SM_YVIRTUALSCREEN))
        self._size = (max(user32.GetSystemMetrics(_SM_CXVIRTUALSCREEN), 1),
                      max(user32.GetSystemMetrics(_SM_CYVIRTUALSCREEN), 1))
        self._ready = True

    def _send(self, inputs: list) -> bool:
        """Inject one batch of INPUT structs; True when all were inserted."""
        ctypes = self._ctypes
        arr = (self._INPUT * len(inputs))(*inputs)
        sent = self._user32.SendInput(len(inputs), arr, ctypes.sizeof(self._INPUT))
        return sent == len(inputs)

    def _mouse_input(self, dx: int, dy: int, flags: int, data: int = 0):
        return self._INPUT(type=_INPUT_MOUSE,
                           mi=self._MOUSEINPUT(dx, dy, data & 0xFFFFFFFF, flags, 0, None))

    def _key_input(self, vk: int, scan: int, flags: int):
        return self._INPUT(type=_INPUT_KEYBOARD,
                           ki=self._KEYBDINPUT(vk, scan, flags, 0, None))

    def _absolute(self, x: int, y: int) -> tuple[int, int]:
        """Screen pixels -> 0..65535 normalized virtual-desktop coords."""
        ox, oy = self._origin
        w, h = self._size
        nx = int((x - ox) * 65535 / max(w - 1, 1))
        ny = int((y - oy) * 65535 / max(h - 1, 1))
        return max(0, min(65535, nx)), max(0, min(65535, ny))

    # -- public API ------------------------------------------------------------

    def move_to(self, x: int, y: int) -> None:
        """Move the cursor to absolute screen coordinates."""
        self._ensure_ready()
        nx, ny = self._absolute(x, y)
        ok = self._send([self._mouse_input(
            nx, ny, _MOUSEEVENTF_MOVE | _MOUSEEVENTF_ABSOLUTE | _MOUSEEVENTF_VIRTUALDESK)])
        if not ok:
            raise OSError("SendInput mouse move was blocked")

    def click(self, x: int, y: int, button: str = "left") -> None:
        """Move + press + release as one atomic input batch."""
        self._ensure_ready()
        if button not in _BUTTON_FLAGS:
            raise ValueError(f"unknown mouse button: {button!r}")
        down, up = _BUTTON_FLAGS[button]
        nx, ny = self._absolute(x, y)
        base = _MOUSEEVENTF_ABSOLUTE | _MOUSEEVENTF_VIRTUALDESK
        ok = self._send([
            self._mouse_input(nx, ny, base | _MOUSEEVENTF_MOVE),
            self._mouse_input(nx, ny, base | down),
            self._mouse_input(nx, ny, base | up),
        ])
        if not ok:
            raise OSError("SendInput click was blocked")

    def scroll(self, amount: int, *, x: int | None = None,
               y: int | None = None) -> None:
        """Wheel detents: positive scrolls up, negative down.

        With x/y the cursor moves there first (scroll targets whatever is
        under the pointer); without them it scrolls at the current position.
        """
        self._ensure_ready()
        if amount == 0:
            return
        inputs = []
        if x is not None and y is not None:
            nx, ny = self._absolute(x, y)
            inputs.append(self._mouse_input(
                nx, ny, _MOUSEEVENTF_MOVE | _MOUSEEVENTF_ABSOLUTE | _MOUSEEVENTF_VIRTUALDESK))
        inputs.append(self._mouse_input(0, 0, _MOUSEEVENTF_WHEEL,
                                        amount * _WHEEL_DELTA))
        if not self._send(inputs):
            raise OSError("SendInput scroll was blocked")

    def type_text(self, text: str) -> None:
        """Type literal text as Unicode keystrokes (layout-independent).

        Newlines become Enter, tabs become Tab; other control characters
        are skipped. Text goes to whatever currently has keyboard focus —
        the caller (UIA backend / reflex) focuses the target first.
        """
        self._ensure_ready()
        if not text:
            return
        inputs = []
        for ch in text:
            if ch == "\r":
                continue
            if ch == "\n":
                inputs.append(self._key_input(_VK_RETURN, 0, 0))
                inputs.append(self._key_input(_VK_RETURN, 0, _KEYEVENTF_KEYUP))
                continue
            if ch == "\t":
                inputs.append(self._key_input(_VK_TAB, 0, 0))
                inputs.append(self._key_input(_VK_TAB, 0, _KEYEVENTF_KEYUP))
                continue
            code = ord(ch)
            if code < 0x20:
                continue  # other control chars have no literal meaning
            if code > 0xFFFF:
                # astral plane: send as a UTF-16 surrogate pair
                code -= 0x10000
                units = (0xD800 + (code >> 10), 0xDC00 + (code & 0x3FF))
            else:
                units = (code,)
            for unit in units:
                inputs.append(self._key_input(0, unit, _KEYEVENTF_UNICODE))
                inputs.append(self._key_input(0, unit,
                                              _KEYEVENTF_UNICODE | _KEYEVENTF_KEYUP))
        if inputs and not self._send(inputs):
            raise OSError("SendInput typing was blocked")

    def press(self, *keys: str) -> None:
        """Press a key or chord, e.g. press('enter'), press('ctrl', 'a').

        Keys are named (see _NAMED_KEYS) or single characters. Modifiers
        are held while the remaining keys tap, then released in reverse.
        """
        self._ensure_ready()
        if not keys:
            return
        vks = []
        for key in keys:
            k = key.lower()
            if k in _NAMED_KEYS:
                vks.append(_NAMED_KEYS[k])
            elif len(key) == 1:
                # VkKeyScanW gives the VK for a layout character; fall back
                # to Unicode injection when the layout cannot produce it.
                res = self._user32.VkKeyScanW(ord(key))
                if res == -1 or (res >> 8) & 0xFF:
                    self.type_text(key)
                    continue
                vks.append(res & 0xFF)
            else:
                raise ValueError(f"unknown key: {key!r}")
        modifiers = {_VK_SHIFT, _VK_CONTROL, _VK_MENU}
        held = [vk for vk in vks if vk in modifiers]
        taps = [vk for vk in vks if vk not in modifiers]
        inputs = [self._key_input(vk, 0, 0) for vk in held]
        for vk in taps:
            inputs.append(self._key_input(vk, 0, 0))
            inputs.append(self._key_input(vk, 0, _KEYEVENTF_KEYUP))
        inputs.extend(self._key_input(vk, 0, _KEYEVENTF_KEYUP)
                      for vk in reversed(held))
        if inputs and not self._send(inputs):
            raise OSError("SendInput key press was blocked")
