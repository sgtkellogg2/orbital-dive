"""Emergency stop: one sticky flag that cancels the loop mid-action.

The stop is the loop's own cancel surface, independent of (and combined
with) the safety layer's Ctrl+Alt+K kill hotkey and the voice stop
keyword. Any thread may call ``stop(reason)`` — a UI button, the kill
hotkey callback, a voice StopKeyword, a watchdog — and the loop notices
between micro-steps, during waits, and while idle-polling.

``stopped`` is sticky for the session: once fired, the loop never acts
again until ``reset()`` is called explicitly (a new session). This is
deliberate: an emergency stop must not silently un-stop itself when the
triggering condition passes.
"""

from __future__ import annotations

import threading
from typing import Callable


class EmergencyStop:
    """Thread-safe sticky stop flag with an optional callback fan-out."""

    def __init__(self, on_stop: Callable[[str], None] | None = None):
        self._lock = threading.Lock()
        self._stopped = False
        self._reason = ""
        self._on_stop = on_stop

    def stop(self, reason: str = "emergency stop") -> bool:
        """Fire the stop. Returns True only for the first call (the one
        that actually stopped the loop); later calls are no-ops."""
        with self._lock:
            if self._stopped:
                return False
            self._stopped = True
            self._reason = reason
        if self._on_stop is not None:
            try:
                self._on_stop(reason)
            except Exception:
                pass  # a broken observer must never block the stop itself
        return True

    @property
    def stopped(self) -> bool:
        with self._lock:
            return self._stopped

    @property
    def reason(self) -> str:
        with self._lock:
            return self._reason

    def reset(self) -> None:
        """Clear the flag for a new session (explicit human action)."""
        with self._lock:
            self._stopped = False
            self._reason = ""

    def __bool__(self) -> bool:
        return self.stopped
