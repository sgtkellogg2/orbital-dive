"""OS-level input layer via SendInput (Phase 3).

The reflex executor needs OS-level input, not just browser automation.
Coordinates come from UIA element bounds or vision, never blind.
Must run on Windows itself, not inside WSL.
"""


class SendInputLayer:
    def move_to(self, x: int, y: int) -> None:
        raise NotImplementedError("Phase 3: SendInput mouse move")

    def click(self, x: int, y: int) -> None:
        raise NotImplementedError("Phase 3: SendInput click")

    def type_text(self, text: str) -> None:
        raise NotImplementedError("Phase 3: SendInput keyboard")
