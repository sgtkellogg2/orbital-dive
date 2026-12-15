"""User-input priority hooks (Phase 5).

When the human touches mouse or keyboard, the agent yields immediately;
cancels take effect between micro-actions.
"""


class InputPriorityHook:
    def install(self) -> None:
        raise NotImplementedError("Phase 5: low-level input hook -> pause agent")

    def user_is_active(self) -> bool:
        raise NotImplementedError("Phase 5")
