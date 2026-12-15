"""UIA backend: the workhorse for native Windows apps (Phase 3).

Find elements by accessibility name and click through the accessibility
API instead of pixel coordinates — faster and far more robust. Reads the
accessibility tree as the structured screen state for native apps.
"""


class UIABackend:
    def find(self, name: str):
        raise NotImplementedError("Phase 3: uiautomation lookup by name")

    def click(self, element) -> bool:
        raise NotImplementedError("Phase 3: InvokePattern / click")

    def tree_snapshot(self) -> str:
        raise NotImplementedError("Phase 3: compact accessibility tree as text")
