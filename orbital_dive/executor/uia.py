"""UIA backend: the workhorse for native Windows apps (Phase 3).

Find elements by accessibility name and act through UI Automation
patterns (Invoke / Value / Toggle / SelectionItem / Scroll) instead of
pixel coordinates — faster and far more robust. Reads the accessibility
tree as the structured screen state for native apps.

Wraps the ``uiautomation`` package. The module imports no Windows-only
packages at import time; every public method raises RuntimeError
off-Windows so callers can be written and tested anywhere.

Target syntax accepted by find()/click()/type_text():
  * plain text        -> exact Name match, then substring match
  * "auto:<id>"       -> AutomationId match
  * "class:<name>"    -> ClassName match
  * "x,y" (two ints)  -> element at screen point (pixel fallback bridge)
"""

from __future__ import annotations

import logging
import sys
import time
from dataclasses import dataclass

logger = logging.getLogger(__name__)


def _require_windows() -> None:
    if sys.platform != "win32":
        raise RuntimeError(
            "UIABackend requires Windows (uiautomation / UI Automation COM); "
            "run on the Cockpit PC, not inside WSL."
        )


@dataclass(frozen=True)
class ElementInfo:
    """Platform-free description of a found element (for logs/overlay)."""

    name: str
    control_type: str
    automation_id: str = ""
    rect: tuple[int, int, int, int] = (0, 0, 0, 0)  # left, top, right, bottom

    @property
    def center(self) -> tuple[int, int]:
        l, t, r, b = self.rect
        return (l + r) // 2, (t + b) // 2


class UIABackend:
    """UIA element lookup and pattern-based actions for native apps.

    Safe to construct on any platform; actions require Windows. Searches
    run from the foreground window by default (fast, scoped) with a
    desktop-wide fallback, bounded by ``search_timeout`` seconds.
    """

    def __init__(self, *, search_timeout: float = 2.0,
                 search_depth: int = 12, operation_wait: float = 0.05):
        self.search_timeout = search_timeout
        self.search_depth = search_depth
        self.operation_wait = operation_wait
        self._auto = None  # uiautomation module, loaded lazily on Windows

    # -- plumbing --------------------------------------------------------------

    def _module(self):
        _require_windows()
        if self._auto is None:
            import uiautomation as auto
            self._auto = auto
        return self._auto

    def _root(self):
        """Search root: foreground window when available, else desktop."""
        auto = self._module()
        try:
            fg = auto.GetForegroundControl()
            if fg is not None:
                return fg
        except Exception:
            logger.debug("foreground control unavailable; using desktop", exc_info=True)
        return auto.GetRootControl()

    def _parse_target(self, target: str) -> dict:
        """Target string -> uiautomation search properties."""
        if target.startswith("auto:"):
            return {"AutomationId": target[len("auto:"):]}
        if target.startswith("class:"):
            return {"ClassName": target[len("class:"):]}
        parts = target.split(",")
        if len(parts) == 2:
            try:
                x, y = int(parts[0].strip()), int(parts[1].strip())
                return {"_point": (x, y)}
            except ValueError:
                pass
        return {"Name": target}

    def _find_control(self, target: str, *, timeout: float | None = None):
        """Locate a control; returns a uiautomation Control or None."""
        auto = self._module()
        props = self._parse_target(target)
        if "_point" in props:
            x, y = props["_point"]
            return auto.ControlFromPoint(x, y)

        deadline = time.monotonic() + (self.search_timeout if timeout is None else timeout)
        roots = [self._root()]
        desktop = auto.GetRootControl()
        if roots[0] is not desktop:
            roots.append(desktop)
        # exact Name first, then substring (planner names are approximate)
        attempts = [props]
        if "Name" in props:
            attempts.append({"SubName": props["Name"]})
        while True:
            for root in roots:
                for attempt in attempts:
                    ctrl = auto.Control(searchFromControl=root,
                                        searchDepth=self.search_depth, **attempt)
                    found = auto.FindControl(root, ctrl._CompareFunction,
                                             maxDepth=self.search_depth)
                    if found is not None:
                        return found
            if time.monotonic() >= deadline:
                return None
            time.sleep(0.05)

    @staticmethod
    def _info(control) -> ElementInfo:
        rect = control.BoundingRectangle
        return ElementInfo(
            name=control.Name or "",
            control_type=control.ControlTypeName,
            automation_id=control.AutomationId or "",
            rect=(rect.left, rect.top, rect.right, rect.bottom),
        )

    # -- public API --------------------------------------------------------------

    def find(self, name: str, *, timeout: float | None = None) -> ElementInfo | None:
        """Find an element by name/id/class/point; None when not found."""
        control = self._find_control(name, timeout=timeout)
        return self._info(control) if control is not None else None

    def click(self, element, *, input_layer=None) -> bool:
        """Activate an element via its UIA patterns, pixels only as last resort.

        ``element`` is a target string or an ElementInfo (its center is used
        for the coordinate fallback). Order: Invoke -> Toggle ->
        SelectionItem -> ExpandCollapse -> LegacyIAccessible default action
        -> coordinate click through ``input_layer`` (SendInput).
        """
        auto = self._module()
        if isinstance(element, ElementInfo):
            # Resolve by name, fall back to the element's center point.
            control = self._find_control(element.name) if element.name else None
            if control is None:
                x, y = element.center
                control = auto.ControlFromPoint(x, y)
        elif isinstance(element, str):
            control = self._find_control(element)
        else:
            control = element
        if control is None:
            return False

        wait = self.operation_wait
        for pattern_id, method in (
            (auto.PatternId.InvokePattern, "Invoke"),
            (auto.PatternId.TogglePattern, "Toggle"),
            (auto.PatternId.SelectionItemPattern, "Select"),
        ):
            pattern = control.GetPattern(pattern_id)
            if pattern is not None:
                try:
                    if getattr(pattern, method)(waitTime=wait):
                        return True
                except Exception:
                    logger.debug("%s failed on %r", method, control.Name, exc_info=True)
        expand = control.GetPattern(auto.PatternId.ExpandCollapsePattern)
        if expand is not None:
            try:
                if expand.ExpandCollapseState == auto.ExpandCollapseState.Collapsed:
                    if expand.Expand(waitTime=wait):
                        return True
                elif expand.Collapse(waitTime=wait):
                    return True
            except Exception:
                logger.debug("ExpandCollapse failed on %r", control.Name, exc_info=True)
        legacy = control.GetLegacyIAccessiblePattern()
        if legacy is not None:
            try:
                if legacy.DoDefaultAction(waitTime=wait):
                    return True
            except Exception:
                logger.debug("DoDefaultAction failed on %r", control.Name, exc_info=True)

        # Pixel fallback: click the element's clickable point / center.
        if input_layer is None:
            return False
        try:
            x, y, got = control.GetClickablePoint()
            if not got:
                rect = control.BoundingRectangle
                x, y = rect.xcenter(), rect.ycenter()
            input_layer.click(int(x), int(y))
            return True
        except Exception:
            logger.debug("coordinate click failed on %r", control.Name, exc_info=True)
            return False

    def type_text(self, element, text: str, *, input_layer=None,
                  append: bool = False) -> bool:
        """Set an element's text via ValuePattern, else focus + SendInput.

        ``element`` is a target string or ElementInfo. ValuePattern.SetValue
        replaces the value; with ``append`` (or no ValuePattern) the element
        is focused and the text is typed through ``input_layer``.
        """
        auto = self._module()
        if isinstance(element, str):
            control = self._find_control(element)
        elif isinstance(element, ElementInfo):
            control = self._find_control(element.name) if element.name else None
        else:
            control = element
        if control is None:
            return False

        if not append:
            value = control.GetPattern(auto.PatternId.ValuePattern)
            if value is not None:
                try:
                    if not value.IsReadOnly and value.SetValue(text, waitTime=self.operation_wait):
                        return True
                except Exception:
                    logger.debug("SetValue failed on %r", control.Name, exc_info=True)

        # Focus + keystrokes path (also used for append).
        if input_layer is None:
            return False
        try:
            if not control.SetFocus():
                # SetFocus can fail on some controls; a click usually works.
                rect = control.BoundingRectangle
                input_layer.click(rect.xcenter(), rect.ycenter())
            if append:
                input_layer.press("end")
            input_layer.type_text(text)
            return True
        except Exception:
            logger.debug("focus+type failed on %r", control.Name, exc_info=True)
            return False

    def read(self, element) -> str:
        """Read an element's text: Value -> TextPattern -> Name."""
        auto = self._module()
        if isinstance(element, str):
            control = self._find_control(element)
        elif isinstance(element, ElementInfo):
            control = self._find_control(element.name) if element.name else None
        else:
            control = element
        if control is None:
            return ""
        value = control.GetPattern(auto.PatternId.ValuePattern)
        if value is not None:
            try:
                return value.Value or ""
            except Exception:
                pass
        text_pattern = control.GetPattern(auto.PatternId.TextPattern)
        if text_pattern is not None:
            try:
                return text_pattern.DocumentRange.GetText(-1) or ""
            except Exception:
                pass
        return control.Name or ""

    def scroll(self, element, amount: int, *, input_layer=None) -> bool:
        """Scroll via ScrollPattern (detents), else wheel at the element.

        Positive ``amount`` scrolls down, negative up (wheel convention is
        inverted for the pixel fallback so both paths agree).
        """
        auto = self._module()
        if isinstance(element, str):
            control = self._find_control(element)
        elif isinstance(element, ElementInfo):
            control = self._find_control(element.name) if element.name else None
        else:
            control = element
        if control is None:
            return False
        pattern = control.GetPattern(auto.PatternId.ScrollPattern)
        if pattern is not None:
            try:
                vertical = (auto.ScrollAmount.SmallIncrement if amount > 0
                            else auto.ScrollAmount.SmallDecrement)
                ok = True
                for _ in range(abs(amount)):
                    ok = pattern.Scroll(auto.ScrollAmount.NoAmount, vertical,
                                        waitTime=self.operation_wait)
                    if not ok:
                        break
                if ok:
                    return True
            except Exception:
                logger.debug("ScrollPattern failed on %r", control.Name, exc_info=True)
        if input_layer is None:
            return False
        try:
            rect = control.BoundingRectangle
            input_layer.scroll(-amount, x=rect.xcenter(), y=rect.ycenter())
            return True
        except Exception:
            logger.debug("wheel scroll failed on %r", control.Name, exc_info=True)
            return False

    def tree_snapshot(self, *, max_depth: int = 4, max_nodes: int = 200) -> str:
        """Compact accessibility tree of the foreground window as text.

        One line per element: indentation, control type, name, rect —
        the structured screen state the text-only planner consumes.
        Bounded by depth and node count so it stays cheap and short.
        """
        auto = self._module()
        root = self._root()
        lines: list[str] = []
        for control, depth in auto.WalkControl(root, includeTop=True, maxDepth=max_depth):
            if len(lines) >= max_nodes:
                lines.append("... (truncated)")
                break
            try:
                rect = control.BoundingRectangle
                name = (control.Name or "").replace("\n", " ")[:80]
                lines.append(
                    f"{'  ' * depth}{control.ControlTypeName} {name!r} "
                    f"({rect.left},{rect.top},{rect.right},{rect.bottom})"
                )
            except Exception:
                continue  # element vanished mid-walk; skip it
        return "\n".join(lines)
