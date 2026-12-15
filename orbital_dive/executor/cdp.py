"""CDP backend for browsers: DOM + Chrome DevTools Protocol.

Kept from the earlier browser-automation approach as one backend among
several; the DOM is the richest control surface for web pages. Talks to a
browser started with --remote-debugging-port (Chrome/Edge) over its
WebSocket endpoint: DOM.querySelector / Runtime.evaluate for lookup,
Input.dispatchMouseEvent / dispatchKeyEvent for real input events.

Uses ``websocket-client`` (already a dependency of the Windows runtime).
The module imports no Windows-only packages at import time and works on
any platform that can reach the browser's debug port — but in this repo
it is exercised on the Windows runtime alongside UIA and SendInput.
"""

from __future__ import annotations

import json
import logging
import threading
from typing import Any

logger = logging.getLogger(__name__)


class CDPError(RuntimeError):
    """A CDP call failed (transport error or protocol error response)."""


class CDPEndpoint:
    """One browser tab reached through its DevTools WebSocket URL.

    ``ws_url`` is the page target's webSocketDebuggerUrl, e.g.
    ws://127.0.0.1:9222/devtools/page/<id>. Discover it from the browser's
    http://host:port/json/list endpoint (see ``list_targets``).

    Safe to construct anywhere; connect() opens the socket lazily on the
    first command. All calls are serialized by a lock so the reflex
    executor can share one endpoint across micro-steps.
    """

    def __init__(self, ws_url: str = "", *, timeout: float = 10.0):
        self.ws_url = ws_url
        self.timeout = timeout
        self._ws = None
        self._lock = threading.Lock()
        self._next_id = 1

    # -- transport -----------------------------------------------------------

    def connect(self) -> None:
        if self._ws is not None:
            return
        if not self.ws_url:
            raise CDPError("no ws_url configured for CDPEndpoint")
        import websocket  # websocket-client

        try:
            # Chrome 111+ rejects DevTools WebSocket handshakes that carry
            # an Origin header unless --remote-allow-origins is set; a
            # native CDP client sends no Origin at all.
            self._ws = websocket.create_connection(
                self.ws_url, timeout=self.timeout, suppress_origin=True)
        except Exception as exc:
            raise CDPError(f"cannot connect to {self.ws_url}: {exc}") from exc

    def close(self) -> None:
        with self._lock:
            if self._ws is not None:
                try:
                    self._ws.close()
                except Exception:
                    pass
                self._ws = None

    def __enter__(self) -> "CDPEndpoint":
        self.connect()
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    def call(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """Send one CDP command and wait for its result (ignores events)."""
        with self._lock:
            self.connect()
            ws = self._ws
            assert ws is not None  # connect() raised otherwise
            msg_id = self._next_id
            self._next_id += 1
            payload = {"id": msg_id, "method": method}
            if params:
                payload["params"] = params
            try:
                ws.send(json.dumps(payload))
                while True:
                    raw = ws.recv()
                    if not raw:
                        continue
                    data = json.loads(raw)
                    if data.get("id") == msg_id:
                        if "error" in data:
                            raise CDPError(f"{method}: {data['error']}")
                        return data.get("result", {})
                    # anything else is an event; drop it
            except CDPError:
                raise
            except Exception as exc:
                # socket is suspect after a transport failure; drop it so
                # the next call reconnects instead of reusing a dead pipe
                try:
                    ws.close()
                except Exception:
                    pass
                self._ws = None
                raise CDPError(f"{method} failed: {exc}") from exc

    # -- DOM helpers -----------------------------------------------------------

    def _document_root(self) -> int:
        doc = self.call("DOM.getDocument", {"depth": 0})
        return doc["root"]["nodeId"]

    def _node_id(self, selector: str) -> int | None:
        root = self._document_root()
        try:
            res = self.call("DOM.querySelector",
                            {"nodeId": root, "selector": selector})
        except CDPError:
            return None
        node_id = res.get("nodeId", 0)
        return node_id or None

    def _evaluate(self, expression: str) -> Any:
        res = self.call("Runtime.evaluate",
                        {"expression": expression, "returnByValue": True,
                         "awaitPromise": True})
        if res.get("exceptionDetails"):
            raise CDPError(f"page script raised: {res['exceptionDetails']}")
        return res.get("result", {}).get("value")

    def _box(self, selector: str) -> tuple[float, float, float, float] | None:
        """Element center + size in CSS pixels via getBoundingClientRect."""
        expr = (
            "(() => { const el = document.querySelector("
            + json.dumps(selector)
            + "); if (!el) return null; const r = el.getBoundingClientRect();"
            " return {x: r.left + r.width / 2, y: r.top + r.height / 2,"
            " w: r.width, h: r.height}; })()"
        )
        box = self._evaluate(expr)
        if not box:
            return None
        return float(box["x"]), float(box["y"]), float(box["w"]), float(box["h"])

    # -- public API --------------------------------------------------------------

    def query(self, selector: str) -> list[str]:
        """Outer HTML snippets of all matches (bounded to 20, 500 chars each)."""
        expr = (
            "Array.from(document.querySelectorAll(" + json.dumps(selector)
            + ")).slice(0, 20).map(el => el.outerHTML.slice(0, 500))"
        )
        try:
            result = self._evaluate(expr)
        except CDPError:
            return []
        return list(result or [])

    def click(self, selector: str) -> bool:
        """Scroll into view, then dispatch real mouse events at the center."""
        node_id = self._node_id(selector)
        if node_id is None:
            return False
        try:
            self.call("DOM.scrollIntoViewIfNeeded", {"nodeId": node_id})
        except CDPError:
            pass  # older browsers: fall back to JS scroll
        box = self._box(selector)
        if box is None:
            return False
        x, y, _, _ = box
        try:
            self.call("Input.dispatchMouseEvent",
                      {"type": "mouseMoved", "x": x, "y": y})
            self.call("Input.dispatchMouseEvent",
                      {"type": "mousePressed", "x": x, "y": y,
                       "button": "left", "clickCount": 1})
            self.call("Input.dispatchMouseEvent",
                      {"type": "mouseReleased", "x": x, "y": y,
                       "button": "left", "clickCount": 1})
            return True
        except CDPError:
            logger.debug("CDP click failed for %r", selector, exc_info=True)
            return False

    def type_text(self, selector: str, text: str, *, append: bool = False) -> bool:
        """Focus the element and insert text via Input.insertText.

        Without ``append`` the field is cleared first (select-all + delete
        through the DOM so it works for inputs and contenteditable alike).
        """
        node_id = self._node_id(selector)
        if node_id is None:
            return False
        focus_expr = (
            "(() => { const el = document.querySelector(" + json.dumps(selector)
            + "); if (!el) return false; el.focus();"
        )
        if not append:
            focus_expr += (
                " if ('value' in el) { el.value = ''; }"
                " else { el.textContent = ''; }"
            )
        focus_expr += " return true; })()"
        try:
            if not self._evaluate(focus_expr):
                return False
            self.call("Input.insertText", {"text": text})
            # fire input/change so frameworks notice the new value
            self._evaluate(
                "(() => { const el = document.querySelector(" + json.dumps(selector)
                + "); if (el) { el.dispatchEvent(new Event('input', {bubbles: true}));"
                " el.dispatchEvent(new Event('change', {bubbles: true})); } })()"
            )
            return True
        except CDPError:
            logger.debug("CDP type failed for %r", selector, exc_info=True)
            return False

    def read(self, selector: str) -> str:
        """Visible text of the first match ('' when absent)."""
        expr = (
            "(() => { const el = document.querySelector(" + json.dumps(selector)
            + "); return el ? (el.innerText || el.textContent || '') : ''; })()"
        )
        try:
            return str(self._evaluate(expr) or "")
        except CDPError:
            return ""

    def scroll(self, selector: str, amount: int) -> bool:
        """Scroll the element (or the page for 'body') by wheel detents."""
        target = "window" if selector in ("body", "html", ":root", "") else None
        if target is None:
            expr = (
                "(() => { const el = document.querySelector(" + json.dumps(selector)
                + "); if (!el) return false; el.scrollBy(0, " + str(amount * 100)
                + "); return true; })()"
            )
        else:
            expr = f"window.scrollBy(0, {amount * 100}); true"
        try:
            return bool(self._evaluate(expr))
        except CDPError:
            return False

    def tree_snapshot(self, *, max_nodes: int = 200) -> str:
        """Compact DOM outline as text for the planner (tag#id.class [text])."""
        expr = (
            "(() => { const out = []; const walk = (el, depth) => {"
            " if (out.length >= " + str(max_nodes) + ") return;"
            " const tag = el.tagName ? el.tagName.toLowerCase() : '';"
            " if (!tag) return;"
            " let label = tag;"
            " if (el.id) label += '#' + el.id;"
            " if (el.className && typeof el.className === 'string')"
            "   label += '.' + el.className.trim().split(/\\s+/).join('.');"
            " const text = (el.childElementCount === 0 && el.textContent)"
            "   ? ' ' + JSON.stringify(el.textContent.trim().slice(0, 60)) : '';"
            " out.push('  '.repeat(depth) + label + text);"
            " for (const child of el.children) walk(child, depth + 1); };"
            " walk(document.body, 0);"
            " if (out.length >= " + str(max_nodes) + ") out.push('... (truncated)');"
            " return out.join('\\n'); })()"
        )
        try:
            return str(self._evaluate(expr) or "")
        except CDPError:
            return ""


def list_targets(host: str = "127.0.0.1", port: int = 9222,
                 *, timeout: float = 5.0) -> list[dict[str, Any]]:
    """Page targets from a browser's /json/list endpoint (http, not ws).

    Returns dicts with id/type/title/url/webSocketDebuggerUrl; filter for
    type == 'page' and pass webSocketDebuggerUrl to CDPEndpoint.
    """
    import httpx

    resp = httpx.get(f"http://{host}:{port}/json/list", timeout=timeout)
    resp.raise_for_status()
    return resp.json()
