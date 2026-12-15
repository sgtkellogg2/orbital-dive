"""CDP backend tests against a fake WebSocket (no browser, any platform).

Covers the CDP command flow (ids, events ignored, error responses),
DOM lookup/click/type/read/scroll wiring, reconnect after transport
failure, and the /json/list target discovery helper.
"""

import json

import httpx
import pytest

from orbital_dive.executor.cdp import CDPError, CDPEndpoint, list_targets


class FakeWS:
    """Scriptable websocket: replies queued per method, records sends."""

    def __init__(self, replies=None, events=None):
        # replies: method -> result dict (or list of results, consumed in order)
        self.replies = replies or {}
        self.events = events or []      # injected before each reply
        self.sent = []
        self.closed = False
        self.fail_next_send = False

    def send(self, raw):
        if self.fail_next_send:
            self.fail_next_send = False
            raise OSError("broken pipe")
        self.sent.append(json.loads(raw))

    def recv(self):
        if self.events:
            return json.dumps(self.events.pop(0))
        msg = self.sent[-1]
        reply = self.replies.get(msg["method"], {})
        if isinstance(reply, list):
            reply = reply.pop(0) if reply else {}
        if isinstance(reply, Exception):
            raise reply
        return json.dumps({"id": msg["id"], "result": reply})

    def close(self):
        self.closed = True


def make_endpoint(replies=None, events=None, ws=None):
    ep = CDPEndpoint("ws://fake/devtools/page/1")
    ep._ws = ws if ws is not None else FakeWS(replies, events)
    return ep


def doc_reply(node_id=1):
    return {"root": {"nodeId": node_id}}


# -- transport ------------------------------------------------------------------


def test_call_sends_id_and_method_and_returns_result():
    ws = FakeWS({"DOM.getDocument": doc_reply(7)})
    ep = make_endpoint(ws=ws)
    result = ep.call("DOM.getDocument", {"depth": 0})
    assert result == doc_reply(7)
    assert ws.sent[0]["method"] == "DOM.getDocument"
    assert ws.sent[0]["params"] == {"depth": 0}
    assert ws.sent[0]["id"] == 1
    ep.call("DOM.getDocument")
    assert ws.sent[1]["id"] == 2  # ids increment


def test_call_ignores_events_until_matching_id():
    ws = FakeWS({"Runtime.evaluate": {"result": {"value": 42}}},
                events=[{"method": "Page.loadEventFired", "params": {}},
                        {"method": "Network.requestWillBeSent", "params": {}}])
    ep = make_endpoint(ws=ws)
    assert ep.call("Runtime.evaluate")["result"]["value"] == 42


def test_call_error_response_raises_cdperror():
    class ErrorWS(FakeWS):
        def recv(self):
            msg = self.sent[-1]
            return json.dumps({"id": msg["id"],
                               "error": {"code": -32000, "message": "no node"}})

    ep = make_endpoint(ws=ErrorWS())
    with pytest.raises(CDPError, match="no node"):
        ep.call("DOM.querySelector")


def test_transport_failure_drops_socket_and_reconnects():
    ws = FakeWS({"DOM.getDocument": doc_reply()})
    ws.fail_next_send = True
    ep = make_endpoint(ws=ws)
    with pytest.raises(CDPError, match="failed"):
        ep.call("DOM.getDocument")
    assert ep._ws is None and ws.closed
    # next call reconnects (fresh FakeWS injected by connect patch)
    fresh = FakeWS({"DOM.getDocument": doc_reply(3)})
    ep.connect = lambda: setattr(ep, "_ws", fresh)
    assert ep.call("DOM.getDocument")["root"]["nodeId"] == 3


def test_connect_requires_ws_url():
    ep = CDPEndpoint("")
    with pytest.raises(CDPError, match="no ws_url"):
        ep.connect()


def test_close_is_idempotent():
    ws = FakeWS()
    ep = make_endpoint(ws=ws)
    ep.close()
    ep.close()
    assert ep._ws is None and ws.closed


# -- query / click ------------------------------------------------------------------


def test_query_returns_outer_html_snippets():
    ws = FakeWS({"Runtime.evaluate": {"result": {"value": ["<b>hi</b>"]}}})
    ep = make_endpoint(ws=ws)
    assert ep.query("b") == ["<b>hi</b>"]
    expr = ws.sent[0]["params"]["expression"]
    assert "querySelectorAll" in expr and '"b"' in expr


def test_query_empty_on_script_error():
    ws = FakeWS({"Runtime.evaluate": {"exceptionDetails": {"text": "boom"}}})
    ep = make_endpoint(ws=ws)
    assert ep.query("b") == []


def test_click_dispatches_mouse_events_at_element_center():
    ws = FakeWS({
        "DOM.getDocument": doc_reply(1),
        "DOM.querySelector": {"nodeId": 5},
        "DOM.scrollIntoViewIfNeeded": {},
        "Runtime.evaluate": {"result": {"value": {"x": 100.0, "y": 50.0,
                                                   "w": 20.0, "h": 10.0}}},
        "Input.dispatchMouseEvent": {},
    })
    ep = make_endpoint(ws=ws)
    assert ep.click("#save") is True
    methods = [m["method"] for m in ws.sent]
    assert methods == ["DOM.getDocument", "DOM.querySelector",
                       "DOM.scrollIntoViewIfNeeded", "Runtime.evaluate",
                       "Input.dispatchMouseEvent", "Input.dispatchMouseEvent",
                       "Input.dispatchMouseEvent"]
    events = [m["params"] for m in ws.sent if m["method"] == "Input.dispatchMouseEvent"]
    assert [e["type"] for e in events] == ["mouseMoved", "mousePressed", "mouseReleased"]
    assert all(e["x"] == 100.0 and e["y"] == 50.0 for e in events)
    assert events[1]["button"] == "left" and events[1]["clickCount"] == 1


def test_click_missing_selector_returns_false():
    ws = FakeWS({"DOM.getDocument": doc_reply(1),
                 "DOM.querySelector": {"nodeId": 0}})
    ep = make_endpoint(ws=ws)
    assert ep.click("#nope") is False
    assert not any(m["method"] == "Input.dispatchMouseEvent" for m in ws.sent)


def test_click_tolerates_missing_scroll_into_view():
    class NoScrollWS(FakeWS):
        def recv(self):
            msg = self.sent[-1]
            if msg["method"] == "DOM.scrollIntoViewIfNeeded":
                return json.dumps({"id": msg["id"],
                                   "error": {"message": "unknown method"}})
            return super().recv()

    ws = NoScrollWS({
        "DOM.getDocument": doc_reply(1),
        "DOM.querySelector": {"nodeId": 5},
        "Runtime.evaluate": {"result": {"value": {"x": 1.0, "y": 2.0,
                                                   "w": 1.0, "h": 1.0}}},
        "Input.dispatchMouseEvent": {},
    })
    ep = make_endpoint(ws=ws)
    assert ep.click("#save") is True


# -- type / read / scroll ---------------------------------------------------------------


def test_type_focuses_clears_inserts_and_fires_events():
    ws = FakeWS({
        "DOM.getDocument": doc_reply(1),
        "DOM.querySelector": {"nodeId": 9},
        "Runtime.evaluate": [
            {"result": {"value": True}},    # focus+clear
            {"result": {"value": None}},    # input/change dispatch
        ],
        "Input.insertText": {},
    })
    ep = make_endpoint(ws=ws)
    assert ep.type_text("input[name=q]", "hello") is True
    methods = [m["method"] for m in ws.sent]
    assert "Input.insertText" in methods
    insert = next(m for m in ws.sent if m["method"] == "Input.insertText")
    assert insert["params"] == {"text": "hello"}
    focus_expr = ws.sent[2]["params"]["expression"]
    assert "el.focus()" in focus_expr and "el.value = ''" in focus_expr


def test_type_append_keeps_existing_value():
    ws = FakeWS({
        "DOM.getDocument": doc_reply(1),
        "DOM.querySelector": {"nodeId": 9},
        "Runtime.evaluate": [{"result": {"value": True}},
                             {"result": {"value": None}}],
        "Input.insertText": {},
    })
    ep = make_endpoint(ws=ws)
    assert ep.type_text("#notes", "more", append=True) is True
    focus_expr = ws.sent[2]["params"]["expression"]
    assert "el.value = ''" not in focus_expr


def test_type_missing_element_returns_false():
    ws = FakeWS({"DOM.getDocument": doc_reply(1),
                 "DOM.querySelector": {"nodeId": 0}})
    ep = make_endpoint(ws=ws)
    assert ep.type_text("#nope", "x") is False


def test_read_returns_inner_text():
    ws = FakeWS({"Runtime.evaluate": {"result": {"value": "Saved OK"}}})
    ep = make_endpoint(ws=ws)
    assert ep.read("#status") == "Saved OK"


def test_read_missing_returns_empty():
    ws = FakeWS({"Runtime.evaluate": {"result": {"value": ""}}})
    ep = make_endpoint(ws=ws)
    assert ep.read("#status") == ""


def test_scroll_element_and_page():
    ws = FakeWS({"Runtime.evaluate": {"result": {"value": True}}})
    ep = make_endpoint(ws=ws)
    assert ep.scroll("#list", 2) is True
    assert "scrollBy(0, 200)" in ws.sent[0]["params"]["expression"]
    assert ep.scroll("body", -1) is True
    assert "window.scrollBy(0, -100)" in ws.sent[1]["params"]["expression"]


def test_tree_snapshot_builds_outline():
    ws = FakeWS({"Runtime.evaluate": {"result": {"value": "body\n  div#main"}}})
    ep = make_endpoint(ws=ws)
    snap = ep.tree_snapshot()
    assert "div#main" in snap
    assert "document.body" in ws.sent[0]["params"]["expression"]


# -- target discovery ----------------------------------------------------------------------


def test_list_targets_hits_json_list():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        return httpx.Response(200, json=[
            {"id": "ABC", "type": "page", "title": "Test",
             "url": "https://example.com",
             "webSocketDebuggerUrl": "ws://127.0.0.1:9222/devtools/page/ABC"},
        ])

    transport = httpx.MockTransport(handler)
    real_get = httpx.get
    httpx.get = lambda url, **kw: httpx.Client(transport=transport).get(url, **kw)
    try:
        targets = list_targets("127.0.0.1", 9222)
    finally:
        httpx.get = real_get
    assert seen["url"] == "http://127.0.0.1:9222/json/list"
    assert targets[0]["webSocketDebuggerUrl"].endswith("/ABC")
