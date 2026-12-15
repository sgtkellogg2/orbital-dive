"""CDP backend for browsers: DOM + Chrome DevTools Protocol.

Kept from the earlier browser-automation approach as one backend among
several; the DOM is the richest control surface for web pages.
"""


class CDPEndpoint:
    def __init__(self, ws_url: str = ""):
        self.ws_url = ws_url

    def query(self, selector: str) -> list[str]:
        raise NotImplementedError("Phase 3: CDP DOM.querySelector")

    def click(self, selector: str) -> bool:
        raise NotImplementedError("Phase 3: CDP dispatchMouseEvent")
