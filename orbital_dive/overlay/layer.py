"""Transparent always-on-top fullscreen layer (Phase 4).

Draws: the agent cursor (distinct color/shape, click ripples, teaching
circles), action captions ("Opening Invoice 2847..."), and preview
bubbles for destructive actions. A human watching should always know
what the agent thinks it is doing.

Windows implementation: a WS_EX_LAYERED | WS_EX_TRANSPARENT |
WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW popup covering the virtual desktop,
kept HWND_TOPMOST, painted with GDI into a 32-bit DIB and pushed via
UpdateLayeredWindow(ULW_ALPHA) so per-pixel alpha gives smooth rings and
text on a fully transparent background. The window never takes focus
and is click-through: all input passes to whatever is underneath.

The scene model (scene.py) is platform-free and unit-tested anywhere;
this module only imports pywin32 when actually started on Windows.
"""

from __future__ import annotations

import sys
import threading
import time

from orbital_dive.overlay.scene import OverlayScene

# Agent palette (BGRA tuples for GDI): cyan cursor, amber warning bubble.
CURSOR_COLOR = (255, 220, 0, 255)      # cyan-ish BGR + alpha
CURSOR_OUTLINE = (40, 40, 40, 255)
RIPPLE_COLOR = (255, 220, 0)
CIRCLE_COLOR = (80, 200, 255)          # warm yellow-orange
CAPTION_BG = (30, 30, 30, 210)
CAPTION_FG = (255, 255, 255, 255)
PREVIEW_BG = (20, 60, 160, 230)        # dark amber
PREVIEW_FG = (255, 255, 255, 255)


class OverlayLayer:
    """Public overlay API. Safe to construct on any platform.

    start() raises RuntimeError off-Windows; everything else updates the
    scene so callers can be written and tested without a display.
    """

    def __init__(self, fps: float = 30.0, scene: OverlayScene | None = None):
        self.fps = fps
        self.scene = scene if scene is not None else OverlayScene()
        self._backend: "_WindowsBackend | None" = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

    # -- lifecycle ---------------------------------------------------------

    def start(self) -> None:
        if sys.platform != "win32":
            raise RuntimeError(
                "OverlayLayer requires Windows (pywin32 layered window); "
                "run on the Cockpit PC, not inside WSL."
            )
        if self._thread is not None:
            return
        self._stop.clear()
        self._backend = _WindowsBackend(self.scene, self.fps, self._stop)
        self._thread = threading.Thread(target=self._backend.run,
                                        name="overlay-layer", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        self._backend = None

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def __enter__(self) -> "OverlayLayer":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()

    # -- drawing commands (thread-safe, work before start too) -------------

    def show_cursor_at(self, x: int, y: int) -> None:
        """Move the agent's virtual cursor to screen coordinates."""
        self.scene.show_cursor_at(x, y)

    def hide_cursor(self) -> None:
        self.scene.hide_cursor()

    def ripple(self, x: int, y: int) -> None:
        """Click feedback ring at the click point."""
        self.scene.add_ripple(x, y)

    def teach(self, x: int, y: int, radius: float, label: str = "",
              *, duration: float | None = None) -> None:
        """Pulsing teaching circle around an element being explained."""
        self.scene.teach(x, y, radius, label, duration=duration)

    def clear_teaching(self) -> None:
        self.scene.clear_teaching()

    def caption(self, text: str, *, ttl: float | None = None) -> None:
        """One-line action caption, e.g. 'Opening Invoice 2847...'."""
        self.scene.set_caption(text, ttl=ttl)

    def clear_caption(self) -> None:
        self.scene.clear_caption()

    def preview(self, text: str, seconds: float, *,
                x: int | None = None, y: int | None = None) -> None:
        """Dangerous-action preview bubble with countdown (gate flow).

        Call during DangerousActionGate's preview pause; the bubble shows
        the remaining seconds and disappears when they run out.
        """
        self.scene.set_preview(text, seconds, x=x, y=y)

    def clear_preview(self) -> None:
        self.scene.clear_preview()


class _WindowsBackend:
    """Owns the layered window and its render loop (Windows only).

    All Win32 calls happen on the render thread: window creation, message
    pump and painting share one thread, which is what layered windows
    expect. Public methods only touch the thread-safe scene.
    """

    def __init__(self, scene: OverlayScene, fps: float, stop: threading.Event):
        self.scene = scene
        self.frame_interval = 1.0 / max(fps, 1.0)
        self.stop = stop
        self.hwnd = None
        # GDI state defaults so _cleanup is safe if init failed partway.
        self.screen_dc = None
        self.mem_dc = None
        self.dib = None
        self.bits = None
        self.old_bmp = None
        self.font_caption = None
        self.font_label = None
        self.font_preview = None

    # -- win32 plumbing ----------------------------------------------------

    def run(self) -> None:
        import ctypes
        import ctypes.wintypes

        import win32api
        import win32con
        import win32gui

        self._ctypes = ctypes
        self._con = win32con
        self._gui = win32gui

        # Per-monitor DPI awareness so our pixel coordinates match the
        # executor's SendInput coordinates on scaled displays.
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except (AttributeError, OSError):
            try:
                ctypes.windll.user32.SetProcessDPIAware()
            except (AttributeError, OSError):
                pass

        self.origin_x = win32api.GetSystemMetrics(win32con.SM_XVIRTUALSCREEN)
        self.origin_y = win32api.GetSystemMetrics(win32con.SM_YVIRTUALSCREEN)
        self.width = win32api.GetSystemMetrics(win32con.SM_CXVIRTUALSCREEN)
        self.height = win32api.GetSystemMetrics(win32con.SM_CYVIRTUALSCREEN)

        ex_style = (win32con.WS_EX_LAYERED | win32con.WS_EX_TRANSPARENT
                    | win32con.WS_EX_NOACTIVATE | win32con.WS_EX_TOOLWINDOW
                    | win32con.WS_EX_TOPMOST)
        self.hwnd = win32gui.CreateWindowEx(
            ex_style, self._register_class(), "OrbitalDiveOverlay",
            win32con.WS_POPUP,
            self.origin_x, self.origin_y, self.width, self.height,
            0, 0, win32api.GetModuleHandle(None), None,
        )
        # Topmost without activating; SWP_NOACTIVATE keeps focus untouched.
        win32gui.SetWindowPos(
            self.hwnd, win32con.HWND_TOPMOST, 0, 0, 0, 0,
            win32con.SWP_NOMOVE | win32con.SWP_NOSIZE | win32con.SWP_NOACTIVATE,
        )
        win32gui.ShowWindow(self.hwnd, win32con.SW_SHOWNOACTIVATE)

        self._init_gdi()
        try:
            self._loop()
        finally:
            self._cleanup()

    def _register_class(self) -> str:
        import win32gui

        wc = win32gui.WNDCLASS()
        wc.lpszClassName = "OrbitalDiveOverlayClass"
        wc.lpfnWndProc = win32gui.DefWindowProc
        wc.hCursor = 0  # never show a system cursor over the overlay
        try:
            return win32gui.RegisterClass(wc)
        except win32gui.error:
            # Class already registered by a previous layer in this process.
            return wc.lpszClassName

    def _init_gdi(self) -> None:
        ctypes = self._ctypes
        gdi = ctypes.windll.gdi32
        user = ctypes.windll.user32

        # Explicit 64-bit-safe signatures: default ctypes restype is c_int,
        # which truncates HDC/HGDIOBJ handles on Win64.
        gdi.CreateCompatibleDC.argtypes = [ctypes.c_void_p]
        gdi.CreateCompatibleDC.restype = ctypes.c_void_p
        gdi.CreateDIBSection.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint,
            ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_uint]
        gdi.CreateDIBSection.restype = ctypes.c_void_p
        gdi.SelectObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        gdi.SelectObject.restype = ctypes.c_void_p
        gdi.DeleteObject.argtypes = [ctypes.c_void_p]
        gdi.DeleteDC.argtypes = [ctypes.c_void_p]
        gdi.CreatePen.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_uint]
        gdi.CreatePen.restype = ctypes.c_void_p
        gdi.CreateSolidBrush.argtypes = [ctypes.c_uint]
        gdi.CreateSolidBrush.restype = ctypes.c_void_p
        gdi.CreateFontW.restype = ctypes.c_void_p
        gdi.MoveToEx.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                                 ctypes.c_void_p]
        gdi.LineTo.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        gdi.Polygon.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
        gdi.RoundRect.argtypes = [ctypes.c_void_p] + [ctypes.c_int] * 6
        gdi.SetTextColor.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        gdi.SetBkMode.argtypes = [ctypes.c_void_p, ctypes.c_int]
        gdi.TextOutW.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                                 ctypes.c_wchar_p, ctypes.c_int]
        gdi.GetTextExtentPoint32W.argtypes = [
            ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_int, ctypes.c_void_p]
        user.GetDC.argtypes = [ctypes.c_void_p]
        user.GetDC.restype = ctypes.c_void_p
        user.ReleaseDC.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        user.UpdateLayeredWindow.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p,
            ctypes.c_uint]

        self.screen_dc = user.GetDC(0)
        self.mem_dc = gdi.CreateCompatibleDC(self.screen_dc)

        class BITMAPINFOHEADER(ctypes.Structure):
            _fields_ = [
                ("biSize", ctypes.c_uint32), ("biWidth", ctypes.c_int32),
                ("biHeight", ctypes.c_int32), ("biPlanes", ctypes.c_uint16),
                ("biBitCount", ctypes.c_uint16), ("biCompression", ctypes.c_uint32),
                ("biSizeImage", ctypes.c_uint32), ("biXPelsPerMeter", ctypes.c_int32),
                ("biYPelsPerMeter", ctypes.c_int32), ("biClrUsed", ctypes.c_uint32),
                ("biClrImportant", ctypes.c_uint32),
            ]

        bmi = BITMAPINFOHEADER()
        bmi.biSize = ctypes.sizeof(BITMAPINFOHEADER)
        bmi.biWidth = self.width
        bmi.biHeight = -self.height  # top-down rows
        bmi.biPlanes = 1
        bmi.biBitCount = 32
        bmi.biCompression = 0  # BI_RGB

        bits = ctypes.c_void_p()
        self.dib = gdi.CreateDIBSection(
            self.mem_dc, ctypes.byref(bmi), 0, ctypes.byref(bits), None, 0)
        if not self.dib or not bits.value:
            raise OSError("CreateDIBSection failed for overlay surface")
        self.bits = bits.value
        self.old_bmp = gdi.SelectObject(self.mem_dc, self.dib)
        self.row_bytes = self.width * 4

        # Fonts for captions / labels / countdown.
        self.font_caption = self._make_font(-22, 600)
        self.font_label = self._make_font(-16, 500)
        self.font_preview = self._make_font(-20, 600)
        gdi.SetBkMode(self.mem_dc, 1)  # TRANSPARENT text background

    def _make_font(self, height: int, weight: int):
        gdi = self._ctypes.windll.gdi32
        return gdi.CreateFontW(height, 0, 0, 0, weight, 0, 0, 0, 1, 0, 0, 4, 0,
                               "Segoe UI")

    # -- render loop -------------------------------------------------------

    def _loop(self) -> None:
        msg = self._ctypes.wintypes.MSG()
        user = self._ctypes.windll.user32
        while not self.stop.is_set():
            # Drain messages without blocking (layered window needs a pump).
            while user.PeekMessageW(self._ctypes.byref(msg), 0, 0, 0, 1):
                user.TranslateMessage(self._ctypes.byref(msg))
                user.DispatchMessageW(self._ctypes.byref(msg))
            t0 = time.monotonic()
            self.scene.prune(t0)
            snap = self.scene.snapshot(t0)
            self._paint(snap, t0)
            self._present()
            elapsed = time.monotonic() - t0
            self.stop.wait(max(self.frame_interval - elapsed, 0.001))

    def _paint(self, snap: OverlayScene, now: float) -> None:
        ctypes = self._ctypes
        # Clear to fully transparent.
        ctypes.memset(self.bits, 0, self.row_bytes * self.height)
        ox, oy = self.origin_x, self.origin_y

        for circle in snap.circles:
            self._draw_circle(circle.x - ox, circle.y - oy,
                              circle.radius * circle.pulse_scale(now),
                              CIRCLE_COLOR, alpha=200, width=3)
            if circle.label:
                self._draw_text(circle.label, circle.x - ox,
                                circle.y - oy - int(circle.radius) - 26,
                                self.font_label, CIRCLE_COLOR + (255,),
                                center=True)

        for ripple in snap.ripples:
            a = int(220 * ripple.alpha(now))
            if a > 0:
                self._draw_circle(ripple.x - ox, ripple.y - oy,
                                  ripple.radius(now), RIPPLE_COLOR,
                                  alpha=a, width=3)

        if snap.cursor_visible:
            self._draw_cursor(snap.cursor_x - ox, snap.cursor_y - oy)

        if snap.caption is not None:
            self._draw_caption(snap.caption.text)

        if snap.preview is not None:
            self._draw_preview(snap.preview, now)

    def _present(self) -> None:
        ctypes = self._ctypes
        user = ctypes.windll.user32

        class POINT(ctypes.Structure):
            _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]

        class SIZE(ctypes.Structure):
            _fields_ = [("cx", ctypes.c_long), ("cy", ctypes.c_long)]

        class BLENDFUNCTION(ctypes.Structure):
            _fields_ = [("BlendOp", ctypes.c_byte), ("BlendFlags", ctypes.c_byte),
                        ("SourceConstantAlpha", ctypes.c_byte),
                        ("AlphaFormat", ctypes.c_byte)]

        dst = POINT(self.origin_x, self.origin_y)
        src = POINT(0, 0)
        size = SIZE(self.width, self.height)
        blend = BLENDFUNCTION(0, 0, 255, 1)  # AC_SRC_OVER, AC_SRC_ALPHA
        user.UpdateLayeredWindow(self.hwnd, self.screen_dc,
                                 ctypes.byref(dst), ctypes.byref(size),
                                 self.mem_dc, ctypes.byref(src), 0,
                                 ctypes.byref(blend), 2)  # ULW_ALPHA

    # -- primitives (GDI on the DIB; alpha applied manually) ----------------

    def _draw_circle(self, cx: int, cy: int, radius: float, rgb: tuple,
                     *, alpha: int, width: int) -> None:
        """Antialiased-ish ring drawn as short line segments with alpha."""
        import math

        gdi = self._ctypes.windll.gdi32
        b, g, r = rgb
        colorref = r | (g << 8) | (b << 16)
        pen = gdi.CreatePen(0, width, colorref)  # PS_SOLID
        old_pen = gdi.SelectObject(self.mem_dc, pen)
        steps = max(int(radius * 1.5), 24)
        pts = [(int(cx + radius * math.cos(2 * math.pi * i / steps)),
                int(cy + radius * math.sin(2 * math.pi * i / steps)))
               for i in range(steps + 1)]
        gdi.MoveToEx(self.mem_dc, pts[0][0], pts[0][1], None)
        for px, py in pts[1:]:
            gdi.LineTo(self.mem_dc, px, py)
        gdi.SelectObject(self.mem_dc, old_pen)
        gdi.DeleteObject(pen)
        self._apply_alpha_ring(cx, cy, radius, width, alpha)

    def _apply_alpha_ring(self, cx: int, cy: int, radius: float,
                          width: int, alpha: int) -> None:
        """Scale the alpha channel of pixels near the ring we just drew.

        GDI writes opaque pixels into the DIB; UpdateLayeredWindow needs
        premultiplied BGRA, so set alpha (and scale RGB) in the ring band.
        """
        ctypes = self._ctypes
        r_out = radius + width + 1
        r_in = max(radius - width - 1, 0)
        x0 = max(int(cx - r_out), 0)
        x1 = min(int(cx + r_out) + 1, self.width)
        y0 = max(int(cy - r_out), 0)
        y1 = min(int(cy + r_out) + 1, self.height)
        if x1 <= x0 or y1 <= y0:
            return
        buf = (ctypes.c_ubyte * (self.row_bytes * self.height)).from_address(self.bits)
        scale = alpha / 255.0
        for y in range(y0, y1):
            row = y * self.row_bytes
            dy = y - cy
            for x in range(x0, x1):
                dx = x - cx
                d2 = dx * dx + dy * dy
                if r_in * r_in <= d2 <= r_out * r_out:
                    i = row + x * 4
                    if buf[i] or buf[i + 1] or buf[i + 2]:
                        buf[i] = int(buf[i] * scale)
                        buf[i + 1] = int(buf[i + 1] * scale)
                        buf[i + 2] = int(buf[i + 2] * scale)
                        buf[i + 3] = alpha

    def _draw_cursor(self, x: int, y: int) -> None:
        """Distinct agent cursor: filled arrow with dark outline."""
        gdi = self._ctypes.windll.gdi32
        b, g, r, a = CURSOR_COLOR
        brush = gdi.CreateSolidBrush(r | (g << 8) | (b << 16))
        ob, og, orr, _ = CURSOR_OUTLINE
        pen = gdi.CreatePen(0, 2, orr | (og << 8) | (ob << 16))
        old_brush = gdi.SelectObject(self.mem_dc, brush)
        old_pen = gdi.SelectObject(self.mem_dc, pen)
        pts = ((x, y), (x, y + 22), (x + 6, y + 17), (x + 11, y + 26),
               (x + 15, y + 24), (x + 10, y + 15), (x + 17, y + 14))
        arr = (self._ctypes.wintypes.POINT * len(pts))()
        for i, (px, py) in enumerate(pts):
            arr[i].x, arr[i].y = px, py
        gdi.Polygon(self.mem_dc, arr, len(pts))
        gdi.SelectObject(self.mem_dc, old_brush)
        gdi.SelectObject(self.mem_dc, old_pen)
        gdi.DeleteObject(brush)
        gdi.DeleteObject(pen)
        self._fill_alpha_box(x - 2, y - 2, x + 20, y + 29, a)

    def _fill_alpha_box(self, x0: int, y0: int, x1: int, y1: int,
                        alpha: int) -> None:
        """Set premultiplied alpha on non-transparent pixels in a box."""
        ctypes = self._ctypes
        x0, y0 = max(x0, 0), max(y0, 0)
        x1, y1 = min(x1, self.width), min(y1, self.height)
        buf = (ctypes.c_ubyte * (self.row_bytes * self.height)).from_address(self.bits)
        scale = alpha / 255.0
        for y in range(y0, y1):
            row = y * self.row_bytes
            for x in range(x0, x1):
                i = row + x * 4
                if buf[i] or buf[i + 1] or buf[i + 2]:
                    buf[i] = int(buf[i] * scale)
                    buf[i + 1] = int(buf[i + 1] * scale)
                    buf[i + 2] = int(buf[i + 2] * scale)
                    buf[i + 3] = alpha

    def _text_size(self, text: str, font) -> tuple[int, int]:
        gdi = self._ctypes.windll.gdi32
        old = gdi.SelectObject(self.mem_dc, font)

        class SIZE(self._ctypes.Structure):
            _fields_ = [("cx", self._ctypes.c_long), ("cy", self._ctypes.c_long)]

        size = SIZE()
        gdi.GetTextExtentPoint32W(self.mem_dc, text, len(text),
                                  self._ctypes.byref(size))
        gdi.SelectObject(self.mem_dc, old)
        return size.cx, size.cy

    def _draw_text(self, text: str, x: int, y: int, font, color: tuple,
                   *, center: bool = False) -> tuple[int, int, int, int]:
        gdi = self._ctypes.windll.gdi32
        w, h = self._text_size(text, font)
        if center:
            x -= w // 2
        old = gdi.SelectObject(self.mem_dc, font)
        b, g, r, a = color
        gdi.SetTextColor(self.mem_dc, r | (g << 8) | (b << 16))
        gdi.TextOutW(self.mem_dc, x, y, text, len(text))
        gdi.SelectObject(self.mem_dc, old)
        self._fill_alpha_box(x, y, x + w, y + h, a)
        return x, y, w, h

    def _rounded_panel(self, x: int, y: int, w: int, h: int,
                       bg: tuple) -> None:
        gdi = self._ctypes.windll.gdi32
        b, g, r, a = bg
        brush = gdi.CreateSolidBrush(r | (g << 8) | (b << 16))
        pen = gdi.CreatePen(0, 1, r | (g << 8) | (b << 16))
        old_brush = gdi.SelectObject(self.mem_dc, brush)
        old_pen = gdi.SelectObject(self.mem_dc, pen)
        gdi.RoundRect(self.mem_dc, x, y, x + w, y + h, 14, 14)
        gdi.SelectObject(self.mem_dc, old_brush)
        gdi.SelectObject(self.mem_dc, old_pen)
        gdi.DeleteObject(brush)
        gdi.DeleteObject(pen)
        self._fill_alpha_box(x, y, x + w, y + h, a)

    def _draw_caption(self, text: str) -> None:
        w, h = self._text_size(text, self.font_caption)
        pad = 14
        panel_w, panel_h = w + pad * 2, h + pad
        x = (self.width - panel_w) // 2
        y = self.height - panel_h - 48  # bottom-center, above taskbar
        self._rounded_panel(x, y, panel_w, panel_h, CAPTION_BG)
        self._draw_text(text, x + pad, y + pad // 2, self.font_caption,
                        CAPTION_FG)

    def _draw_preview(self, bubble, now: float) -> None:
        remaining = bubble.remaining(now)
        text = f"{bubble.text}  ({remaining:.0f}s)"
        w, h = self._text_size(text, self.font_preview)
        pad = 16
        panel_w, panel_h = w + pad * 2, h + pad
        if bubble.x is not None and bubble.y is not None:
            x = bubble.x - self.origin_x - panel_w // 2
            y = bubble.y - self.origin_y - panel_h - 24
        else:
            x = self.width - panel_w - 32
            y = 32
        x = min(max(x, 8), self.width - panel_w - 8)
        y = min(max(y, 8), self.height - panel_h - 8)
        self._rounded_panel(x, y, panel_w, panel_h, PREVIEW_BG)
        self._draw_text(text, x + pad, y + pad // 2, self.font_preview,
                        PREVIEW_FG)

    def _cleanup(self) -> None:
        gdi = self._ctypes.windll.gdi32
        user = self._ctypes.windll.user32
        for font in (self.font_caption, self.font_label, self.font_preview):
            if font:
                gdi.DeleteObject(font)
        if self.mem_dc:
            if self.old_bmp:
                gdi.SelectObject(self.mem_dc, self.old_bmp)
            gdi.DeleteDC(self.mem_dc)
        if self.dib:
            gdi.DeleteObject(self.dib)
        if self.screen_dc:
            user.ReleaseDC(0, self.screen_dc)
        if self.hwnd:
            self._gui.DestroyWindow(self.hwnd)
            self.hwnd = None