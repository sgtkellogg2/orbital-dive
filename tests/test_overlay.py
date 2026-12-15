"""Overlay scene-model tests: pure Python, run on any platform.

Covers animation math (ripple growth/fade, teaching pulse, preview
countdown), expiry/pruning, thread-safe snapshotting, and the public
OverlayLayer API surface without starting the Windows backend.
"""

import threading

import pytest

from orbital_dive.overlay.layer import OverlayLayer
from orbital_dive.overlay.scene import (
    Caption,
    OverlayScene,
    PreviewBubble,
    Ripple,
    TeachingCircle,
)


def clock_scene(t0: float = 1000.0) -> tuple[OverlayScene, list[float]]:
    """Scene with an injectable clock; returns (scene, now-holder)."""
    scene = OverlayScene()
    now = [t0]
    scene._clock = lambda: now[0]
    return scene, now


# -- ripple ------------------------------------------------------------------


def test_ripple_grows_and_fades():
    r = Ripple(10, 20, started_at=100.0, duration=0.6, max_radius=48.0)
    assert r.radius(100.0) == 0.0
    assert r.alpha(100.0) == 1.0
    mid = r.radius(100.3)
    assert 0.0 < mid < 48.0
    assert r.radius(100.6) == pytest.approx(48.0, abs=1e-6)
    assert r.alpha(100.6) == pytest.approx(0.0, abs=1e-9)
    assert not r.expired(100.59)
    assert r.expired(100.7)
    # clamped outside its lifetime
    assert r.progress(99.0) == 0.0
    assert r.progress(200.0) == 1.0


def test_ripple_ease_out_is_front_loaded():
    r = Ripple(0, 0, started_at=0.0, duration=1.0, max_radius=100.0)
    # first half of life covers more than half the radius (ease-out)
    assert r.radius(0.5) == pytest.approx(75.0)  # ease-out: 75% at half-life


# -- teaching circle ----------------------------------------------------------


def test_teaching_circle_pulse_bounds():
    c = TeachingCircle(5, 5, 30.0, "Save button", started_at=0.0)
    for t in (0.0, 0.15, 0.3, 0.6, 0.9, 1.2, 7.7):
        assert 0.94 <= c.pulse_scale(t) <= 1.06
    assert c.pulse_scale(0.3) == pytest.approx(1.05, abs=1e-9)


def test_teaching_circle_expiry():
    sticky = TeachingCircle(0, 0, 10.0, started_at=0.0)
    assert not sticky.expired(1e6)
    timed = TeachingCircle(0, 0, 10.0, started_at=0.0, duration=2.0)
    assert not timed.expired(1.9)
    assert timed.expired(2.0)


# -- caption / preview ---------------------------------------------------------


def test_caption_ttl():
    sticky = Caption("Working...", started_at=0.0)
    assert not sticky.expired(1e6)
    timed = Caption("Working...", started_at=0.0, ttl=5.0)
    assert not timed.expired(4.9)
    assert timed.expired(5.0)


def test_preview_countdown():
    p = PreviewBubble("Delete invoice?", seconds=3.0, started_at=10.0)
    assert p.remaining(10.0) == 3.0
    assert p.remaining(11.5) == pytest.approx(1.5)
    assert p.remaining(13.0) == 0.0
    assert p.remaining(99.0) == 0.0  # never negative
    assert not p.expired(12.9)
    assert p.expired(13.0)


def test_preview_rejects_nonpositive_seconds():
    scene, _ = clock_scene()
    with pytest.raises(ValueError):
        scene.set_preview("bad", 0.0)
    with pytest.raises(ValueError):
        scene.set_preview("bad", -1.0)


# -- scene state ----------------------------------------------------------------


def test_scene_mutators_and_snapshot():
    scene, now = clock_scene()
    scene.show_cursor_at(100, 200)
    scene.add_ripple(100, 200)
    scene.teach(300, 400, 25.0, "toolbar")
    scene.set_caption("Opening Invoice 2847...")
    scene.set_preview("Send email to all?", 3.0, x=100, y=200)

    snap = scene.snapshot()
    assert snap.cursor_visible and (snap.cursor_x, snap.cursor_y) == (100, 200)
    assert len(snap.ripples) == 1
    assert len(snap.circles) == 1 and snap.circles[0].label == "toolbar"
    assert snap.caption is not None and snap.caption.text == "Opening Invoice 2847..."
    assert snap.preview is not None
    assert snap.preview.text == "Send email to all?"
    assert snap.preview.remaining(now[0]) == pytest.approx(3.0)

    # snapshot is a copy: later mutation does not leak into it
    scene.hide_cursor()
    scene.clear_teaching()
    assert snap.cursor_visible
    assert len(snap.circles) == 1


def test_scene_prune_drops_expired_only():
    scene, now = clock_scene()
    scene.add_ripple(1, 1)                       # 0.6s life
    scene.teach(2, 2, 10.0, duration=1.0)        # timed circle
    scene.teach(3, 3, 10.0)                      # sticky circle
    scene.set_caption("hi", ttl=0.5)
    scene.set_preview("danger", 2.0)

    now[0] += 1.1
    scene.prune()
    assert scene.ripples == []
    assert scene.caption is None
    assert len(scene.circles) == 1               # sticky survives, timed dies
    assert scene.circles[0].x == 3
    assert scene.preview is not None

    now[0] += 1.5
    scene.prune()
    assert scene.preview is None
    assert len(scene.circles) == 1


def test_scene_is_empty():
    scene, _ = clock_scene()
    assert scene.is_empty()
    scene.show_cursor_at(0, 0)
    assert not scene.is_empty()
    scene.hide_cursor()
    assert scene.is_empty()
    scene.set_caption("x")
    assert not scene.is_empty()
    scene.clear_caption()
    assert scene.is_empty()


def test_scene_thread_safety_smoke():
    scene = OverlayScene()
    errors = []

    def writer():
        try:
            for i in range(500):
                scene.show_cursor_at(i, i)
                scene.add_ripple(i, i)
                scene.set_caption(f"step {i}")
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    def reader():
        try:
            for _ in range(500):
                scene.prune()
                scene.snapshot()
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=writer), threading.Thread(target=reader)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    assert not errors
    assert all(not t.is_alive() for t in threads)


# -- public layer API (no Windows backend) ---------------------------------------


def test_layer_api_updates_scene_without_start():
    layer = OverlayLayer()
    assert not layer.running
    layer.show_cursor_at(50, 60)
    layer.ripple(50, 60)
    layer.teach(70, 80, 20.0, "OK button", duration=2.0)
    layer.caption("Clicking OK...")
    layer.preview("Overwrite file?", 3.0)

    snap = layer.scene.snapshot()
    assert (snap.cursor_x, snap.cursor_y) == (50, 60)
    assert len(snap.ripples) == 1
    assert snap.circles[0].label == "OK button"
    assert snap.caption is not None and snap.caption.text == "Clicking OK..."
    assert snap.preview is not None and snap.preview.seconds == 3.0

    layer.hide_cursor()
    layer.clear_teaching()
    layer.clear_caption()
    layer.clear_preview()
    layer.scene.prune(layer.scene._clock() + 1.0)  # let the ripple expire
    assert layer.scene.is_empty()


def test_layer_start_requires_windows():
    import sys

    layer = OverlayLayer()
    if sys.platform == "win32":
        pytest.skip("Windows backend start is covered by the manual smoke script")
    with pytest.raises(RuntimeError, match="Windows"):
        layer.start()
    # stop() is safe even when never started
    layer.stop()
    assert not layer.running