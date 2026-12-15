"""EmergencyStop tests: sticky flag, first-call semantics, callback fan-out.

Pure Python, any platform.
"""

import threading

from orbital_dive.loop.stop import EmergencyStop


def test_starts_unstopped():
    stop = EmergencyStop()
    assert not stop.stopped and not stop
    assert stop.reason == ""


def test_stop_is_sticky_and_first_call_wins():
    stop = EmergencyStop()
    assert stop.stop("user pressed the button") is True
    assert stop.stopped and stop
    assert stop.reason == "user pressed the button"
    # later calls are no-ops and never overwrite the first reason
    assert stop.stop("something else") is False
    assert stop.reason == "user pressed the button"


def test_reset_clears_for_new_session():
    stop = EmergencyStop()
    stop.stop("first session")
    stop.reset()
    assert not stop.stopped and stop.reason == ""
    assert stop.stop("second session") is True


def test_on_stop_callback_fires_once():
    seen = []
    stop = EmergencyStop(on_stop=seen.append)
    stop.stop("a")
    stop.stop("b")
    assert seen == ["a"]


def test_broken_callback_does_not_block_stop():
    def bad(reason):
        raise ValueError("observer bug")
    stop = EmergencyStop(on_stop=bad)
    assert stop.stop("still stops") is True
    assert stop.stopped


def test_thread_safe_single_fire():
    stop = EmergencyStop()
    fired = []
    barrier = threading.Barrier(8)

    def racer():
        barrier.wait()
        fired.append(stop.stop("race"))

    threads = [threading.Thread(target=racer) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sum(fired) == 1  # exactly one thread actually stopped it
    assert stop.stopped
