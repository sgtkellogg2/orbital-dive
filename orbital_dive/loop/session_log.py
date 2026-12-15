"""JSONL session log: every loop step on disk, for replay and debugging.

One file per session (``sessions/session-<stamp>-<id>.jsonl``), one JSON
object per line: ``{"seq", "ts", "wall", "event", ...payload}``. Events
cover the whole closed loop — instructions, screen deltas, perception
summaries, planner context/plan, each executed step, re-observation,
budget cuts, cancels and the emergency stop — so a session can be
replayed or audited after the fact.

This is the one deliberate exception to the zero-retention rule for
pixels: only TEXT is ever written (no frames, no audio). The log is
append-only, flushed per record, thread-safe (the capture/voice threads
append while the loop thread writes), and survives a kill mid-turn.
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Iterator


class SessionLog:
    """Append-only JSONL record of one agent session.

    ``path`` may be a directory (a timestamped session file is created
    inside it) or an explicit ``.jsonl`` file path. ``clock`` is injectable
    for tests; ``ts`` is monotonic seconds since session start, ``wall``
    is the wall-clock epoch so logs from different runs can be aligned.
    """

    def __init__(self, path: str | Path | None = None, *,
                 session_id: str | None = None,
                 clock=time.monotonic):
        self.session_id = session_id or uuid.uuid4().hex[:8]
        self._clock = clock
        self._start = clock()
        self._lock = threading.Lock()
        self._seq = 0
        self._closed = False
        if path is None:
            path = Path("sessions")
        path = Path(path)
        if path.suffix != ".jsonl":
            path.mkdir(parents=True, exist_ok=True)
            stamp = time.strftime("%Y%m%d-%H%M%S")
            path = path / f"session-{stamp}-{self.session_id}.jsonl"
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._fh = path.open("a", encoding="utf-8")

    # -- writing -------------------------------------------------------------

    def log(self, event: str, **payload: Any) -> dict[str, Any]:
        """Append one record; returns it (seq/ts/wall/event + payload)."""
        with self._lock:
            if self._closed:
                raise RuntimeError("session log is closed")
            self._seq += 1
            record = {
                "seq": self._seq,
                "ts": round(self._clock() - self._start, 6),
                "wall": round(time.time(), 6),
                "event": event,
            }
            record.update(payload)
            self._fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
            self._fh.flush()
            return record

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._closed = True
                self._fh.close()

    def __enter__(self) -> "SessionLog":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    @property
    def records_written(self) -> int:
        with self._lock:
            return self._seq


def read_session(path: str | Path) -> list[dict[str, Any]]:
    """Load a session log back as records, in order (replay/debugging).

    Tolerates a truncated final line (a kill mid-write): complete records
    are returned, the partial tail is dropped.
    """
    records: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                break  # truncated tail after a hard stop; keep the rest
    return records


def iter_session(path: str | Path) -> Iterator[dict[str, Any]]:
    """Streaming variant of read_session for large logs."""
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                return


def replay_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compact replay digest: event counts, steps run, stop reason."""
    counts: dict[str, int] = {}
    steps_ok = steps_failed = 0
    stop_reason = ""
    end_reason = ""
    for rec in records:
        event = rec.get("event", "?")
        counts[event] = counts.get(event, 0) + 1
        if event == "step_result":
            if rec.get("ok"):
                steps_ok += 1
            else:
                steps_failed += 1
        if event == "emergency_stop":
            stop_reason = rec.get("reason", stop_reason)
        if event in ("turn_end", "session_end"):
            end_reason = rec.get("reason", end_reason)
    return {"events": counts, "steps_ok": steps_ok,
            "steps_failed": steps_failed,
            "last_reason": stop_reason or end_reason}
