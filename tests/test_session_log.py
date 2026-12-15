"""Session log tests: JSONL records, replay, truncation tolerance.

Pure Python, any platform; all files live in pytest's tmp_path.
"""

import json
import threading

from orbital_dive.loop.session_log import (
    SessionLog,
    iter_session,
    read_session,
    replay_summary,
)


def test_log_creates_file_in_directory(tmp_path):
    with SessionLog(tmp_path) as log:
        assert log.path.parent == tmp_path
        assert log.path.suffix == ".jsonl"
        assert log.session_id in log.path.name
        log.log("turn_start", turn=1, instruction="open notepad")
    records = read_session(log.path)
    assert len(records) == 1
    rec = records[0]
    assert rec["seq"] == 1 and rec["event"] == "turn_start"
    assert rec["instruction"] == "open notepad"
    assert rec["ts"] >= 0 and rec["wall"] > 0


def test_log_explicit_file_path(tmp_path):
    path = tmp_path / "sub" / "my-session.jsonl"
    with SessionLog(path) as log:
        assert log.path == path
        log.log("a")
        log.log("b")
    assert [r["seq"] for r in read_session(path)] == [1, 2]


def test_log_records_are_one_json_object_per_line(tmp_path):
    with SessionLog(tmp_path / "s.jsonl") as log:
        log.log("step_result", ok=True, detail="clicked 'Save'")
        log.log("step_result", ok=False, detail="not found")
    lines = (tmp_path / "s.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    for line in lines:
        json.loads(line)  # each line parses standalone
    assert "clicked 'Save'" in lines[0]


def test_log_monotonic_ts_with_fake_clock(tmp_path):
    now = [100.0]
    with SessionLog(tmp_path / "s.jsonl", clock=lambda: now[0]) as log:
        log.log("a")
        now[0] += 2.5
        log.log("b")
    records = read_session(tmp_path / "s.jsonl")
    assert records[0]["ts"] == 0.0
    assert records[1]["ts"] == 2.5


def test_log_thread_safe_seq(tmp_path):
    with SessionLog(tmp_path / "s.jsonl") as log:
        def writer(n):
            for i in range(50):
                log.log("tick", thread=n, i=i)
        threads = [threading.Thread(target=writer, args=(n,)) for n in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    records = read_session(tmp_path / "s.jsonl")
    assert len(records) == 200
    assert [r["seq"] for r in records] == list(range(1, 201))


def test_log_flushes_per_record(tmp_path):
    log = SessionLog(tmp_path / "s.jsonl")
    log.log("early")
    # readable while still open (crash/kill survival)
    assert len(read_session(tmp_path / "s.jsonl")) == 1
    log.close()


def test_log_closed_rejects_writes(tmp_path):
    log = SessionLog(tmp_path / "s.jsonl")
    log.close()
    try:
        log.log("late")
        assert False, "expected RuntimeError"
    except RuntimeError:
        pass


def test_read_session_tolerates_truncated_tail(tmp_path):
    path = tmp_path / "s.jsonl"
    with SessionLog(path) as log:
        log.log("a")
        log.log("b")
    # simulate a kill mid-write: partial JSON on the last line
    with path.open("a", encoding="utf-8") as fh:
        fh.write('{"seq": 3, "event": "half')
    records = read_session(path)
    assert [r["event"] for r in records] == ["a", "b"]


def test_iter_session_streams(tmp_path):
    with SessionLog(tmp_path / "s.jsonl") as log:
        for i in range(5):
            log.log("tick", i=i)
    assert [r["i"] for r in iter_session(tmp_path / "s.jsonl")] == list(range(5))


def test_replay_summary_counts_steps_and_reason(tmp_path):
    with SessionLog(tmp_path / "s.jsonl") as log:
        log.log("session_start")
        log.log("turn_start", turn=1)
        log.log("step_result", ok=True)
        log.log("step_result", ok=True)
        log.log("step_result", ok=False)
        log.log("emergency_stop", reason="kill hotkey")
        log.log("session_end", reason="kill hotkey")
    summary = replay_summary(read_session(tmp_path / "s.jsonl"))
    assert summary["steps_ok"] == 2 and summary["steps_failed"] == 1
    assert summary["events"]["step_result"] == 3
    assert summary["last_reason"] == "kill hotkey"


def test_log_non_serializable_payload_falls_back_to_str(tmp_path):
    with SessionLog(tmp_path / "s.jsonl") as log:
        log.log("odd", obj=object())
    rec = read_session(tmp_path / "s.jsonl")[0]
    assert isinstance(rec["obj"], str)
