"""Seven-scenario legacy replay baseline and frozen golden SHA256 guard.

Drives ``retail_core.app.main`` on ``3c9edb98`` against ``RecordingBroker``
across all seven scenarios in ``fixtures/golden/replay_scenarios.json``,
verifies SHA256 integrity of all five frozen golden files, and rejects
``RETAIL_GOLDEN_REGEN`` in test/CI runs.
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import subprocess
import sys
import threading
import time
import types

import pytest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parents[2] / "contracts"))

from retail_recording_broker import RecordingBroker, packet_type  # noqa: E402
from test_wire_golden import assert_regen_forbidden, parse_publish  # noqa: E402
from validate_payload import check as check_payload  # noqa: E402

from retail_core import app as app_mod  # noqa: E402
from retail_core import video as video_mod  # noqa: E402
from retail_core.tracker import DetectionBox  # noqa: E402

GOLDEN_DIR = HERE / "fixtures" / "golden"
REPLAY_DATA = json.loads((GOLDEN_DIR / "replay_scenarios.json").read_text())

FROZEN_GOLDEN_SHA256 = {
    "replay_scenarios.json": "db8c59f5c35d6220c3bd571f759a5855048fffb5e7389d30d7fe0c9795e24c05",
    "wire_dual.json": "32ac6cc8bb722e76f336751569b15f23b8acb050399662f8916ce21ed7e681b6",
    "wire_ka0_password_only.json": "56e1094874e39c2c6ad43fbe4555199560f70400445caadb28a5970d5ff2c354",
    "wire_single.json": "6fa773447f0cc294f8c5a719a46d61d2b9f19d301bb64dff7095ecbe6bc45c3c",
    "wire_username_only.json": "049596c94e2584d8f10f7a14bf6d9f4d9b2aeba789c872484238b93a7993105c",
}

EXPECTED_SCENARIOS = (
    "departure_metrics",
    "empty_frames",
    "line_cross_confirm",
    "multi_stream_overrides",
    "occlusion_reappear",
    "process_restart_reset",
    "stream_outage_recovery",
)


def expand_script(steps):
    events = []
    for step in steps:
        if "repeat" in step:
            events.extend(("frame", step["boxes"]) for _ in range(step["repeat"]))
        elif "interp" in step:
            n, s, e = step["interp"], step["start"], step["end"]
            for i in range(n):
                t = i / max(1, n - 1)
                box = [round(s[k] + (e[k] - s[k]) * t, 4) for k in range(5)]
                events.append(("frame", [box]))
        elif "outage" in step:
            events.extend(("outage", None) for _ in range(step["outage"]))
        else:
            raise ValueError(f"unknown script step: {step!r}")
    return events


class ReplayClock:
    """Per-thread virtual clock; sleep() advances the stream's outage gap."""

    def __init__(self):
        self._local = threading.local()

    def monotonic(self):
        return getattr(self._local, "now", 1000.0)

    def advance(self, dt: float):
        self._local.now = self.monotonic() + dt

    def time(self):
        return 1_760_000_000.0 + self.monotonic()

    def sleep(self, seconds: float):
        self.advance(seconds)
        time.sleep(0.001)


class ReplayHarness:
    def __init__(self, scripts, fps: float):
        self.clock = ReplayClock()
        self.scripts = {sid: expand_script(steps) for sid, steps in scripts.items()}
        self.fps = float(fps)
        self.remaining = set(scripts)
        self.lock = threading.Lock()
        self.outage_closes = {sid: 0 for sid in scripts}
        self.reconnect_counts = {sid: 0 for sid in scripts}


HARNESS: ReplayHarness | None = None


class ReplaySource:
    backend_name = "replay_stub"
    reconnects = False

    def __init__(self, url, size=640, **_):
        self.stream_id = url.rsplit("/", 1)[-1]
        self.index = 0
        self.frame_idx = 0
        self._delivered = False
        self._need_reconnect = False

    def read(self):
        events = HARNESS.scripts[self.stream_id]
        if self.index >= len(events):
            with HARNESS.lock:
                HARNESS.remaining.discard(self.stream_id)
                if not HARNESS.remaining:
                    app_mod.RUNNING = False
            return None
        kind, boxes = events[self.index]
        self.index += 1
        if kind == "outage":
            return None
        if self._need_reconnect:
            with HARNESS.lock:
                HARNESS.reconnect_counts[self.stream_id] += 1
            self._need_reconnect = False
        self._delivered = True
        HARNESS.clock.advance(1.0 / HARNESS.fps)
        fidx = self.frame_idx
        self.frame_idx += 1
        return (self.stream_id, fidx, boxes)

    def close(self):
        if self._delivered and self.index < len(HARNESS.scripts.get(self.stream_id, ())):
            self._need_reconnect = True
            with HARNESS.lock:
                HARNESS.outage_closes[self.stream_id] += 1


class ReplayDetector:
    def detect(self, frame, score_threshold, nms_threshold):
        _, fidx, boxes = frame
        return [DetectionBox(*b) for b in boxes], 10.0 + (fidx % 7) * 0.35

    def close(self):
        pass


REPLAY_BACKEND = types.SimpleNamespace(create_detector=lambda cfg, stream: ReplayDetector())
video_mod.register_source("replay_stub", ReplaySource)


def _build_session_cfg(session, broker_port: int) -> dict:
    cfg = {
        "installation": "replay-site",
        "backend": "replay",
        "model_path": "/models/none",
        "input_size": 640,
        "mqtt": {"host": "127.0.0.1", "port": broker_port,
                 "client_id": f"replay-{session['name']}"},
        "video": {"backend": "replay_stub", "fallback": "none",
                  "failure_limit": session.get("failure_limit", 1_000_000)},
        "streams": session["streams"],
    }
    cfg.update(session.get("cfg_extra", {}))
    return cfg


def _extract_results(packets, retained_status):
    assert {conn for conn, _ in packets} == {0}, "service opened more than one session"
    assert retained_status == b"offline"
    results = {}
    for _, raw in packets:
        if packet_type(raw) != 3:
            continue
        topic, payload, qos, retain = parse_publish(raw)
        if "/results/" in topic:
            assert qos == 0 and retain is False
            msg = json.loads(payload)
            assert check_payload(msg) == [], (topic, msg)
            results.setdefault(topic, []).append(msg)
    return results


def run_replay_session(tmp_path, monkeypatch, session):
    global HARNESS
    broker = RecordingBroker().start()
    try:
        active_ids = [s["id"] for s in session["streams"] if s.get("enabled", True)]
        HARNESS = ReplayHarness({sid: session["script"][sid] for sid in active_ids}, session["fps"])
        cfg_path = tmp_path / f"{session['name']}.json"
        cfg_path.write_text(json.dumps(_build_session_cfg(session, broker.port)))
        monkeypatch.setattr(app_mod, "load_backend", lambda name: REPLAY_BACKEND)
        monkeypatch.setattr(app_mod, "time", HARNESS.clock)
        monkeypatch.setattr(app_mod.signal, "signal", lambda *a: None)
        monkeypatch.setattr(app_mod, "RUNNING", True)
        app_mod.main(["--config", str(cfg_path)])
        assert broker.wait_for(lambda p: p and packet_type(p[-1][1]) == 14), "no DISCONNECT"
        packets = broker.snapshot()
        retained_status = broker.retained("replay-site/retail-vision/status")
        reconnects, closes = dict(HARNESS.reconnect_counts), dict(HARNESS.outage_closes)
    finally:
        broker.stop()
    return _extract_results(packets, retained_status), reconnects, closes


def run_replay_session_subprocess(tmp_path, session, *, timeout_s: float = 30.0):
    """Run one legacy replay session in a fresh Python interpreter subprocess."""
    broker = RecordingBroker().start()
    proc = None
    try:
        spec_path = tmp_path / f"{session['name']}_spec.json"
        meta_path = tmp_path / f"{session['name']}_meta.json"
        spec_path.write_text(json.dumps({
            "session": session, "broker_port": broker.port, "meta_path": str(meta_path),
        }))
        proc = subprocess.Popen(
            [sys.executable, str(pathlib.Path(__file__).resolve()), str(spec_path)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        stdout, stderr = proc.communicate(timeout=timeout_s)
        assert proc.returncode == 0, f"child exited {proc.returncode}:\n{stdout}\n{stderr}"
        assert broker.wait_for(lambda p: p and packet_type(p[-1][1]) == 14), "no DISCONNECT"
        packets = broker.snapshot()
        retained_status = broker.retained("replay-site/retail-vision/status")
    except BaseException:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5.0)
        raise
    finally:
        broker.stop()
    meta = json.loads(meta_path.read_text())
    assert meta["pid"] == proc.pid and meta["pid"] != os.getpid()
    return _extract_results(packets, retained_status), meta


def _assert_session_matches(name, session, observed, reconnects, closes):
    expected = session["expected_results"]
    assert sorted(observed) == sorted(expected)
    for topic in sorted(expected):
        assert len(observed[topic]) == len(expected[topic]), topic
        for cycle, (got, want) in enumerate(zip(observed[topic], expected[topic])):
            assert got == want, f"{name}/{session['name']}/{topic}[{cycle}]"
    if "expected_reconnects" in session:
        assert reconnects == session["expected_reconnects"]
        assert closes == session["expected_outage_closes"]


def test_frozen_golden_sha256_integrity():
    assert_regen_forbidden()
    present = sorted(p.name for p in GOLDEN_DIR.glob("*.json"))
    assert present == sorted(FROZEN_GOLDEN_SHA256)
    for name, expected_sha in FROZEN_GOLDEN_SHA256.items():
        actual = hashlib.sha256((GOLDEN_DIR / name).read_bytes()).hexdigest()
        assert actual == expected_sha, f"frozen golden mutated: {name}"


def test_replay_rejects_regen_env(monkeypatch):
    monkeypatch.setenv("RETAIL_GOLDEN_REGEN", "1")
    with pytest.raises(pytest.fail.Exception, match="RETAIL_GOLDEN_REGEN is forbidden"):
        assert_regen_forbidden()


def test_replay_subprocess_timeout_reaps_child(tmp_path, monkeypatch):
    """PR-3a R2 Minor 1: TimeoutExpired must terminate and reap the child process."""
    captured: list[subprocess.Popen] = []
    real_popen = subprocess.Popen

    def spy_popen(*args, **kwargs):
        proc = real_popen([sys.executable, "-c", "import time; time.sleep(10)"],
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        captured.append(proc)
        return proc

    monkeypatch.setattr(subprocess, "Popen", spy_popen)
    sess = REPLAY_DATA["scenarios"]["process_restart_reset"]["sessions"][0]
    with pytest.raises(subprocess.TimeoutExpired):
        run_replay_session_subprocess(tmp_path, sess, timeout_s=0.05)
    assert len(captured) == 1 and captured[0].poll() is not None


def test_all_seven_scenarios_present():
    assert_regen_forbidden()
    assert tuple(sorted(REPLAY_DATA["scenarios"])) == EXPECTED_SCENARIOS


@pytest.mark.parametrize("name", EXPECTED_SCENARIOS)
def test_replay_scenario_baseline(name, tmp_path, monkeypatch):
    assert_regen_forbidden()
    sessions = REPLAY_DATA["scenarios"][name]["sessions"]
    if name == "process_restart_reset":
        pids, runs = [], []
        for idx, session in enumerate(sessions):
            sess_dir = tmp_path / f"{idx}_{session['name']}"
            sess_dir.mkdir()
            observed, meta = run_replay_session_subprocess(sess_dir, session)
            _assert_session_matches(name, session, observed, meta["reconnects"], meta["closes"])
            pids.append(meta["pid"])
            runs.append(observed["replay-site/retail-vision/results/cam-a"])
        assert len(pids) == 2 and pids[0] != pids[1]
        assert runs[0][-1]["zone"]["entry_count"] == 2
        assert runs[1][0]["frame_id"] == 1 and runs[1][0]["zone"]["entry_count"] == 1
        assert runs[1][0]["persons"][0]["track_id"] == 0 and runs[0] == runs[1]
        return
    for idx, session in enumerate(sessions):
        sess_dir = tmp_path / f"{idx}_{session['name']}"
        sess_dir.mkdir()
        observed, reconnects, closes = run_replay_session(sess_dir, monkeypatch, session)
        _assert_session_matches(name, session, observed, reconnects, closes)


def test_replay_scenario_behavioral_invariants():
    assert_regen_forbidden()
    sc = REPLAY_DATA["scenarios"]

    occ = sc["occlusion_reappear"]["sessions"][0]["expected_results"]["replay-site/retail-vision/results/cam-a"]
    assert occ[1]["persons"] == [] and occ[2]["persons"][0]["track_id"] == 0 and occ[-1]["zone"]["entry_count"] == 1

    lc_t = sc["line_cross_confirm"]["sessions"][0]["expected_results"]["replay-site/retail-vision/results/cam-a"]
    lc_f = sc["line_cross_confirm"]["sessions"][1]["expected_results"]["replay-site/retail-vision/results/cam-a"]
    assert all(m["persons"][0]["track_id"] == 0 for m in lc_t + lc_f)
    # f=6 (0.1s on right) uncounted; f=11 (0.2s<0.3s) counted; f=16 (0.1s on left) uncounted; f=21 (0.2s<0.3s) counted
    assert [(m["zone"]["entry_count"], m["zone"]["exit_count"]) for m in lc_t] == [(0, 0), (0, 0), (1, 0), (1, 0), (1, 1)]
    assert [(m["zone"]["entry_count"], m["zone"]["exit_count"]) for m in lc_f] == [(0, 0), (0, 0), (0, 1), (0, 1), (1, 1)]

    dep = sc["departure_metrics"]["sessions"][0]["expected_results"]["replay-site/retail-vision/results/cam-a"][-1]["zone"]
    assert dep["exit_count"] == 1 and dep["avg_dwell_time"] > 0 and dep["avg_engagement_time"] > 0 and dep["avg_velocity"] > 0

    emp = sc["empty_frames"]["sessions"][0]["expected_results"]["replay-site/retail-vision/results/cam-a"]
    assert len(emp) >= 3 and all(m["persons"] == [] and m["zone"]["occupancy_count"] == 0 for m in emp)

    dual = sc["multi_stream_overrides"]["sessions"][0]["expected_results"]
    assert sorted(dual) == ["replay-site/retail-vision/results/cam-a", "replay-site/retail-vision/results/cam-b"]
    assert len(dual["replay-site/retail-vision/results/cam-b"]) > len(dual["replay-site/retail-vision/results/cam-a"])
    assert dual["replay-site/retail-vision/results/cam-b"][0]["frame_width"] == 1920
    sep = sc["multi_stream_overrides"]["sessions"][1]["expected_results"]["replay-site/retail-vision/results/cam-c"]
    assert sep[0]["zone"]["occupancy_count"] == 0 and sep[-1]["zone"]["occupancy_count"] == 1 and sep[-1]["zone"]["exit_count"] == 1

    out = sc["stream_outage_recovery"]["sessions"][0]["expected_results"]["replay-site/retail-vision/results/cam-a"]
    assert out[2]["timestamp"] - out[1]["timestamp"] >= 20_000
    assert out[1]["persons"][0]["track_id"] == 0 and out[2]["persons"][0]["track_id"] == 1 and out[2]["zone"]["entry_count"] == 2

    r1 = sc["process_restart_reset"]["sessions"][0]["expected_results"]["replay-site/retail-vision/results/cam-a"]
    r2 = sc["process_restart_reset"]["sessions"][1]["expected_results"]["replay-site/retail-vision/results/cam-a"]
    assert r1[-1]["zone"]["entry_count"] == 2 and r2[0]["frame_id"] == 1 and r2[0]["persons"][0]["track_id"] == 0 and r1 == r2


def _run_subprocess_entry(spec_file: str) -> None:
    global HARNESS
    spec = json.loads(pathlib.Path(spec_file).read_text())
    session = spec["session"]
    active_ids = [s["id"] for s in session["streams"] if s.get("enabled", True)]
    HARNESS = ReplayHarness({sid: session["script"][sid] for sid in active_ids}, session["fps"])
    cfg_path = pathlib.Path(spec_file).with_name(f"{session['name']}_cfg.json")
    cfg_path.write_text(json.dumps(_build_session_cfg(session, int(spec["broker_port"]))))
    app_mod.load_backend = lambda name: REPLAY_BACKEND
    app_mod.time = HARNESS.clock
    app_mod.signal.signal = lambda *a: None
    app_mod.RUNNING = True
    app_mod.main(["--config", str(cfg_path)])
    pathlib.Path(spec["meta_path"]).write_text(json.dumps({
        "pid": os.getpid(),
        "reconnects": dict(HARNESS.reconnect_counts),
        "closes": dict(HARNESS.outage_closes),
    }))


if __name__ == "__main__":
    _run_subprocess_entry(sys.argv[1])
