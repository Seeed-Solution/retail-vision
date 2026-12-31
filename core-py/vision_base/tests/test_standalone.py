"""vb-runtime --standalone --output jsonl tests (spec BASE-1 §8 M1.18).

Runs the real binary via VB_RUNTIME_BIN against the synthetic backend
fixture; every stdout line must be valid JSON passing the matching
contracts/vb-{event,frame,status}.schema.json.
"""
from __future__ import annotations

import json
import os
import pathlib
import signal
import subprocess
import sys
import time

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import jsonschema  # noqa: E402

BIN = os.environ.get("VB_RUNTIME_BIN")
ROOT = pathlib.Path(__file__).resolve().parents[3]
FIXTURE = ROOT / "contracts" / "fixtures" / "vb" / "standalone_synthetic.json"
SCHEMAS = {
    "vb.event/1": json.loads((ROOT / "contracts" / "vb-event.schema.json").read_text()),
    "vb.frame/1": json.loads((ROOT / "contracts" / "vb-frame.schema.json").read_text()),
    "vb.status/1": json.loads((ROOT / "contracts" / "vb-status.schema.json").read_text()),
}
STREAMS = {"cam-a", "cam-b"}

pytestmark = [
    pytest.mark.native,
    # Depth guard only: CI sets VB_RUNTIME_BIN to the freshly built binary so
    # these tests really execute. Without it there is no binary to drive, and
    # skipping beats a TypeError from a None executable path.
    pytest.mark.skipif(not BIN, reason="VB_RUNTIME_BIN is not set"),
]


def run_standalone(tmp_path, *extra, seconds=4.0, config=FIXTURE):
    proc = subprocess.Popen(
        [BIN, "--standalone", "--config", str(config), "--output", "jsonl", *extra],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    time.sleep(seconds)
    proc.send_signal(signal.SIGTERM)
    out, err = proc.communicate(timeout=10.0)
    return proc.returncode, out.decode(), err.decode()


def parse_all(out):
    lines = [l for l in out.splitlines() if l.strip()]
    objs = [json.loads(l) for l in lines]  # raises on any non-JSON line
    for o in objs:
        jsonschema.validate(o, SCHEMAS[o["schema"]])
    return objs


def test_standalone_jsonl_sigterm_exit0_and_schemas():
    rc, out, err = run_standalone(None)
    assert rc == 0, err
    objs = parse_all(out)
    events = [o for o in objs if o["schema"] == "vb.event/1"]
    assert any(o["type"] == "zone_enter" for o in events)
    assert {o["stream_id"] for o in events} <= STREAMS
    assert {o["stream_id"] for o in events} == STREAMS
    # last line: online:false status
    assert objs[-1]["schema"] == "vb.status/1" and objs[-1]["online"] is False
    # stdout only carries the JSON lines (logs go to stderr)
    assert objs


def test_standalone_frame_every_counts():
    rc, out, err = run_standalone(None, "--frame-every", "5")
    assert rc == 0, err
    objs = parse_all(out)
    per = {}
    for o in objs:
        if o["schema"] == "vb.frame/1":
            per.setdefault(o["stream_id"], 0)
            per[o["stream_id"]] += 1
    assert set(per) == STREAMS
    for n in per.values():
        assert 8 <= n <= 16, per


def test_standalone_float_rule_matches_python(tmp_path):
    """inference_ms is not normalised, so it exercises the rounding rule
    outside [0, 1): C++ output must equal Python apps._num6 of the same
    float32 value (§6.10.2)."""
    import struct
    from vision_base.apps import _num6
    infer = 12.3456789
    cfg = json.loads(FIXTURE.read_text())
    cfg["backend"]["infer_ms"] = infer
    p = tmp_path / "cfg.json"
    p.write_text(json.dumps(cfg))
    rc, out, err = run_standalone(tmp_path, "--frame-every", "1", config=p)
    assert rc == 0, err
    got = {o["inference_ms"] for o in parse_all(out) if o["schema"] == "vb.frame/1"}
    f32 = struct.unpack("f", struct.pack("f", infer))[0]
    assert got == {_num6(f32)}, (got, _num6(f32))
    assert _num6(f32) != float("%.6g" % f32)  # the old rule would fail here


def test_standalone_no_frames_by_default():
    rc, out, err = run_standalone(None, "--frame-every", "0")
    assert rc == 0, err
    objs = parse_all(out)
    assert not [o for o in objs if o["schema"] == "vb.frame/1"]


def test_standalone_mutex_with_listen(tmp_path):
    proc = subprocess.run(
        [BIN, "--standalone", "--listen", str(tmp_path / "x.sock"),
         "--config", str(FIXTURE), "--output", "jsonl"],
        capture_output=True, timeout=10.0)
    assert proc.returncode == 2


def test_standalone_empty_streams(tmp_path):
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps(
        {"schema": "vb.config/1", "backend": {"name": "synthetic"}, "streams": []}))
    proc = subprocess.run(
        [BIN, "--standalone", "--config", str(cfg), "--output", "jsonl"],
        capture_output=True, timeout=10.0)
    assert proc.returncode == 1


def test_standalone_dev_rejected():
    """§6.12: --dev exists to hand VBT1 raw tensors to Python. standalone has no
    tensor output, so the combination is refused at startup instead of silently
    dropping the VBT1 records the operator expects."""
    proc = subprocess.run(
        [BIN, "--standalone", "--config", str(FIXTURE), "--output", "jsonl", "--dev"],
        capture_output=True, timeout=10.0)
    assert proc.returncode == 2
    assert "--dev" in proc.stderr.decode()


def test_standalone_records_never_interleave():
    """§6.10.1: the status timer and the Writer thread share stdout, so every
    line must be exactly one JSON document (a record split into body + newline
    interleaves into "JSON_A JSON_B\\n\\n")."""
    rc, out, err = run_standalone(None, "--frame-every", "1", "--status-every", "1",
                                  seconds=5.0)
    assert rc == 0, err
    objs = parse_all(out)  # raises on any line that is not one JSON document
    assert [o for o in objs if o["schema"] == "vb.status/1"]
    assert [o for o in objs if o["schema"] == "vb.frame/1"]
    assert not [l for l in out.splitlines() if not l.strip()]


@pytest.mark.parametrize("backend_name,section,key,value,expected", [
    ("hailo", "backend", "align", "top_left",
     "backend.align: 'top_left' is not supported by backend 'hailo' (only 'center')"),
    ("cvi", "backend", "align", "center",
     "backend.align: 'center' is not supported by backend 'cvi' (only 'top_left')"),
    ("synthetic", "backend", "nms_threshold", 0.5,
     "backend.nms_threshold: 0.5 is not supported by this vb-runtime (only 0.45)"),
    ("synthetic", "native", "jpeg_quality", 90,
     "native.jpeg_quality: 90 is not supported by this vb-runtime (only 85)"),
])
def test_standalone_rejects_unsupported_value_at_startup(tmp_path, backend_name,
                                                         section, key, value, expected):
    """Standalone mode does not go through vision_base.config.load, so the
    native config path must refuse these values itself (same message)."""
    cfg = json.loads(FIXTURE.read_text())
    cfg["backend"]["name"] = backend_name
    cfg.setdefault(section, {})[key] = value
    p = tmp_path / "cfg.json"
    p.write_text(json.dumps(cfg))
    proc = subprocess.run(
        [BIN, "--standalone", "--config", str(p), "--output", "jsonl"],
        capture_output=True, timeout=10.0)
    assert proc.returncode != 0
    assert expected in proc.stderr.decode()
    assert proc.stdout == b""


@pytest.mark.parametrize("align", ["center", "top_left"])
def test_standalone_accepts_supported_defaults(tmp_path, align):
    cfg = json.loads(FIXTURE.read_text())
    cfg["backend"].update({"align": align, "nms_threshold": 0.45})
    cfg.setdefault("native", {})["jpeg_quality"] = 85
    p = tmp_path / "cfg.json"
    p.write_text(json.dumps(cfg))
    rc, out, err = run_standalone(tmp_path, seconds=2.0, config=p)
    assert rc == 0, err
    assert parse_all(out)


def test_standalone_rejects_unknown_decoder_key_and_explicit_null(tmp_path):
    """B1 + m1: native standalone entry must fail closed on unknown decoder
    keys (e.g. class_groups) and explicit null / float jpeg_quality."""
    cases = [
        ({"backend": {"decoder": {"type": "yolox", "class_groups": [[2, 5, 7]]}}},
         "backend.decoder.class_groups: unknown decoder key"),
        ({"backend": {"align": None}},
         "backend.align: must be 'center' or 'top_left'"),
        ({"backend": {"nms_threshold": None}},
         "backend.nms_threshold: must be a number"),
        ({"native": {"jpeg_quality": None}},
         "native.jpeg_quality: must be an integer"),
        ({"native": {"jpeg_quality": 85.0}},
         "native.jpeg_quality: must be an integer"),
    ]
    for idx, (patch, needle) in enumerate(cases):
        cfg = json.loads(FIXTURE.read_text())
        for sec, kv in patch.items():
            cfg.setdefault(sec, {}).update(kv)
        p = tmp_path / f"bad-{idx}.json"
        p.write_text(json.dumps(cfg))
        proc = subprocess.run(
            [BIN, "--standalone", "--config", str(p), "--output", "jsonl"],
            capture_output=True, timeout=10.0)
        assert proc.returncode != 0
        assert needle in proc.stderr.decode(), proc.stderr.decode()
        assert proc.stdout == b""


def test_synthetic_align_top_left_vs_center_geometry(tmp_path):
    """M2: non-square 640x360 -> 640x640 must propagate align through
    SyntheticContext, emitting pad_y=0 (top_left) vs pad_y=140 (center) on
    VBR1 frames and exact inverse-mapped boxes on standalone vb.frame/1."""
    import threading
    from vision_base.runtime_client import RuntimeClient

    for align, want_pad_y, want_y0, want_y1 in (
        ("center", 140.0, 0.322222, 0.677778),
        ("top_left", 0.0, 0.711111, 1.0),
    ):
        # 1) IPC VBR1 wire geom check
        rt_cfg = {
            "backend": {"name": "synthetic", "boxes": 1, "model_w": 640, "model_h": 640,
                        "align": align, "infer_ms": 0},
        }
        p_rt = tmp_path / f"ipc-{align}.json"
        p_rt.write_text(json.dumps(rt_cfg))
        got_frames = []
        ev = threading.Event()

        def on_frame(idx, res):
            got_frames.append(res)
            ev.set()

        client = RuntimeClient(
            [BIN, "--ipc-fd", "{fd}"], str(p_rt),
            on_frame=on_frame, on_event=lambda *a: None,
            on_stats=lambda *a: None, on_state=lambda *a: None, on_exit=lambda *a: None,
        )
        try:
            client.start()
            client.request(
                "add", 5.0,
                stream={"index": 0, "id": "cam-0", "url": "synthetic://?w=640&h=360&fps=30&boxes=1",
                        "transport": "tcp", "options": {}},
                analyzers=[],
            )
            assert ev.wait(timeout=5.0), f"no frame for align={align}"
            geom = got_frames[0].geom
            assert geom.align == align
            assert geom.pad_y == pytest.approx(want_pad_y, abs=1e-5)
            assert geom.src_w == 640 and geom.src_h == 360
        finally:
            client.stop()

        # 2) Standalone vb.frame/1 inverse-mapped box check at seq=0 (cy=0.5, h=0.2)
        cfg = json.loads(FIXTURE.read_text())
        cfg["backend"].update({"align": align, "boxes": 1, "model_w": 640, "model_h": 640})
        cfg["streams"] = [{
            "stream_id": "cam-a",
            "url": "synthetic://?w=640&h=360&fps=30&boxes=1",
            "transport": "tcp",
            "options": {},
        }]
        p_st = tmp_path / f"st-{align}.json"
        p_st.write_text(json.dumps(cfg))
        rc, out, err = run_standalone(tmp_path, "--frame-every", "1", seconds=1.2, config=p_st)
        assert rc == 0, err
        frames = [o for o in parse_all(out) if o["schema"] == "vb.frame/1" and o["seq"] == 0]
        assert frames, f"missing seq=0 frame for align={align}"
        box = frames[0]["detections"][0]["box"]
        assert box[1] == pytest.approx(want_y0, abs=1e-5), (align, box)
        assert box[3] == pytest.approx(want_y1, abs=1e-5), (align, box)


_ALL_ZONE_ANALYZER = [{
    "name": "zone",
    "config": {"zones": [{"id": "all", "polygon": [[0, 0], [1, 0], [1, 1], [0, 1]]}]},
}]


def test_standalone_delayed_open_and_roi_handshake_succeeds(tmp_path):
    """M1: two valid phases (open_delay + ROI first-frame read_delay) whose
    combined duration (11.2s) genuinely exceeds the former outer budget
    max(10, T+5)=11.0s while each phase stays below open_timeout_s=6.0s must
    complete cleanly and appear in status_json, frames, and events."""
    cfg = json.loads(FIXTURE.read_text())
    cfg["runtime"] = {"open_timeout_s": 6.0}
    cfg["streams"] = [{
        "stream_id": "slow-cam",
        "url": "synthetic://?w=640&h=640&fps=20&boxes=1&open_delay_ms=5600&read_delay_ms=5600",
        "transport": "tcp",
        "options": {"roi_crop": [0.1, 0.1, 0.9, 0.9], "analyzers": _ALL_ZONE_ANALYZER},
    }]
    p = tmp_path / "slow.json"
    p.write_text(json.dumps(cfg))
    proc = subprocess.Popen(
        [BIN, "--standalone", "--config", str(p), "--output", "jsonl",
         "--frame-every", "1", "--status-every", "1"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    time.sleep(13.0)
    proc.send_signal(signal.SIGTERM)
    out, err = proc.communicate(timeout=10.0)
    assert proc.returncode == 0, err.decode()
    objs = parse_all(out.decode())
    frames = [o for o in objs if o["schema"] == "vb.frame/1"]
    events = [o for o in objs if o["schema"] == "vb.event/1"]
    statuses = [o for o in objs if o["schema"] == "vb.status/1"]
    assert frames and {f["stream_id"] for f in frames} == {"slow-cam"}
    assert events and {e["stream_id"] for e in events} == {"slow-cam"}
    assert any(e["type"] == "zone_enter" for e in events)
    assert statuses and {s["stream_id"] for s in statuses[-1]["streams"]} == {"slow-cam"}


def test_standalone_first_stream_open_timeout_second_succeeds_with_events(tmp_path):
    """M1 (R3 regression): open() returning true after open_timeout_s (700ms >
    400ms) must be closed and rejected with 'open timeout' rather than
    registering; stream 2 must still open and emit frames, events, and status."""
    cfg = json.loads(FIXTURE.read_text())
    cfg["runtime"] = {"open_timeout_s": 0.4}
    cfg["streams"] = [
        {"stream_id": "slow-open-cam",
         "url": "synthetic://?w=640&h=640&fps=20&boxes=1&open_delay_ms=700",
         "transport": "tcp",
         "options": {"analyzers": _ALL_ZONE_ANALYZER}},
        {"stream_id": "good-cam",
         "url": "synthetic://?w=640&h=640&fps=20&boxes=1",
         "transport": "tcp",
         "options": {"analyzers": _ALL_ZONE_ANALYZER}},
    ]
    p = tmp_path / "open-timeout-mixed.json"
    p.write_text(json.dumps(cfg))
    rc, out, err = run_standalone(tmp_path, "--frame-every", "1", "--status-every", "1",
                                  seconds=2.5, config=p)
    assert rc == 0, err
    assert "slow-open-cam failed: open timeout" in err, err
    objs = parse_all(out)
    frames = [o for o in objs if o["schema"] == "vb.frame/1"]
    events = [o for o in objs if o["schema"] == "vb.event/1"]
    statuses = [o for o in objs if o["schema"] == "vb.status/1"]
    assert frames and {f["stream_id"] for f in frames} == {"good-cam"}
    assert events and {e["stream_id"] for e in events} == {"good-cam"}
    assert any(e["type"] == "zone_enter" for e in events)
    assert statuses and {s["stream_id"] for s in statuses[-1]["streams"]} == {"good-cam"}


def test_standalone_first_stream_slow_timeout_second_succeeds_no_ghost(tmp_path):
    """M1: when stream 0 genuinely times out during ROI handshake (read_delay >
    open_timeout_s) and stream 1 succeeds, status_json and emitted frames/events
    must contain only stream 1 with zero ghost stream."""
    cfg = json.loads(FIXTURE.read_text())
    cfg["runtime"] = {"open_timeout_s": 0.4}
    cfg["streams"] = [
        {"stream_id": "bad-cam",
         "url": "synthetic://?w=640&h=640&fps=20&boxes=1&open_delay_ms=100&read_delay_ms=700",
         "transport": "tcp",
         "options": {"roi_crop": [0.1, 0.1, 0.9, 0.9], "analyzers": _ALL_ZONE_ANALYZER}},
        {"stream_id": "good-cam",
         "url": "synthetic://?w=640&h=640&fps=20&boxes=1",
         "transport": "tcp",
         "options": {"analyzers": _ALL_ZONE_ANALYZER}},
    ]
    p = tmp_path / "mixed.json"
    p.write_text(json.dumps(cfg))
    rc, out, err = run_standalone(tmp_path, "--frame-every", "1", "--status-every", "1",
                                  seconds=2.5, config=p)
    assert rc == 0, err
    assert "bad-cam failed: roi handshake timeout" in err, err
    objs = parse_all(out)
    frames = [o for o in objs if o["schema"] == "vb.frame/1"]
    events = [o for o in objs if o["schema"] == "vb.event/1"]
    statuses = [o for o in objs if o["schema"] == "vb.status/1"]
    assert frames and {f["stream_id"] for f in frames} == {"good-cam"}
    assert events and {e["stream_id"] for e in events} == {"good-cam"}
    assert any(e["type"] == "zone_enter" for e in events)
    assert statuses and {s["stream_id"] for s in statuses[-1]["streams"]} == {"good-cam"}


@pytest.mark.parametrize("phase,url,opts", [
    ("open", "synthetic://?w=640&h=640&fps=10&boxes=1&open_delay_ms=3000", {}),
    ("roi_read", "synthetic://?w=640&h=640&fps=10&boxes=1&open_delay_ms=0&read_delay_ms=3000",
     {"roi_crop": [0.1, 0.1, 0.9, 0.9]}),
])
def test_standalone_sigterm_interrupts_in_flight_add_immediately(tmp_path, phase, url, opts):
    """M1: SIGTERM while blocked in either open() or ROI read() (3000ms delay)
    must wake and cancel the in-flight source immediately (<1.0s after SIGTERM)
    with zero leaked frames/events."""
    cfg = json.loads(FIXTURE.read_text())
    cfg["runtime"] = {"open_timeout_s": 5.0}
    cfg["streams"] = [{"stream_id": f"hung-{phase}", "url": url, "transport": "tcp", "options": opts}]
    p = tmp_path / f"sigterm-{phase}.json"
    p.write_text(json.dumps(cfg))
    proc = subprocess.Popen(
        [BIN, "--standalone", "--config", str(p), "--output", "jsonl", "--frame-every", "1"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    time.sleep(0.3)
    assert proc.poll() is None, "process exited before entering blocking phase"
    t0 = time.monotonic()
    proc.send_signal(signal.SIGTERM)
    out, err = proc.communicate(timeout=5.0)
    elapsed = time.monotonic() - t0
    assert proc.returncode == 0, err.decode()
    assert elapsed < 1.0, f"{phase}: SIGTERM took {elapsed:.2f}s (did not interrupt 3000ms sleep)"
    objs = parse_all(out.decode())
    assert [o for o in objs if o["schema"] in ("vb.frame/1", "vb.event/1")] == []
