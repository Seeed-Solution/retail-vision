"""RetailApp unit, lifecycle, drop-frame, geometry, and spawn dual-path replay
tests against the frozen PR-3a goldens (W1-3 / PR-3b; zero relaxation)."""
from __future__ import annotations
import json, math, pathlib, socket, struct, sys, time, urllib.request
from collections import deque
import pytest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2] / "contracts"))

from replay_harness import expand_legacy_script  # noqa: E402
from retail_recording_broker import RecordingBroker, packet_type  # noqa: E402
from test_replay_baseline import EXPECTED_SCENARIOS, REPLAY_DATA  # noqa: E402
from test_wire_golden import (FPS as WIRE_FPS, SCENARIOS as WIRE_SCENARIOS,  # noqa: E402
                              frames_for as wire_frames_for, parse_publish)
from validate_payload import check as check_payload  # noqa: E402

from retail_core.payload import build_vision_payload  # noqa: E402
from retail_core.publisher import PublishCycle  # noqa: E402
from retail_core.tracker import DetectionBox, PersonTracker, TrackerConfig  # noqa: E402
from retail_core.vb_app import RetailApp  # noqa: E402
from retail_core.zone_metrics import ZoneMetrics  # noqa: E402
from vision_base.config import load  # noqa: E402
from vision_base.health import _merge_app  # noqa: E402
from vision_base.hooks import StreamContext  # noqa: E402
from vision_base.letterbox import fit  # noqa: E402
from vision_base.shard import Shard  # noqa: E402
from vision_base.supervisor import Supervisor, validate_app_health  # noqa: E402
from vision_base.types import Detection, Event, FrameResult, StreamSpec  # noqa: E402

GOLDEN_DIR = HERE / "fixtures" / "golden"
HARNESS_SCRIPT = str(HERE / "replay_harness.py")
ALLOWLIST_FIELDS = frozenset({"source_backend"})


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _wait_until(pred, timeout_s: float = 15.0, msg: str = "") -> None:
    dl = time.monotonic() + timeout_s
    while time.monotonic() < dl:
        if pred():
            return
        time.sleep(0.02)
    raise AssertionError(f"timed out after {timeout_s}s: {msg}")


class _FixedClockApp(RetailApp):
    def __init__(self):
        super().__init__()
        self.now_mono, self.wall_ms = 1000.0, 1_760_001_000_000
    def _mono_now(self, ctx, res) -> float: return self.now_mono
    def _wall_ms(self, ctx, res) -> int: return self.wall_ms


def _make_frame(sid: str, seq: int, dets: list[Detection], *,
                src_w: int = 1280, src_h: int = 720, inf_ms: float = 10.0) -> FrameResult:
    return FrameResult(sid, seq, 1_760_001_000_000.0 + seq * 100.0,
                       fit(src_w, src_h, 640, 640, "center"), dets, inf_ms, 0.2)


def _strip_allowlist(msg: dict) -> dict:
    return {k: v for k, v in msg.items() if k not in ALLOWLIST_FIELDS}


def _f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def _build_replay_sup(tmp_path, monkeypatch, *, installation: str,
                      cfg_extra: dict, streams: list[dict], stream_frames: dict,
                      workers: int = 2, decode_path: str = "vb_replay_dec",
                      set_app_source_backend: bool = True, crash_marker: str = "",
                      delay_stats_s: float = 0.0, post_stats_gate: str = "",
                      pause_dir: str = "", status_interval_s: float = 0.5,
                      heartbeat_timeout_s: float = 5.0):
    broker = RecordingBroker().start()
    ack_dir = tmp_path / "acks"
    ack_dir.mkdir()
    clocks_path, spec_path = tmp_path / "clocks.json", tmp_path / "runtime_spec.json"
    clocks_path.write_text(json.dumps({sid: s["clocks"] for sid, s in stream_frames.items()}))
    spec_path.write_text(json.dumps({
        "ack_dir": str(ack_dir), "decode_path": decode_path, "backend": "rknn",
        "crash_marker": crash_marker, "delay_stats_s": delay_stats_s,
        "post_stats_gate": post_stats_gate, "pause_dir": pause_dir, "streams": stream_frames,
    }))
    monkeypatch.setenv("VB_REPLAY_SPEC", str(spec_path))

    app_opts = {"replay_clock_file": str(clocks_path), "replay_ack_dir": str(ack_dir)}
    if set_app_source_backend:
        app_opts["source_backend"] = decode_path
    if pause_dir:
        app_opts["pause_cam_a_on_seq1_dir"] = pause_dir
    for k in ("publish_hz", "frame_width", "frame_height", "window_duration",
              "tracker", "count_zone", "entry_line", "input_size"):
        if k in cfg_extra:
            app_opts[k] = cfg_extra[k]

    vb_streams = [
        {"stream_id": s["id"], "url": s["rtsp_url"],
         "options": {k: s[k] for k in ("publish_hz", "frame_width", "frame_height") if k in s}}
        for s in streams if s.get("enabled", True)
    ]
    pub_root, ctl_root = f"{installation}/retail-vision", f"{installation}/retail-vision/vb/replay-dev"
    cfg_path = tmp_path / "vb_cfg.json"
    cfg_path.write_text(json.dumps({
        "schema": "vb.config/1", "device_id": "replay-dev",
        "backend": {"name": "fake", "model_path": "/tmp/fake.onnx", "input_size": [640, 640], "align": "center"},
        "runtime": {"workers": workers, "max_streams_per_worker": 1 if workers > 1 else 0,
                    "restart_backoff_s": 0.3, "open_timeout_s": 5.0},
        "native": {"binary": sys.executable, "hello_timeout_s": 10.0},
        "state_dir": str(tmp_path / "state"), "tracker": {"enabled": False},
        "mqtt": {"host": "127.0.0.1", "port": broker.port, "topic_root": ctl_root,
                 "publish_topic_root": pub_root, "keepalive_s": 5,
                 "status_interval_s": status_interval_s, "control_enabled": False,
                 "legacy_status": {"topic": f"{pub_root}/status"}},
        "health": {"host": "127.0.0.1", "port": _free_port()},
        "app": {"name": "retail", "module": "replay_harness:ReplayRetailApp", "options": app_opts},
        "streams": vb_streams,
    }))
    sup = Supervisor(load(str(cfg_path)),
                     runtime_argv=[sys.executable, HARNESS_SCRIPT, "--ipc-fd", "{fd}"],
                     heartbeat_timeout_s=heartbeat_timeout_s)
    return sup, broker, pub_root, ctl_root


def _collect_results(broker: RecordingBroker) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for _, raw in broker.snapshot():
        if packet_type(raw) != 3:
            continue
        topic, payload, qos, retain = parse_publish(raw)
        if "/results/" in topic:
            assert qos == 0 and retain is False
            out.setdefault(topic, []).append(json.loads(payload))
    return out


def test_retail_app_contract_filtering_and_departure_three_averages():
    app = _FixedClockApp()
    app.configure({"publish_hz": 0.5, "frame_width": 1280, "frame_height": 720}, "dev1")
    spec = StreamSpec("cam-a", "rtsp://127.0.0.1/cam-a")
    assert app.analyzers(spec) == [] and app.plugins() == [] and app.wants_frames
    ctx = StreamContext(0, spec, None)
    ctx.backend_name = "rknn"
    assert app.on_event(ctx, Event("cam-a", 1, 0.0, "a", "t", 0, {})) == []

    frames, clocks = expand_legacy_script([
        {"interp": 6, "start": [0.30, 0.50, 0.14, 0.50, 0.90], "end": [0.50, 0.50, 0.14, 0.50, 0.90]},
        {"repeat": 36, "boxes": [[0.50, 0.50, 0.14, 0.50, 0.90]]},
        {"interp": 5, "start": [0.42, 0.50, 0.14, 0.50, 0.90], "end": [0.06, 0.50, 0.14, 0.50, 0.90]},
        {"repeat": 35, "boxes": []},
    ], 10.0)
    published = []
    for seq, ((boxes, inf_ms), (mono, wall)) in enumerate(zip(frames, clocks), 1):
        app.now_mono, app.wall_ms = mono, wall
        dets = [Detection(*b, 0, 0) for b in boxes] + [Detection(0.85, 0.5, 0.1, 0.2, 0.99, 2, 0)]
        published.extend(app.on_frame(ctx, _make_frame("cam-a", seq, dets, inf_ms=inf_ms)))

    assert len(published) >= 4 and published[0].payload["source_backend"] == "rknn"
    assert published[0].topic_suffix == "results/cam-a"
    assert all(check_payload(o.payload) == [] for o in published)
    fz = published[-1].payload["zone"]
    assert fz["exit_count"] == 1 and fz["avg_dwell_time"] > 0.0
    assert fz["avg_engagement_time"] > 0.0 and fz["avg_velocity"] > 0.0


def test_source_backend_five_level_fallback_and_out_of_order_stats():
    app = _FixedClockApp()
    app.configure({"publish_hz": 10.0}, "dev1")
    ctx_a = StreamContext(0, StreamSpec("cam-a", "rtsp://x/a", options={}), None)
    ctx_b = StreamContext(1, StreamSpec("cam-b", "rtsp://x/b", options={}), None)
    assert app.on_frame(ctx_a, _make_frame("cam-a", 1, []))[0].payload["source_backend"] == "pending"
    ctx_a.backend_name = "trt"
    app.now_mono += 1.0
    assert app.on_frame(ctx_a, _make_frame("cam-a", 2, []))[0].payload["source_backend"] == "trt"
    app.options["source_backend"] = "app_fallback"
    app.now_mono += 1.0
    assert app.on_frame(ctx_a, _make_frame("cam-a", 3, []))[0].payload["source_backend"] == "app_fallback"
    ctx_a.spec.options["source_backend"] = "stream_fallback"
    app.now_mono += 1.0
    assert app.on_frame(ctx_a, _make_frame("cam-a", 4, []))[0].payload["source_backend"] == "stream_fallback"

    shard = Shard(0, app, type("P", (), {"submit": lambda *a: None})(),
                  runtime_argv=[sys.executable, HARNESS_SCRIPT, "--ipc-fd", "{fd}"],
                  runtime_cfg={}, state_dir="/tmp")
    shard.contexts = {0: ctx_a, 1: ctx_b}
    shard._on_stats({"streams": [{"stream_index": 1, "decode": "mpp_b"},
                                 {"stream_index": 0, "decode": "mpp_a"}]})
    app.now_mono += 1.0
    assert app.on_frame(ctx_a, _make_frame("cam-a", 5, []))[0].payload["source_backend"] == "mpp_a"
    assert app.on_frame(ctx_b, _make_frame("cam-b", 1, []))[0].payload["source_backend"] == "mpp_b"


def test_1920x1082_non_integer_geom_and_lazy_init_lifecycle():
    app = _FixedClockApp()
    app.configure({"publish_hz": 10.0, "frame_width": 1920, "frame_height": 1082}, "dev1")
    ctx_a, ctx_b = (StreamContext(0, StreamSpec("cam-a", "rtsp://x/a"), None),
                    StreamContext(1, StreamSpec("cam-b", "rtsp://x/b"), None))
    det = [Detection(0.5, 0.5, 0.2, 0.3, 0.9, 0, 0)]
    out_a = app.on_frame(ctx_a, _make_frame("cam-a", 1, det, src_w=1920, src_h=1082))[0]
    p = out_a.payload["persons"][0]
    assert (p["cx_pct"], p["cy_pct"]) == (50.0, 50.2)
    assert p["bbox"] == {"x": 0.4, "y": 0.2357, "w": 0.2, "h": 0.5323}
    assert check_payload(out_a.payload) == []

    app.on_stream_added(ctx_b)
    app.on_frame(ctx_b, _make_frame("cam-b", 1, det, src_w=1920, src_h=1082))
    h = app.health()
    assert validate_app_health(h) == h and h["streams"] == 2 and h["entries"] == 2
    assert _merge_app([h, {"streams": 1, "entries": 3, "exits": 1, "occupancy": 1}]) == {
        "streams": 3, "entries": 5, "exits": 1, "occupancy": 3}

    app.on_stream_removed(ctx_a)
    assert ctx_a.state == {} and app.health()["streams"] == 1
    out_a2 = app.on_frame(StreamContext(2, StreamSpec("cam-a", "rtsp://x/a"), None),
                          _make_frame("cam-a", 1, det, src_w=1920, src_h=1082))[0]
    assert out_a2.payload["frame_id"] == 1 and out_a2.payload["persons"][0]["track_id"] == 0
    assert ctx_b.state["retail"]["tracker"].entry_count == 1


def test_drop_frame_counterexample_and_live_dual_output_healthz_vb_status(tmp_path, monkeypatch):
    """§1.3 four drop cases + live Supervisor verifying HTTP /healthz AND
    broker vb.status/1 both report hook_frames_dropped == 2 (cam-a) / 0 (cam-b)."""
    def _run_seq(samples: list[tuple[float, float]]) -> int:
        app = _FixedClockApp()
        app.configure({"publish_hz": 1.0,
                       "entry_line": {"a": [0.5, 0.0], "b": [0.5, 1.0], "ab_in": True}}, "dev1")
        ctx = StreamContext(0, StreamSpec("cam-a", "rtsp://x/a"), None)
        for seq, (t_s, x) in enumerate(samples, 1):
            app.now_mono = 1000.0 + t_s
            app.on_frame(ctx, _make_frame("cam-a", seq, [Detection(x, 0.5, 0.14, 0.5, 0.9, 0, 0)]))
        return ctx.state["retail"]["tracker"].entry_count

    base = [(0.0, 0.45), (0.10, 0.55), (0.20, 0.55), (0.31, 0.55), (0.40, 0.45)]
    assert _run_seq(base) == 1 and _run_seq([s for s in base if s[0] != 0.10]) == 0
    assert _run_seq([s for s in base if s[0] != 0.20]) == 1 and _run_seq([(0.0, 0.45), (0.40, 0.45)]) == 0

    pause_dir = tmp_path / "pause"
    pause_dir.mkdir()
    fa, ca = expand_legacy_script([{"repeat": 4, "boxes": []}], 10.0)
    fb, cb = expand_legacy_script([{"repeat": 1, "boxes": []}], 10.0)
    sup, broker, _, ctl_root = _build_replay_sup(
        tmp_path, monkeypatch, installation="drop-site", cfg_extra={"publish_hz": 1.0},
        streams=[{"id": "cam-a", "rtsp_url": "rtsp://x/a"}, {"id": "cam-b", "rtsp_url": "rtsp://x/b"}],
        stream_frames={"cam-a": {"frame_width": 1280, "frame_height": 720, "frames": fa, "clocks": ca},
                       "cam-b": {"frame_width": 1280, "frame_height": 720, "frames": fb, "clocks": cb}},
        workers=1, pause_dir=str(pause_dir), status_interval_s=0.3,
    )
    want_drops = {"cam-a": 2, "cam-b": 0}
    try:
        sup.start()
        _wait_until(lambda: {s["stream_id"]: s.get("hook_frames_dropped")
                             for s in sup.healthz_snapshot()["streams"]} == want_drops, timeout_s=10.0)
        (pause_dir / "release").write_text("go")
        _wait_until(lambda: (broker.retained(f"{ctl_root}/status") is not None
                             and {s["stream_id"]: s.get("hook_frames_dropped")
                                  for s in json.loads(broker.retained(f"{ctl_root}/status"))["streams"]} == want_drops),
                    timeout_s=10.0)
        with urllib.request.urlopen(f"http://127.0.0.1:{sup.health_port}/healthz", timeout=2.0) as r:
            hz = json.loads(r.read().decode())
        assert {s["stream_id"]: s["hook_frames_dropped"] for s in hz["streams"]} == want_drops
        vb_st = json.loads(broker.retained(f"{ctl_root}/status"))
        assert {s["stream_id"]: s["hook_frames_dropped"] for s in vb_st["streams"]} == want_drops
    finally:
        (pause_dir / "release").write_text("go")
        sup.stop()
        broker.stop()


@pytest.mark.parametrize("name", EXPECTED_SCENARIOS)
def test_spawn_replay_matches_all_seven_frozen_scenarios(name, tmp_path, monkeypatch):
    """Real Supervisor + Shard + ReplayRetailApp matches all 7 frozen scenarios strictly."""
    for idx, sess in enumerate(REPLAY_DATA["scenarios"][name]["sessions"]):
        sdir = tmp_path / f"{idx}_{sess['name']}"
        sdir.mkdir()
        cfg_extra = sess.get("cfg_extra", {})
        active = [s for s in sess["streams"] if s.get("enabled", True)]
        stream_frames = {}
        for s in active:
            frames, clocks = expand_legacy_script(
                sess["script"][s["id"]], sess["fps"],
                float(s.get("reconnect_delay_ms", 1000)) / 1000.0)
            stream_frames[s["id"]] = {
                "frame_width": int(s.get("frame_width", cfg_extra.get("frame_width", 1280))),
                "frame_height": int(s.get("frame_height", cfg_extra.get("frame_height", 720))),
                "frames": frames, "clocks": clocks,
            }
        expected = sess["expected_results"]
        sup, broker, pub_root, _ = _build_replay_sup(
            sdir, monkeypatch, installation="replay-site", cfg_extra=cfg_extra,
            streams=sess["streams"], stream_frames=stream_frames,
            workers=2 if len(active) > 1 else 1,
        )
        try:
            sup.start()
            _wait_until(lambda: all(len(_collect_results(broker).get(t, ())) >= len(v)
                                    for t, v in expected.items()), timeout_s=20.0)
            observed, hz = _collect_results(broker), sup.healthz_snapshot()
        finally:
            sup.stop()
            broker.stop()
        assert broker.retained(f"{pub_root}/status") == b"offline" and sorted(observed) == sorted(expected)
        for topic, want_list in expected.items():
            assert len(observed[topic]) == len(want_list), topic
            for cyc, (got, want) in enumerate(zip(observed[topic], want_list)):
                assert check_payload(got) == [] and got["source_backend"] == "vb_replay_dec"
                assert _strip_allowlist(got) == _strip_allowlist(want), f"{name}/{sess['name']}/{topic}[{cyc}]"
        assert all(st["hook_frames_dropped"] == 0 for st in hz["streams"])


@pytest.mark.parametrize("name", sorted(WIRE_SCENARIOS))
def test_retail_app_float64_strict_parity_all_four_wire_goldens(name):
    """M2: On exact float64 inputs, RetailApp matches ALL 4 frozen wire_*.json bit-for-bit."""
    sc, cfg_extra = WIRE_SCENARIOS[name], WIRE_SCENARIOS[name]["cfg_extra"]
    golden = json.loads((GOLDEN_DIR / f"wire_{name}.json").read_text())
    expected = {t: [json.loads(parse_publish(bytes.fromhex(h))[1]) for h in hs]
                for t, hs in golden["results"].items()}
    app = _FixedClockApp()
    app.configure({**cfg_extra, "source_backend": "golden_stub"}, "dev1")
    observed: dict[str, list[dict]] = {}
    for idx, s in enumerate([s for s in sc["streams"] if s.get("enabled", True)]):
        sid = s["id"]
        fw, fh = int(s.get("frame_width", cfg_extra.get("frame_width", 1280))), int(s.get("frame_height", cfg_extra.get("frame_height", 720)))
        sopts = {k: s[k] for k in ("publish_hz", "frame_width", "frame_height") if k in s}
        ctx, now = StreamContext(idx, StreamSpec(sid, s["rtsp_url"], options=sopts), None), 1000.0
        for fidx, boxes in enumerate(wire_frames_for(sid), 1):
            now += 1.0 / WIRE_FPS
            app.now_mono, app.wall_ms = now, int((1_760_000_000.0 + now) * 1000.0)
            for o in app.on_frame(ctx, _make_frame(sid, fidx, [Detection(*b, 0, 0) for b in boxes],
                                                   src_w=fw, src_h=fh, inf_ms=10.0 + ((fidx - 1) % 7) * 0.35)):
                observed.setdefault(f"golden-site/retail-vision/{o.topic_suffix}", []).append(o.payload)
    assert observed == expected


@pytest.mark.parametrize("name", sorted(WIRE_SCENARIOS))
def test_spawn_vbr1_float32_exact_parity_and_boundary_check(name, tmp_path, monkeypatch):
    """M2 standalone VBR1 float32 precision check: spawn Supervisor + VBR1 matches
    legacy retail_core bit-for-bit on the SAME float32-quantized inputs across all
    4 wire goldens, and verifies float32 differs from float64 only at cam-a frame 91."""
    sc, cfg_extra = WIRE_SCENARIOS[name], WIRE_SCENARIOS[name]["cfg_extra"]
    active = [s for s in sc["streams"] if s.get("enabled", True)]
    stream_frames, legacy_f32 = {}, {}
    for s in active:
        sid = s["id"]
        fw, fh = int(s.get("frame_width", cfg_extra.get("frame_width", 1280))), int(s.get("frame_height", cfg_extra.get("frame_height", 720)))
        zm = ZoneMetrics(float(cfg_extra.get("window_duration", 60.0)))
        tr = PersonTracker(TrackerConfig(frame_width=640, frame_height=640, **cfg_extra.get("tracker", {})),
                           on_track_removed=zm.on_track_removed)
        if cfg_extra.get("count_zone"):
            tr.set_count_zone([(float(p[0]), float(p[1])) for p in cfg_extra["count_zone"]])
        if cfg_extra.get("entry_line"):
            ln = cfg_extra["entry_line"]
            tr.set_entry_line(tuple(ln["a"]), tuple(ln["b"]), bool(ln.get("ab_in", True)))
        cyc, ft, it = PublishCycle(float(s.get("publish_hz", cfg_extra.get("publish_hz", 1.0)))), deque(maxlen=90), deque(maxlen=90)
        frames, clocks, now, topic = [], [], 1000.0, f"golden-site/retail-vision/results/{sid}"
        legacy_f32[topic] = []
        for fidx, boxes in enumerate(wire_frames_for(sid), 1):
            now += 1.0 / WIRE_FPS
            inf_ms, wall_ms = 10.0 + ((fidx - 1) % 7) * 0.35, int((1_760_000_000.0 + now) * 1000.0)
            frames.append((boxes, inf_ms))
            clocks.append([now, wall_ms])
            ps = tr.update([DetectionBox(*(_f32(v) for v in b)) for b in boxes], now)
            zm.update(tr.state_counts(), tr.entry_count, tr.exit_count, now)
            ft.append(now)
            it.append(_f32(inf_ms))
            if cyc.due(now):
                fps = (len(ft) - 1) / (ft[-1] - ft[0]) if len(ft) > 1 and ft[-1] > ft[0] else 0.0
                pl = build_vision_payload(wall_ms, fidx, fps, math.fsum(it) / len(it),
                                          zm.snapshot(), ps, fw, fh, 640, 640)
                pl["camera_id"], pl["source_backend"] = sid, "vb_replay_dec"
                legacy_f32[topic].append(pl)
        stream_frames[sid] = {"frame_width": fw, "frame_height": fh, "frames": frames, "clocks": clocks}

    sup, broker, _, _ = _build_replay_sup(
        tmp_path, monkeypatch, installation="golden-site", cfg_extra=cfg_extra,
        streams=sc["streams"], stream_frames=stream_frames, workers=2 if len(active) > 1 else 1,
    )
    try:
        sup.start()
        _wait_until(lambda: all(len(_collect_results(broker).get(t, ())) >= len(v)
                                for t, v in legacy_f32.items()), timeout_s=20.0)
        observed = _collect_results(broker)
    finally:
        sup.stop()
        broker.stop()
    assert observed == legacy_f32

    golden = json.loads((GOLDEN_DIR / f"wire_{name}.json").read_text())
    for topic, hexes in golden["results"].items():
        f64_list = [json.loads(parse_publish(bytes.fromhex(h))[1]) for h in hexes]
        diffs = [(m32["frame_id"], m32["persons"][1]["velocity"], m64["persons"][1]["velocity"])
                 for m32, m64 in zip(observed[topic], f64_list)
                 if _strip_allowlist(m32) != _strip_allowlist(m64)]
        assert diffs == ([(91, {"vx": 0.05, "vy": 0.0, "speed_m_s": 0.26},
                           {"vx": 0.04, "vy": 0.0, "speed_m_s": 0.25})]
                         if topic.endswith("/cam-a") else [])


def test_retail_app_native_restart_pre_and_post_stats_frames_across_watchdog(tmp_path, monkeypatch):
    """M3 + R3 Major 1: after crash + watchdog window, verify pre-stats frame
    (frame_id continuity, entries preserved, new hello backend fallback), then
    fresh stats + post-stats frame (updated decode_path)."""
    marker, gate = tmp_path / "crash.flag", tmp_path / "release_stats.flag"
    frames, clocks = expand_legacy_script([{"repeat": 11, "boxes": [[0.45, 0.50, 0.14, 0.50, 0.90]]}], 10.0)
    clocks.extend([[clocks[-1][0] + 1.0, clocks[-1][1] + 1000], [clocks[-1][0] + 2.0, clocks[-1][1] + 2000]])
    box, topic = [[0.45, 0.50, 0.14, 0.50, 0.90]], "restart-site/retail-vision/results/cam-a"
    sup, broker, _, _ = _build_replay_sup(
        tmp_path, monkeypatch, installation="restart-site", cfg_extra={"publish_hz": 1.0},
        streams=[{"id": "cam-a", "rtsp_url": "rtsp://127.0.0.1/cam-a"}],
        stream_frames={"cam-a": {
            "frame_width": 1280, "frame_height": 720, "frames": frames, "clocks": clocks,
            "post_restart_pre_stats_frames": [(box, 10.0)],
            "post_restart_post_stats_frames": [(box, 10.0)],
        }},
        workers=1, set_app_source_backend=False, crash_marker=str(marker),
        delay_stats_s=2.6, post_stats_gate=str(gate), heartbeat_timeout_s=1.8,
    )
    try:
        sup.start()
        _wait_until(lambda: len(_collect_results(broker).get(topic, ())) >= 2, timeout_s=15.0)
        pre_msgs = _collect_results(broker)[topic]
        pre_count, pre_last_fid = len(pre_msgs), pre_msgs[-1]["frame_id"]
        assert pre_msgs[-1]["source_backend"] == "vb_replay_dec"

        _wait_until(lambda: marker.exists(), timeout_s=10.0)
        _wait_until(lambda: (sup.healthz_snapshot()["shards"][0]["runtime"]["restarts"] >= 1
                             and "processed_frames" not in sup.healthz_snapshot()["streams"][0]), timeout_s=10.0)
        hb0 = sup.shards[0].last_hb
        time.sleep(2.1)
        assert sup.shards[0].last_hb > hb0
        with urllib.request.urlopen(f"http://127.0.0.1:{sup.health_port}/healthz", timeout=2.0) as r:
            hz_mid = json.loads(r.read().decode())
        assert hz_mid["shards"][0]["restarts"] == 0 and hz_mid["streams"][0]["fps"] == 0.0
        assert "last_frame_wall_ms" not in hz_mid["streams"][0] and hz_mid["app"]["entries"] == 1

        _wait_until(lambda: len(_collect_results(broker).get(topic, ())) >= pre_count + 1, timeout_s=10.0)
        msg_pre = _collect_results(broker)[topic][pre_count]
        assert (msg_pre["frame_id"], msg_pre["zone"]["entry_count"],
                msg_pre["source_backend"]) == (pre_last_fid + 1, 1, "rknn-v2")

        gate.write_text("go")
        _wait_until(lambda: (sup.healthz_snapshot()["streams"][0].get("processed_frames") == 5
                             and len(_collect_results(broker).get(topic, ())) >= pre_count + 2), timeout_s=10.0)
        msg_post = _collect_results(broker)[topic][pre_count + 1]
        assert (msg_post["frame_id"], msg_post["zone"]["entry_count"],
                msg_post["source_backend"]) == (pre_last_fid + 2, 1, "vb_replay_dec_v2")
        hz_end = sup.healthz_snapshot()
        assert hz_end["shards"][0]["restarts"] == 0 and hz_end["shards"][0]["runtime"]["restarts"] >= 1
    finally:
        gate.write_text("go")
        sup.stop()
        broker.stop()
