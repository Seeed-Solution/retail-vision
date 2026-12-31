"""Tests for publish_topic_root, legacy_status, last_stats={} exit contract,
and multi-worker telemetry isolation (W1-3 / PR-3b, pure base layer).
"""
from __future__ import annotations

import json
import logging
import os
import socket
import sys
import threading
import time
import urllib.request

import pytest

from vision_base.config import ConfigError, load
from vision_base.health import build_healthz
from vision_base.hooks import EchoApp, StreamContext
from vision_base.mqtt import MqttClient
from vision_base.shard import Shard
from vision_base.supervisor import Supervisor
from vision_base.types import StreamSpec

from fake_broker import FakeBroker

FAKE_RT = os.path.join(os.path.dirname(__file__), "fake_runtime.py")
VB_TEST_BROKER = os.environ.get("VB_TEST_BROKER", "")


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _wait_until(pred, timeout_s: float = 10.0, msg: str = "") -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if pred():
            return
        time.sleep(0.03)
    raise AssertionError(f"timed out after {timeout_s}s: {msg}")


def _latest_retained(broker: FakeBroker, topic: str) -> bytes | None:
    for m in reversed(list(broker.published)):
        if m["topic"] == topic and m["retain"]:
            return m["payload"]
    return None


def _drop_socket(client: MqttClient) -> None:
    sock = client._sock
    assert sock is not None
    try:
        sock.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass
    sock.close()


def _read_retained_fresh(host: str, port: int, topic: str, cid: str,
                         want: bytes | None = None, timeout_s: float = 6.0) -> bytes:
    """Open a brand-new MQTT subscriber and read the broker's retained payload."""
    seen: list[tuple[str, bytes, bool]] = []
    sub = MqttClient(host, port, cid)
    try:
        assert sub.connect(timeout_s=5.0)
        sub.subscribe(topic, 0, lambda t, pl, r: seen.append((t, pl, r)))
        _wait_until(
            lambda: any(t == topic and r and (want is None or pl == want)
                        for t, pl, r in list(seen)),
            timeout_s=timeout_s,
            msg=f"fresh subscriber retained {topic} want={want!r} got={seen!r}")
        return next(pl for t, pl, r in reversed(list(seen))
                    if t == topic and r and (want is None or pl == want))
    finally:
        sub.close()


def _pause_teardown_and_reconnect(sup: Supervisor, lc: MqttClient) -> None:
    """Pause sup.stop() inside shard teardown, force a real reconnect while
    _legacy_closing is True, release teardown, and assert bounded exit."""
    in_td, rel_td = threading.Event(), threading.Event()
    h0 = sup.shards[0]
    orig_join = h0.proc.join
    def gated_join(*a, **kw):
        in_td.set()
        rel_td.wait(timeout=5.0)
        return orig_join(*a, **kw)
    h0.proc.join = gated_join
    lc.reconnect_min_s = 0.05
    c0, t0 = lc.stats()["connects"], time.monotonic()
    stopper = threading.Thread(target=sup.stop, daemon=True)
    stopper.start()
    assert in_td.wait(timeout=5.0), "stop() did not reach shard teardown"
    _drop_socket(lc)
    _wait_until(lambda: lc.stats()["connects"] > c0, timeout_s=5.0,
                msg="real reconnect during teardown")
    rel_td.set()
    stopper.join(timeout=8.0)
    assert not stopper.is_alive() and (time.monotonic() - t0) < 8.0


def _base_cfg(tmp_path, port: int, *, host: str = "127.0.0.1",
              topic_root: str = "site/retail-vision/vb/dev1",
              publish_topic_root=None, legacy_status=None, workers: int = 1,
              max_streams_per_worker: int = 0, control_enabled: bool = False,
              streams: list[dict] | None = None,
              status_interval_s: float = 0.5) -> str:
    mqtt: dict = {"host": host, "port": port, "topic_root": topic_root,
                  "keepalive_s": 5, "status_interval_s": status_interval_s,
                  "control_enabled": control_enabled}
    if publish_topic_root is not None:
        mqtt["publish_topic_root"] = publish_topic_root
    if legacy_status is not None:
        mqtt["legacy_status"] = legacy_status
    cfg = {
        "schema": "vb.config/1", "device_id": "dev1",
        "backend": {"name": "fake", "model_path": "/tmp/fake.onnx", "input_size": [640, 640]},
        "runtime": {"workers": workers, "max_streams_per_worker": max_streams_per_worker,
                    "restart_backoff_s": 0.3, "open_timeout_s": 5.0},
        "native": {"binary": sys.executable, "hello_timeout_s": 10.0},
        "state_dir": str(tmp_path / "state"), "mqtt": mqtt,
        "health": {"host": "127.0.0.1", "port": _free_port()},
        "app": {"module": "vision_base.hooks:EchoApp", "options": {"publish_hz": 5.0}},
        "streams": streams if streams is not None else [{"stream_id": "cam-0", "url": "fake://0"}],
    }
    path = tmp_path / "cfg.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    return str(path)


def test_publish_topic_root_and_legacy_status_validation(tmp_path):
    assert "publish_topic_root" not in load(_base_cfg(tmp_path, 1883)).mqtt
    assert load(_base_cfg(tmp_path, 1883, publish_topic_root="site/retail-vision")
                ).mqtt["publish_topic_root"] == "site/retail-vision"
    for bad in ("", "   ", "/", "///", "site/+/x", "site/#", "site//x",
                "site/bad name", "site/\nline", 123):
        with pytest.raises(ConfigError, match="mqtt.publish_topic_root"):
            load(_base_cfg(tmp_path, 1883, publish_topic_root=bad))

    ls = load(_base_cfg(tmp_path, 1883, publish_topic_root="site/retail-vision",
                        legacy_status={"topic": "site/retail-vision/status"})
              ).mqtt["legacy_status"]
    assert ls == {"topic": "site/retail-vision/status", "online_payload": "online",
                  "offline_payload": "offline", "qos": 0, "retain": True}
    for bad_qos in (1, 2, -1, True):
        with pytest.raises(ConfigError, match="mqtt.legacy_status.qos"):
            load(_base_cfg(tmp_path, 1883, legacy_status={"topic": "site/status", "qos": bad_qos}))
    for kwargs in (
        {"topic_root": "site/vb/dev1", "legacy_status": {"topic": "site/vb/dev1/status"}},
        {"publish_topic_root": "site/retail-vision",
         "legacy_status": {"topic": "site/retail-vision/results/cam-0"}},
    ):
        with pytest.raises(ConfigError, match="mqtt.legacy_status.topic"):
            load(_base_cfg(tmp_path, 1883, **kwargs))
    assert load(_base_cfg(tmp_path, 1883, topic_root="/site/",
                          legacy_status={"topic": "site/status"})
                ).mqtt["legacy_status"]["topic"] == "site/status"
    with pytest.raises(ConfigError, match="mqtt.legacy_status.extra"):
        load(_base_cfg(tmp_path, 1883, legacy_status={"topic": "site/status", "extra": 1}))


def test_leading_slash_topic_root_preserved_and_multi_worker_legacy_status(tmp_path):
    """M1: omitted publish_topic_root preserves leading slash of topic_root
    without extra session; dual workers with legacy_status hold 1 extra session."""
    broker = FakeBroker().start()
    try:
        d_old = tmp_path / "leading"
        d_old.mkdir()
        sup_old = Supervisor(load(_base_cfg(d_old, broker.port, topic_root="/site/")),
                             runtime_argv=[sys.executable, FAKE_RT, "--ipc-fd", "{fd}"])
        assert (sup_old.topic_root, sup_old.publish_topic_root,
                sup_old._shard_args(0, [])["topic_root"]) == ("/site", "/site", "/site")
        try:
            sup_old.start()
            _wait_until(lambda: any(m["topic"] == "/site/results/cam-0"
                                    for m in list(broker.published)),
                        msg="leading-slash topic_root preserved")
            assert sup_old._legacy_status is None
            assert not any(c["client_id"].endswith("-legacy-status") for c in list(broker.connects))
        finally:
            sup_old.stop()

        broker.connects.clear()
        broker.published.clear()
        sub = tmp_path / "dual"
        sub.mkdir()
        sup = Supervisor(load(_base_cfg(
            sub, broker.port, publish_topic_root="/site/retail-vision/",
            legacy_status={"topic": "site/retail-vision/status"},
            workers=2, max_streams_per_worker=1,
            streams=[{"stream_id": "cam-0", "url": "fake://0"},
                     {"stream_id": "cam-1", "url": "fake://1"}],
        )), runtime_argv=[sys.executable, FAKE_RT, "--ipc-fd", "{fd}"])
        try:
            sup.start()
            _wait_until(lambda: (
                _latest_retained(broker, "site/retail-vision/status") == b"online"
                and any(m["topic"] == "site/retail-vision/results/cam-0" for m in list(broker.published))
                and any(m["topic"] == "site/retail-vision/results/cam-1" for m in list(broker.published))
            ), timeout_s=15.0, msg="dual workers + legacy online")
            leg = [c for c in list(broker.connects) if c["client_id"].endswith("-legacy-status")]
            assert len(leg) == 1 and leg[0]["will_qos"] == 0 and leg[0]["will_retain"] is True
            assert leg[0]["will"] == {"topic": "site/retail-vision/status", "payload": "offline"}
        finally:
            sup.stop()
        assert _latest_retained(broker, "site/retail-vision/status") == b"offline"
    finally:
        broker.stop()


def test_legacy_status_write_failure_warning_and_teardown_reconnect_race(tmp_path, caplog):
    """Failed QoS 0 writes log warnings; real reconnect paused in shard teardown
    cannot overwrite retained offline and stop() finishes in bounded time."""
    broker = FakeBroker().start()
    try:
        sup = Supervisor(load(_base_cfg(
            tmp_path, broker.port, publish_topic_root="site/retail-vision",
            legacy_status={"topic": "site/retail-vision/status"})),
            runtime_argv=[sys.executable, FAKE_RT, "--ipc-fd", "{fd}"])
        try:
            sup.start()
            _wait_until(lambda: _latest_retained(broker, "site/retail-vision/status") == b"online")
            with caplog.at_level(logging.WARNING, logger="vision_base.supervisor"):
                real_pub = sup._legacy_status.publish
                sup._legacy_status.publish = lambda *a, **kw: False
                sup._on_legacy_connect()
                sup._legacy_status.publish = real_pub
            assert any("legacy_status online publish failed" in r.message for r in caplog.records)
            _pause_teardown_and_reconnect(sup, sup._legacy_status)
            assert _latest_retained(broker, "site/retail-vision/status") == b"offline"
        finally:
            if not sup._stopping():
                sup.stop()

        d2 = tmp_path / "fail_off"
        d2.mkdir()
        sup2 = Supervisor(load(_base_cfg(
            d2, broker.port, publish_topic_root="site/retail-vision",
            legacy_status={"topic": "site/retail-vision/status2"})),
            runtime_argv=[sys.executable, FAKE_RT, "--ipc-fd", "{fd}"])
        sup2.start()
        _wait_until(lambda: _latest_retained(broker, "site/retail-vision/status2") == b"online")
        with caplog.at_level(logging.WARNING, logger="vision_base.supervisor"):
            sup2._legacy_status.publish = lambda *a, **kw: False
            sup2.stop()
        assert any("legacy_status offline publish failed" in r.message for r in caplog.records)
    finally:
        broker.stop()


_DELAYED_STATS_RUNTIME = r"""
import json, os, struct, sys, threading, time
FD = int(sys.argv[sys.argv.index("--ipc-fd") + 1])
MARKER, DELAY_S = os.environ["VB_CRASH_MARKER"], float(os.environ.get("VB_DELAY_STATS_S", "3.2"))
HDR, BODY, DET = struct.Struct("<4sI"), struct.Struct("<IQd4i3fBBHffBBH"), struct.Struct("<5fiI")
wlock, stop, first_run = threading.Lock(), threading.Event(), not os.path.exists(MARKER)
def send(m, b):
    with wlock: os.write(FD, HDR.pack(m, len(b)) + b)
def ctl(o): send(b"VBC1", json.dumps(o, separators=(",", ":")).encode())
ctl({"op": "hello", "runtime_version": "0.2.0-script", "abi": 1,
     "backend": "rknn-v1" if first_run else "rknn-v2",
     "caps": {"max_contexts": 2, "max_batch": 1, "keypoints": 0, "exclusive_device": False},
     "model_hw": [640, 640], "model_sha256": "0" * 64, "attr_names": [],
     "stage2_ready": False, "pid": os.getpid()})
def emit(idx):
    if first_run:
        wall = time.time() * 1000.0
        send(b"VBR1", BODY.pack(idx, 1, wall, 1280, 720, 640, 640, 0.5, 0.0, 140.0, 0, 0, 1, 5.0, 0.5, 0, 0, 0)
             + DET.pack(0.5, 0.5, 0.14, 0.4, 0.9, 0, 1))
        ctl({"op": "stats", "effective_contexts": 2, "stats_monotonic_ms": 1000.0,
             "stats_wall_ms": wall, "stats_pid": os.getpid(),
             "streams": [{"stream_index": idx, "state": "running", "fps": 15.0,
                          "decode": "gstreamer_mpp", "fallback_active": False,
                          "processed_frames": 42, "last_frame_wall_ms": wall, "infer_errors": 1}]})
        time.sleep(1.5); open(MARKER, "w").write("crashed\n"); os._exit(1)
    if stop.wait(DELAY_S): return
    wall = time.time() * 1000.0
    ctl({"op": "stats", "effective_contexts": 2, "stats_monotonic_ms": 5000.0,
         "stats_wall_ms": wall, "stats_pid": os.getpid(),
         "streams": [{"stream_index": idx, "state": "running", "fps": 12.0,
                      "decode": "gstreamer_soft", "fallback_active": True,
                      "processed_frames": 7, "last_frame_wall_ms": wall, "infer_errors": 0}]})
    while not stop.wait(0.5): pass
buf = b""
while True:
    chunk = os.read(FD, 65536)
    if not chunk: os._exit(0)
    buf += chunk
    while b"\n" in buf:
        line, buf = buf.split(b"\n", 1)
        if not line.strip(): continue
        msg = json.loads(line.decode())
        op, req = msg.get("op"), msg.get("req", "")
        if op == "add":
            idx = int(msg["stream"]["index"])
            ctl({"op": "reply", "req": req, "ok": True, "applied": {"stream_index": idx}})
            ctl({"op": "stream_state", "stream_index": idx, "state": "running", "error": ""})
            threading.Thread(target=emit, args=(idx,), daemon=True).start()
        elif op == "stop":
            ctl({"op": "reply", "req": req, "ok": True, "applied": {}})
            stop.set(); os._exit(0)
"""


def test_native_exit_clears_last_stats_across_watchdog_timeout_dual_outputs(
        tmp_path, monkeypatch):
    """R3 Major 1: _on_exit() assigns new {}; across >heartbeat_timeout_s with
    delayed fresh stats, heartbeats keep ticking, shard does not restart, BOTH
    /healthz and vb.status/1 omit stale telemetry while keeping fps=0.0, then recover."""
    script = tmp_path / "delayed_rt.py"
    script.write_text(_DELAYED_STATS_RUNTIME, encoding="utf-8")
    marker = tmp_path / "crashed.flag"
    monkeypatch.setenv("VB_CRASH_MARKER", str(marker))
    monkeypatch.setenv("VB_DELAY_STATS_S", "3.5")
    broker = FakeBroker().start()
    sup = Supervisor(load(_base_cfg(tmp_path, broker.port, status_interval_s=0.5)),
                     runtime_argv=[sys.executable, str(script), "--ipc-fd", "{fd}"],
                     heartbeat_timeout_s=2.0)
    try:
        sup.start()
        def _has_initial():
            snap = sup.healthz_snapshot()
            st = snap["streams"][0] if snap["streams"] else {}
            rt = snap["shards"][0]["runtime"] if snap["shards"] else {}
            raw = _latest_retained(broker, "site/retail-vision/vb/dev1/status")
            vst = (json.loads(raw)["streams"][0] if raw and json.loads(raw).get("streams") else {})
            return (st.get("processed_frames") == 42 and st.get("infer_errors") == 1
                    and st.get("last_frame_wall_ms", 0) > 0 and rt.get("effective_contexts") == 2
                    and vst.get("processed_frames") == 42)
        _wait_until(_has_initial, timeout_s=10.0, msg="initial non-zero stats")
        _wait_until(lambda: marker.exists(), timeout_s=10.0, msg="native crash")
        _wait_until(
            lambda: (sup.healthz_snapshot()["shards"][0]["runtime"]["restarts"] >= 1
                     and "processed_frames" not in sup.healthz_snapshot()["streams"][0]),
            timeout_s=10.0, msg="post-exit cleared snapshot")
        hb_before = sup.shards[0].last_hb
        time.sleep(2.3)
        assert sup.shards[0].last_hb > hb_before

        with urllib.request.urlopen(f"http://127.0.0.1:{sup.health_port}/healthz", timeout=2.0) as r:
            hz = json.loads(r.read().decode())
        assert hz["shards"][0]["restarts"] == 0 and hz["shards"][0]["runtime"]["restarts"] >= 1
        assert hz["shards"][0]["runtime"]["backend"] == "rknn-v2"
        for k in ("effective_contexts", "stats_monotonic_ms", "stats_wall_ms", "stats_pid"):
            assert k not in hz["shards"][0]["runtime"]
        vb_st = json.loads(_latest_retained(broker, "site/retail-vision/vb/dev1/status"))["streams"][0]
        for out_st in (hz["streams"][0], vb_st):
            assert out_st["fps"] == 0.0
            for k in ("processed_frames", "last_frame_wall_ms", "infer_errors"):
                assert k not in out_st

        _wait_until(
            lambda: (sup.healthz_snapshot()["streams"][0].get("processed_frames") == 7
                     and json.loads(_latest_retained(broker, "site/retail-vision/vb/dev1/status"))
                     ["streams"][0].get("processed_frames") == 7),
            timeout_s=10.0, msg="fresh stats recovered")
        hz_after = sup.healthz_snapshot()
        assert hz_after["streams"][0]["last_frame_wall_ms"] > 0
        assert hz_after["streams"][0]["decode"] == "gstreamer_soft"
        assert hz_after["shards"][0]["restarts"] == 0
    finally:
        sup.stop()
        broker.stop()


def test_shard_three_state_last_frame_wall_ms_and_two_worker_healthz(tmp_path):
    """Verify absent/zero/positive last_frame_wall_ms, out-of-order decode
    isolation, and 2-worker stalled-vs-running /healthz snapshot."""
    shard = Shard(0, EchoApp(), type("P", (), {"submit": lambda *a: None})(),
                  runtime_argv=[sys.executable, FAKE_RT, "--ipc-fd", "{fd}"],
                  runtime_cfg={}, state_dir=str(tmp_path))
    c0, c1 = StreamContext(0, StreamSpec("cam-0", "fake://0"), None), StreamContext(
        1, StreamSpec("cam-1", "fake://1"), None)
    shard.contexts, shard._active = {0: c0, 1: c1}, {0, 1}
    s_empty = shard.status_streams()
    assert [e["fps"] for e in s_empty] == [0.0, 0.0]
    assert all("last_frame_wall_ms" not in e and "infer_errors" not in e for e in s_empty)

    shard._on_stats({"streams": [
        {"stream_index": 1, "fps": 12.0, "decode": "hw_b",
         "last_frame_wall_ms": 1700000000000.0, "infer_errors": 2},
        {"stream_index": 0, "fps": 0.0, "decode": "hw_a",
         "last_frame_wall_ms": 0.0, "infer_errors": 0},
    ]})
    assert c0.decode_path == "hw_a" and c1.decode_path == "hw_b"
    by_id = {e["stream_id"]: e for e in shard.status_streams()}
    assert by_id["cam-0"]["last_frame_wall_ms"] == 0.0 and by_id["cam-0"]["infer_errors"] == 0
    assert by_id["cam-1"]["last_frame_wall_ms"] == 1700000000000.0 and by_id["cam-1"]["infer_errors"] == 2

    body = build_healthz(
        device_id="dev1", backend="rknn", uptime_s=60.0, control_connected=True,
        supervisor_pid=os.getpid(),
        shards=[{"index": i, "pid": 1001 + i, "alive": True, "restarts": 0,
                 "stream_ids": [sid], "runtime": {"pid": 2001 + i, "alive": True, "restarts": 0},
                 "mqtt": {"connected": True, "queue_depth": 0, "dropped": 0}}
                for i, sid in enumerate(("cam-stalled", "cam-live"))],
        streams=[
            {"stream_id": "cam-stalled", "state": "running", "fps": 0.0, "decode": "gstreamer_mpp",
             "fallback_active": False, "last_frame_wall_ms": 1700000000000.0, "shard": 0},
            {"stream_id": "cam-live", "state": "running", "fps": 15.0, "decode": "gstreamer_mpp",
             "fallback_active": False, "last_frame_wall_ms": 1700000060000.0, "shard": 1},
        ],
    )
    hz_by_id = {s["stream_id"]: s for s in body["streams"]}
    assert body["status"] == "ok" and hz_by_id["cam-stalled"]["fps"] == 0.0
    assert hz_by_id["cam-live"]["fps"] == 15.0
    assert hz_by_id["cam-live"]["last_frame_wall_ms"] > hz_by_id["cam-stalled"]["last_frame_wall_ms"]


@pytest.mark.skipif(not VB_TEST_BROKER, reason="set VB_TEST_BROKER=host:port")
@pytest.mark.broker
def test_real_mosquitto_legacy_status_reconnect_teardown_lwt_and_leading_slash(tmp_path):
    """Real Mosquitto E2E covering M1 (leading-slash legacy topic_root) and M4
    (online, real reconnect -> online, teardown-barrier concurrent reconnect ->
    offline in bounded time, abrupt drop LWT -> offline, and dual-root anonymous
    control writes leaving streams + score_threshold untouched)."""
    host, port = VB_TEST_BROKER.rsplit(":", 1)[0], int(VB_TEST_BROKER.rsplit(":", 1)[1])
    uid = int(time.time() * 1000) % 1_000_000

    # 1) M1: legacy leading-slash topic_root="/site-<uid>/" delivers on /site-<uid>/results/cam-0
    d_lead = tmp_path / "lead"
    d_lead.mkdir()
    sup_lead = Supervisor(load(_base_cfg(d_lead, port, host=host, topic_root=f"/site-{uid}/")),
                          runtime_argv=[sys.executable, FAKE_RT, "--ipc-fd", "{fd}"])
    lead_obs = MqttClient(host, port, f"lead-obs-{uid}")
    lead_seen: list[str] = []
    try:
        assert lead_obs.connect(timeout_s=5.0)
        lead_obs.subscribe(f"/site-{uid}/results/cam-0", 0, lambda t, pl, r: lead_seen.append(t))
        time.sleep(0.15)
        sup_lead.start()
        _wait_until(lambda: f"/site-{uid}/results/cam-0" in lead_seen,
                    timeout_s=10.0, msg="leading-slash result on real Mosquitto")
        assert sup_lead._legacy_status is None
    finally:
        sup_lead.stop()
        lead_obs.close()

    # 2) M4: dual-root + legacy_status on real Mosquitto
    pub_root = f"inst-{uid}/retail-vision"
    ctl_root, leg_topic = f"{pub_root}/vb/dev1", f"{pub_root}/status"
    sup = Supervisor(load(_base_cfg(
        tmp_path, port, host=host, topic_root=ctl_root, publish_topic_root=pub_root,
        legacy_status={"topic": leg_topic}, control_enabled=False)),
        runtime_argv=[sys.executable, FAKE_RT, "--ipc-fd", "{fd}"])
    obs = MqttClient(host, port, f"obs-{uid}")
    seen: list[tuple[str, bytes, bool]] = []
    try:
        assert obs.connect(timeout_s=5.0)
        obs.subscribe(f"inst-{uid}/#", 1, lambda t, pl, r: seen.append((t, pl, r)))
        time.sleep(0.15)
        sup.start()
        assert _read_retained_fresh(host, port, leg_topic, f"f-on-{uid}", b"online") == b"online"
        _wait_until(lambda: any(t == f"{pub_root}/results/cam-0" for t, _, _ in list(seen)),
                    timeout_s=10.0, msg="results published under publish_topic_root")

        # 2a) Real reconnect (abrupt socket drop, NO _stop.set()) -> retained online
        lc = sup._legacy_status
        assert lc is not None
        lc.reconnect_min_s = 0.2
        c0 = lc.stats()["connects"]
        _drop_socket(lc)
        _wait_until(lambda: lc.stats()["connects"] > c0 and lc.connected,
                    timeout_s=10.0, msg="real reconnect to Mosquitto")
        assert _read_retained_fresh(host, port, leg_topic, f"f-rec-{uid}", b"online") == b"online"

        # 2b) Dual-root anonymous control writes: zero acks AND streams/threshold unchanged
        streams_before = [dict(s) for s in sup.shards[0].streams]
        for req_id, cmd_name, params in (
            ("anon-add", "add_stream", {"stream_id": "evil", "url": "fake://evil"}),
            ("anon-thr", "set_threshold", {"stream_id": "cam-0", "score_threshold": 0.91}),
        ):
            assert obs.publish(f"{ctl_root}/cmd/control", json.dumps({
                "schema": "vb.command/1", "device_id": "dev1",
                "request_id": req_id, "command": cmd_name, "params": params,
            }).encode(), qos=1) is True
        time.sleep(0.8)
        assert not any(t == f"{ctl_root}/cmd/ack" for t, _, _ in list(seen))
        assert [s["stream_id"] for s in sup.healthz_snapshot()["streams"]] == ["cam-0"]
        assert [dict(s) for s in sup.shards[0].streams] == streams_before

        # 2c) Concurrent real reconnect during shard teardown -> retained offline + bounded exit
        _pause_teardown_and_reconnect(sup, lc)
        assert _read_retained_fresh(host, port, leg_topic, f"f-off-{uid}", b"offline") == b"offline"

        # 2d) Abrupt drop (delayed reconnect) fires broker LWT retained offline
        d_lwt = tmp_path / "lwt"
        d_lwt.mkdir()
        lwt_topic = f"{leg_topic}-lwt"
        sup2 = Supervisor(load(_base_cfg(
            d_lwt, port, host=host, topic_root=f"{ctl_root}-lwt",
            publish_topic_root=pub_root, legacy_status={"topic": lwt_topic})),
            runtime_argv=[sys.executable, FAKE_RT, "--ipc-fd", "{fd}"])
        try:
            sup2.start()
            assert _read_retained_fresh(host, port, lwt_topic, f"f-lon-{uid}", b"online") == b"online"
            lc2 = sup2._legacy_status
            assert lc2 is not None
            lc2.reconnect_min_s = 30.0
            _drop_socket(lc2)
            assert _read_retained_fresh(host, port, lwt_topic, f"f-lwt-{uid}", b"offline") == b"offline"
        finally:
            sup2.stop()
    finally:
        if not sup._stopping():
            sup.stop()
        obs.close()
