"""Deterministic spawn-safe replay harness for RetailApp (W1-3 / PR-3b)."""
from __future__ import annotations

import json
import os
import pathlib
import struct
import sys
import threading
import time

CORE_PY = pathlib.Path(__file__).resolve().parents[2]
if str(CORE_PY) not in sys.path:
    sys.path.insert(0, str(CORE_PY))

from retail_core.vb_app import RetailApp  # noqa: E402
from vision_base.letterbox import fit  # noqa: E402


class ReplayRetailApp(RetailApp):
    """RetailApp overriding ONLY _mono_now and _wall_ms."""

    name = "retail-replay"

    def configure(self, options: dict, device_id: str) -> None:
        super().configure(options, device_id)
        cf = self.options.get("replay_clock_file", "")
        self._replay_clocks = json.loads(pathlib.Path(cf).read_text()) if cf else {}
        self._ack_dir = self.options.get("replay_ack_dir", "")
        self._pause_file = self.options.get("pause_cam_a_on_seq1_dir", "")

    def _mono_now(self, ctx, res) -> float:
        if self._pause_file and ctx.stream_id == "cam-a" and res.seq == 1:
            pdir = pathlib.Path(self._pause_file)
            (pdir / "entered").write_text("1")
            dl = time.monotonic() + 8.0
            while not (pdir / "release").exists() and time.monotonic() < dl:
                time.sleep(0.01)
        mono = float(self._replay_clocks[ctx.stream_id][res.seq - 1][0])
        if self._ack_dir:
            pathlib.Path(self._ack_dir, f"{ctx.stream_id}.ack").write_text(str(res.seq))
        return mono

    def _wall_ms(self, ctx, res) -> int:
        return int(self._replay_clocks[ctx.stream_id][res.seq - 1][1])


def expand_legacy_script(steps, fps: float, reconnect_delay_s: float = 1.0):
    frames, clocks, now, fidx = [], [], 1000.0, 0
    for step in steps:
        if "repeat" in step:
            for _ in range(step["repeat"]):
                now += 1.0 / fps
                frames.append((step["boxes"], 10.0 + (fidx % 7) * 0.35))
                clocks.append([now, int((1_760_000_000.0 + now) * 1000.0)])
                fidx += 1
        elif "interp" in step:
            n, s, e = step["interp"], step["start"], step["end"]
            for i in range(n):
                t = i / max(1, n - 1)
                now += 1.0 / fps
                frames.append(([[round(s[k] + (e[k] - s[k]) * t, 4) for k in range(5)]],
                               10.0 + (fidx % 7) * 0.35))
                clocks.append([now, int((1_760_000_000.0 + now) * 1000.0)])
                fidx += 1
        elif "outage" in step:
            now += step["outage"] * reconnect_delay_s
        else:
            raise ValueError(f"unknown step: {step!r}")
    return frames, clocks


_HDR, _BODY, _DET = struct.Struct("<4sI"), struct.Struct("<IQd4i3fBBHffBBH"), struct.Struct("<5fiI")


def _run_scripted_runtime(fd: int) -> None:
    spec = json.loads(pathlib.Path(os.environ["VB_REPLAY_SPEC"]).read_text())
    ack_dir, decode_path = spec.get("ack_dir", ""), spec.get("decode_path", "vb_replay_dec")
    backend, crash_marker = spec.get("backend", "rknn"), spec.get("crash_marker", "")
    delay_stats_s = float(spec.get("delay_stats_s", 0.0))
    post_stats_gate, pause_dir = spec.get("post_stats_gate", ""), spec.get("pause_dir", "")
    first_run = bool(crash_marker and not os.path.exists(crash_marker))
    wlock, stop = threading.Lock(), threading.Event()

    def send_rec(magic: bytes, body: bytes) -> None:
        with wlock:
            os.write(fd, _HDR.pack(magic, len(body)) + body)

    def send_ctl(obj: dict) -> None:
        send_rec(b"VBC1", json.dumps(obj, separators=(",", ":")).encode())

    def send_stats(idx: int, dec: str, pf: int, mono_ms: float) -> None:
        wall = time.time() * 1000.0
        send_ctl({"op": "stats", "effective_contexts": 2, "stats_monotonic_ms": mono_ms,
                  "stats_wall_ms": wall, "stats_pid": os.getpid(),
                  "streams": [{"stream_index": idx, "state": "running", "fps": 15.0,
                               "decode": dec, "fallback_active": False,
                               "processed_frames": pf, "last_frame_wall_ms": wall, "infer_errors": 0}]})

    def send_frame(idx: int, seq: int, wall_ms: float, sw: int, sh: int, geom, boxes, inf_ms: float) -> None:
        head = _BODY.pack(idx, seq, wall_ms, sw, sh, 640, 640, geom.scale, geom.pad_x,
                          geom.pad_y, 0, 0, len(boxes), float(inf_ms), 0.1, 0, 0, 0)
        send_rec(b"VBR1", head + b"".join(_DET.pack(*b[:5], 0, 0) for b in boxes))

    def wait_file(path: pathlib.Path, timeout_s: float = 10.0) -> None:
        dl = time.monotonic() + timeout_s
        while not stop.is_set() and not path.exists() and time.monotonic() < dl:
            time.sleep(0.005)

    def wait_ack(sid: str, seq: int) -> None:
        if not ack_dir:
            return
        ap, dl = pathlib.Path(ack_dir, f"{sid}.ack"), time.monotonic() + 10.0
        while not stop.is_set() and time.monotonic() < dl:
            if ap.exists():
                try:
                    if int(ap.read_text().strip()) >= seq:
                        return
                except ValueError:
                    pass
            time.sleep(0.001)

    send_ctl({"op": "hello", "runtime_version": "0.1.0-replay", "abi": 1,
              "backend": backend if not crash_marker or first_run else f"{backend}-v2",
              "caps": {"max_contexts": 2, "max_batch": 1, "keypoints": 0, "exclusive_device": False},
              "model_hw": [640, 640], "model_sha256": "0" * 64, "attr_names": [],
              "stage2_ready": False, "pid": os.getpid()})

    def emit_stream(idx: int, sid: str) -> None:
        sd = spec["streams"][sid]
        sw, sh = int(sd["frame_width"]), int(sd["frame_height"])
        geom, frames, clocks = fit(sw, sh, 640, 640, "center"), sd["frames"], sd["clocks"]
        if crash_marker and not first_run:
            if delay_stats_s > 0 and stop.wait(delay_stats_s):
                return
            pre = sd.get("post_restart_pre_stats_frames") or []
            for off, (boxes, inf_ms) in enumerate(pre, 1):
                seq = len(frames) + off
                send_frame(idx, seq, float(clocks[seq - 1][1]), sw, sh, geom, boxes, inf_ms)
                wait_ack(sid, seq)
            if post_stats_gate:
                wait_file(pathlib.Path(post_stats_gate))
            send_stats(idx, f"{decode_path}_v2", 5, 5000.0)
            time.sleep(0.05)
            for off, (boxes, inf_ms) in enumerate(sd.get("post_restart_post_stats_frames") or [], 1 + len(pre)):
                seq = len(frames) + off
                send_frame(idx, seq, float(clocks[seq - 1][1]), sw, sh, geom, boxes, inf_ms)
                wait_ack(sid, seq)
            while not stop.wait(0.2):
                pass
            return

        if decode_path and not spec.get("skip_initial_stats"):
            send_stats(idx, decode_path, 10, 1000.0)
        for seq, ((boxes, inf_ms), (_, wall_ms)) in enumerate(zip(frames, clocks), 1):
            if stop.is_set():
                return
            send_frame(idx, seq, float(wall_ms), sw, sh, geom, boxes, inf_ms)
            if pause_dir and sid == "cam-a" and seq == 1:
                wait_file(pathlib.Path(pause_dir, "entered"), 8.0)
            elif not (pause_dir and sid == "cam-a"):
                wait_ack(sid, seq)
        if crash_marker and first_run:
            time.sleep(1.3)
            pathlib.Path(crash_marker).write_text("crashed\n")
            os._exit(1)

    buf = b""
    while True:
        try:
            chunk = os.read(fd, 65536)
        except OSError:
            os._exit(0)
        if not chunk:
            os._exit(0)
        buf += chunk
        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1)
            if not line.strip():
                continue
            msg = json.loads(line.decode())
            op, req = msg.get("op"), msg.get("req", "")
            if op == "add":
                idx, sid = int(msg["stream"]["index"]), msg["stream"]["id"]
                send_ctl({"op": "reply", "req": req, "ok": True, "applied": {"stream_index": idx}})
                send_ctl({"op": "stream_state", "stream_index": idx, "state": "running", "error": ""})
                threading.Thread(target=emit_stream, args=(idx, sid), daemon=True).start()
            elif op == "stop":
                send_ctl({"op": "reply", "req": req, "ok": True, "applied": {}})
                stop.set()
                os._exit(0)
            else:
                send_ctl({"op": "reply", "req": req, "ok": True, "applied": {}})


if __name__ == "__main__":
    _run_scripted_runtime(int(sys.argv[sys.argv.index("--ipc-fd") + 1]))
