"""Retail people-flow analytics app hook for vision_base (W1-3 / PR-3b)."""
from __future__ import annotations

import math
import threading
import time
from collections import deque

from vision_base.hooks import Outgoing, StreamContext
from vision_base.types import Event, FrameResult, StreamSpec

from .payload import build_vision_payload
from .publisher import PublishCycle
from .tracker import DetectionBox, PersonTracker, TrackerConfig
from .zone_metrics import ZoneMetrics

__all__ = ["RetailApp"]
_PERSON_CLASS_ID = 0


def _nonempty_str(value) -> str:
    return value.strip() if isinstance(value, str) and value.strip() else ""


class RetailApp:
    """vision_base AppHooks adapter for retail_core people-flow analytics."""

    name = "retail"
    wants_frames = True

    def __init__(self) -> None:
        self.options: dict = {}
        self.device_id: str = ""
        self._health_lock = threading.Lock()
        self._stream_health: dict[str, dict[str, int]] = {}

    def configure(self, options: dict, device_id: str) -> None:
        self.options = dict(options or {})
        self.device_id = str(device_id or "")

    @property
    def frame_stride(self) -> int:
        try:
            return max(1, int(self.options.get("frame_stride", 1)))
        except (TypeError, ValueError):
            return 1

    def analyzers(self, spec: StreamSpec) -> list[dict]:
        return []

    def plugins(self) -> list[str]:
        return []

    def _mono_now(self, ctx: StreamContext, res: FrameResult) -> float:
        return time.monotonic()

    def _wall_ms(self, ctx: StreamContext, res: FrameResult) -> int:
        return int(res.wall_ms)

    def _ensure_stream_state(self, ctx: StreamContext) -> dict:
        existing = ctx.state.get("retail")
        if existing is not None:
            return existing
        opts = self.options
        sopts = ctx.spec.options if isinstance(ctx.spec.options, dict) else {}
        size = int(opts.get("input_size", 640))
        tracker_cfg = TrackerConfig(frame_width=size, frame_height=size,
                                    **dict(opts.get("tracker") or {}))
        # Strict order (plan §1.2): ZoneMetrics first, then PersonTracker callback.
        metrics = ZoneMetrics(float(opts.get("window_duration", 60.0)))
        tracker = PersonTracker(tracker_cfg, on_track_removed=metrics.on_track_removed)
        if opts.get("count_zone"):
            tracker.set_count_zone([(float(p[0]), float(p[1])) for p in opts["count_zone"]])
        if opts.get("entry_line"):
            ln = opts["entry_line"]
            tracker.set_entry_line(tuple(ln["a"]), tuple(ln["b"]), bool(ln.get("ab_in", True)))
        publish_hz = float(sopts.get("publish_hz", opts.get("publish_hz", 1.0)))
        st = {
            "metrics": metrics, "tracker": tracker, "cycle": PublishCycle(publish_hz),
            "frame_times": deque(maxlen=90), "inference_times": deque(maxlen=90),
            "frame_id": 0,
        }
        ctx.state["retail"] = st
        with self._health_lock:
            self._stream_health.setdefault(
                ctx.stream_id, {"entries": 0, "exits": 0, "occupancy": 0})
        return st

    def _resolve_source_backend(self, ctx: StreamContext) -> str:
        sopts = ctx.spec.options if isinstance(ctx.spec.options, dict) else {}
        for candidate in (
            getattr(ctx, "decode_path", ""), sopts.get("source_backend", ""),
            self.options.get("source_backend", ""), getattr(ctx, "backend_name", ""),
        ):
            val = _nonempty_str(candidate)
            if val:
                return val
        return "pending"

    def on_stream_added(self, ctx: StreamContext) -> None:
        self._ensure_stream_state(ctx)

    def on_stream_removed(self, ctx: StreamContext) -> None:
        ctx.state.clear()
        with self._health_lock:
            self._stream_health.pop(ctx.stream_id, None)

    def on_frame(self, ctx: StreamContext, res: FrameResult) -> list[Outgoing]:
        st = self._ensure_stream_state(ctx)
        now_mono = float(self._mono_now(ctx, res))
        boxes = [DetectionBox(d.cx, d.cy, d.w, d.h, d.score)
                 for d in res.detections if d.class_id == _PERSON_CLASS_ID]
        tracker: PersonTracker = st["tracker"]
        metrics: ZoneMetrics = st["metrics"]
        persons = tracker.update(boxes, now_mono)
        counts = tracker.state_counts()
        metrics.update(counts, tracker.entry_count, tracker.exit_count, now_mono)

        st["frame_id"] += 1
        ft, it = st["frame_times"], st["inference_times"]
        ft.append(now_mono)
        it.append(float(res.inference_ms))
        with self._health_lock:
            self._stream_health[ctx.stream_id] = {
                "entries": int(tracker.entry_count),
                "exits": int(tracker.exit_count),
                "occupancy": int(counts.total),
            }
        if not st["cycle"].due(now_mono):
            return []

        fps = ((len(ft) - 1) / (ft[-1] - ft[0]) if len(ft) > 1 and ft[-1] > ft[0] else 0.0)
        mean_inference = math.fsum(it) / len(it)
        sopts = ctx.spec.options if isinstance(ctx.spec.options, dict) else {}
        frame_w = int(sopts.get("frame_width", self.options.get("frame_width", res.geom.src_w)))
        frame_h = int(sopts.get("frame_height", self.options.get("frame_height", res.geom.src_h)))
        payload = build_vision_payload(
            timestamp_ms=self._wall_ms(ctx, res), frame_id=st["frame_id"], fps=fps,
            inference_time_ms=mean_inference, zone=metrics.snapshot(), persons=persons,
            frame_width=frame_w, frame_height=frame_h,
            model_width=res.geom.model_w, model_height=res.geom.model_h, geom=res.geom,
        )
        payload["camera_id"] = ctx.stream_id
        payload["source_backend"] = self._resolve_source_backend(ctx)
        return [Outgoing(f"results/{ctx.stream_id}", payload, qos=0, retain=False)]

    def on_event(self, ctx: StreamContext, ev: Event) -> list[Outgoing]:
        return []

    def health(self) -> dict:
        with self._health_lock:
            vals = list(self._stream_health.values())
        return {
            "streams": len(vals),
            "entries": sum(v["entries"] for v in vals),
            "exits": sum(v["exits"] for v in vals),
            "occupancy": sum(v["occupancy"] for v in vals),
        }
