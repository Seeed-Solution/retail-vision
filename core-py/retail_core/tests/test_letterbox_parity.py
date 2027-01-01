"""Cross-package letterbox parity tests (migrated from vision_base).

Preserves ``test_center_matches_retail_letterbox_correction`` intact outside
``vision_base`` (keeping ``vision_base`` zero-import of ``retail_core``) and
verifies ``1920x1082 -> 640x640`` hand-calculated geom plus dual-path parity
between legacy ``retail_core`` and ``RetailApp``.
"""
from __future__ import annotations

import json
import pathlib
import random
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from retail_core.payload import build_vision_payload, letterbox_correction  # noqa: E402
from retail_core.tracker import DetectionBox, PersonTracker, TrackerConfig  # noqa: E402
from retail_core.vb_app import RetailApp  # noqa: E402
from retail_core.zone_metrics import ZoneMetrics  # noqa: E402
from vision_base.hooks import StreamContext  # noqa: E402
from vision_base.letterbox import box_to_source_norm, fit, to_source_norm  # noqa: E402
from vision_base.types import Detection, FrameResult, StreamSpec  # noqa: E402

FIXTURE = (
    pathlib.Path(__file__).resolve().parents[3]
    / "contracts" / "fixtures" / "vb" / "letterbox_cases.json"
)
assert FIXTURE.is_file(), f"missing shared fixture {FIXTURE}"
CASES = json.loads(FIXTURE.read_text())["cases"]


def test_center_matches_retail_letterbox_correction():
    for case in CASES:
        if case["align"] != "center" or "crop" in case:
            continue
        src_w, src_h = case["src"]
        model_w, model_h = case["model"]
        scale = min(model_w / src_w, model_h / src_h)
        if (src_w * scale) % 1 or (src_h * scale) % 1:
            continue
        rsx, rsy, rox, roy = letterbox_correction(src_w, src_h, model_w, model_h)
        geom = fit(src_w, src_h, model_w, model_h, "center")
        rng = random.Random(1)
        for _ in range(10):
            mx, my = rng.random(), rng.random()
            sx, sy = to_source_norm(geom, mx, my)
            ref_x = (mx - rox) / rsx
            ref_y = (my - roy) / rsy
            assert abs(sx - ref_x) <= 1e-6, (case, mx, sx, ref_x)
            assert abs(sy - ref_y) <= 1e-6, (case, my, sy, ref_y)


def test_non_integer_1920x1082_hand_calculated_geom_and_dual_path_parity():
    """1920x1082 -> 640x640 center: scale=1/3, sh=361, pad_y=139.

    Real geom maps canvas cy=0.5 to 50.2% (vs continuous 50.0%); running the
    same crossing/zone trajectory through legacy retail_core and RetailApp
    yields identical speed (>0), zone occupancy, and line counts.
    """
    geom = fit(1920, 1082, 640, 640, "center")
    assert abs(geom.scale - (1.0 / 3.0)) <= 1e-9
    assert geom.pad_x == 0.0 and geom.pad_y == 139.0

    rsx, rsy, rox, roy = letterbox_correction(1920, 1082, 640, 640)
    assert round(((0.5 - roy) / rsy) * 100.0, 1) == 50.0
    scx, scy, sw, sh = box_to_source_norm(geom, 0.5, 0.5, 0.2, 0.3)
    assert (round(scx * 100.0, 1), round(scy * 100.0, 1)) == (50.0, 50.2)
    assert (round(scx - sw / 2, 4), round(scy - sh / 2, 4), round(sw, 4), round(sh, 4)) == (
        0.4, 0.2357, 0.2, 0.5323)

    zone = [[0.2, 0.2], [0.8, 0.2], [0.8, 0.9], [0.2, 0.9]]
    line = {"a": [0.5, 0.0], "b": [0.5, 1.0], "ab_in": True}
    # Moves from outside zone (x=0.10) into zone and across x=0.5 line
    traj = [0.10, 0.22, 0.34, 0.45, 0.55, 0.58, 0.62, 0.66, 0.70, 0.74]

    # Legacy path
    zm = ZoneMetrics(60.0)
    tr = PersonTracker(TrackerConfig(frame_width=640, frame_height=640),
                       on_track_removed=zm.on_track_removed)
    tr.set_count_zone([(p[0], p[1]) for p in zone])
    tr.set_entry_line(tuple(line["a"]), tuple(line["b"]), True)
    legacy_out = []
    for i, x in enumerate(traj, 1):
        t = 1000.0 + i * 0.1
        ps = tr.update([DetectionBox(x, 0.5, 0.2, 0.3, 0.9)], t)
        zm.update(tr.state_counts(), tr.entry_count, tr.exit_count, t)
        legacy_out.append(build_vision_payload(
            int(t * 1000), i, 10.0, 10.0, zm.snapshot(), ps, 1920, 1082, 640, 640))

    # RetailApp path (fixed clock)
    class _Fixed(RetailApp):
        mono = 1000.0
        wall = 1_000_000
        def _mono_now(self, ctx, res): return self.mono
        def _wall_ms(self, ctx, res): return self.wall

    app = _Fixed()
    app.configure({"publish_hz": 100.0, "frame_width": 1920, "frame_height": 1082,
                   "count_zone": zone, "entry_line": line}, "dev1")
    ctx = StreamContext(0, StreamSpec("cam-a", "rtsp://x/a"), None)
    vb_out = []
    for i, x in enumerate(traj, 1):
        app.mono = 1000.0 + i * 0.1
        app.wall = int(app.mono * 1000)
        fr = FrameResult("cam-a", i, float(app.wall), geom,
                         [Detection(x, 0.5, 0.2, 0.3, 0.9, 0, 0)], 10.0, 0.1)
        vb_out.append(app.on_frame(ctx, fr)[0].payload)

    assert legacy_out[0]["zone"]["occupancy_count"] == 0  # started outside zone
    assert legacy_out[-1]["zone"]["entry_count"] == 1
    assert legacy_out[-1]["persons"][0]["velocity"]["speed_m_s"] > 0.0
    for leg, new in zip(legacy_out, vb_out):
        assert new["zone"] == leg["zone"]
        lp, np = leg["persons"][0], new["persons"][0]
        assert (np["track_id"], np["state"], np["dwell_duration"], np["cx_pct"],
                np["velocity"]) == (lp["track_id"], lp["state"],
                                    lp["dwell_duration"], lp["cx_pct"], lp["velocity"])
        assert lp["cy_pct"] == 50.0 and np["cy_pct"] == 50.2
        assert np["bbox"]["y"] == 0.2357 and np["bbox"]["h"] == 0.5323
