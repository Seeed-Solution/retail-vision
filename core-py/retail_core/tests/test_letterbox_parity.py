"""Cross-package letterbox parity tests (migrated from vision_base).

Preserves ``test_center_matches_retail_letterbox_correction`` intact outside
``vision_base`` (keeping ``vision_base`` zero-import of ``retail_core``).
"""
from __future__ import annotations

import json
import pathlib
import random
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from retail_core.payload import letterbox_correction  # noqa: E402
from vision_base.letterbox import fit, to_source_norm  # noqa: E402

FIXTURE = (
    pathlib.Path(__file__).resolve().parents[3]
    / "contracts" / "fixtures" / "vb" / "letterbox_cases.json"
)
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
