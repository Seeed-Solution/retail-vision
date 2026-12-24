"""LineCounter runs the vb line_cross fixtures; the tracker adds confirmation."""
from __future__ import annotations

import json
import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from retail_core import DetectionBox, PersonTracker  # noqa: E402
from retail_core.line_counter import LineCounter  # noqa: E402

FIXTURES = (pathlib.Path(__file__).resolve().parents[3]
            / "contracts" / "fixtures" / "vb" / "analyzers")
OWN = pathlib.Path(__file__).parent / "fixtures"


@pytest.mark.parametrize("path", [*sorted(FIXTURES.glob("line_cross_*.json")),
                                  *sorted(OWN.glob("line_confirm_*.json"))],
                         ids=lambda p: p.stem)
def test_line_cross_fixture(path):
    data = json.loads(path.read_text())
    config = dict(data["config"])
    (line,) = config.pop("lines")
    counter = LineCounter(line["a"], line["b"], **config)
    events = []
    for frame in data["frames"]:
        now = frame["t"]
        for tr in frame["tracks"]:
            lost_s = now - tr["last_seen"] if tr["misses"] else 0.0
            direction = counter.update(
                tr["track_id"], tr["cx"] + tr.get("vx", 0.0) * lost_s,
                tr["cy"] + tr["h"] / 2 + tr.get("vy", 0.0) * lost_s, now)
            if direction:
                events.append((frame["seq"], tr["track_id"],
                               "forward" if direction > 0 else "backward"))
        for tid in frame.get("removed", []):
            counter.remove(tid, now)
    assert events == [(e["seq"], e["track_id"], e["fields"]["direction"])
                      for e in data["expect_events"]]


def walk(foot_y, ab_in=True):
    """Counts for one person whose feet are at foot_y[i] on frame i, 15 fps; None is a miss.

    The line runs left to right across the frame at y = 0.6, so its left side is below it.
    """
    tracker = PersonTracker()
    tracker.set_entry_line((0.1, 0.6), (0.9, 0.6), ab_in)
    for i, y in enumerate(foot_y):
        boxes = [] if y is None else [DetectionBox(0.5, y - 0.2, 0.12, 0.4, 0.9)]
        tracker.update(boxes, 1 + i / 15)
    return tracker.entry_count, tracker.exit_count


UP = [0.75 - 0.01 * i for i in range(30)]


def test_direction_matches_the_cpp_trackers():
    assert walk(UP) == (1, 0)
    assert walk(UP, ab_in=False) == (0, 1)
    assert walk(UP[::-1]) == (0, 1)


def test_person_standing_on_the_line_is_not_counted_again():
    assert walk(UP[:15] + [0.6 + 0.03 * (-1) ** i for i in range(60)] + UP[15:]) == (1, 0)


def test_box_cut_short_for_two_frames_is_not_a_crossing():
    assert walk([0.7] * 10 + [0.55] * 2 + [0.7] * 20) == (0, 0)


def test_person_hidden_while_crossing_is_counted():
    assert walk(UP[:12] + [None] * 8 + UP[20:]) == (1, 0)
