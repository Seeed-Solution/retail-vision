"""An outage must not end the process, change the decoder or lose the counts."""
from __future__ import annotations

import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from retail_core import DetectionBox, PersonTracker  # noqa: E402
from retail_core.video import FallbackVideoSource  # noqa: E402


class Source:
    """Replays a script: "f" is a frame, "." a timeout, "x" an error."""

    def __init__(self, name, script, reconnects=False):
        self.backend_name, self.script, self.reconnects = name, list(script), reconnects
        self.closed = 0

    def read(self):
        step = self.script.pop(0)
        if step == "x":
            raise RuntimeError("bus error")
        return "frame" if step == "f" else None

    def close(self):
        self.closed += 1


def drain(video, reads):
    return "".join("f" if video.read() else "." for _ in range(reads))


def test_outage_reopens_the_same_decoder():
    primary = Source("hw", "ff....x..ff")
    video = FallbackVideoSource(primary, Source("soft", ""))
    assert drain(video, 11) == "ff.......ff"
    assert video.active is primary
    assert primary.closed == 2


@pytest.mark.parametrize("strict", [True, False])
def test_outage_without_a_fallback_does_not_raise(strict):
    video = FallbackVideoSource(Source("hw", "f" + "x" * 20 + "f"), strict=strict)
    assert drain(video, 22) == "f" + "." * 20 + "f"


def test_source_that_reconnects_itself_is_left_alone():
    source = Source("cv2", "." * 5 + "f" + "." * 20 + "f", reconnects=True)
    assert drain(FallbackVideoSource(source), 27).count("f") == 2
    assert source.closed == 0


def test_decoder_that_never_delivers_still_fails():
    video = FallbackVideoSource(Source("hw", "x"), Source("soft", "..."))
    assert drain(video, 3) == "..."
    assert video.active_backend == "soft"
    with pytest.raises(RuntimeError):
        video.read()


def test_people_from_before_an_outage_are_not_continued():
    tracker, person = PersonTracker(), [DetectionBox(0.5, 0.5, 0.1, 0.4, 0.9)]
    for i in range(30):
        tracker.update(person, 1 + i / 15)
    (after,) = tracker.update(person, 600.0)
    assert after.track_id == 1 and after.dwell_duration_sec == 0.0
    assert tracker.entry_count == 2
