"""Closing or losing a stream while the decoder is blocked in read()."""
from __future__ import annotations

import pathlib
import socket
import subprocess
import sys
import threading
import time
import types

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from retail_core.native import NativeVideoSource  # noqa: E402
from retail_core.video import OpenCVFFmpeg  # noqa: E402

FRAME = np.zeros((4, 4, 3), np.uint8)


class Capture:
    """`script` gives one read per entry: ok flag, or seconds to block before a frame."""

    script: list = []
    made: list = []

    def __init__(self, _url, _api, params):
        self.params, self.reading, self.released_by = params, False, None
        self.crashed = False
        self.steps = list(type(self).script)
        type(self).made.append(self)

    def isOpened(self):
        return True

    def set(self, *_):
        return True

    def read(self):
        self.reading = True
        step = self.steps.pop(0) if self.steps else 0.01
        if step is not True and step is not False:
            time.sleep(step)
        self.reading = False
        return step is not False, FRAME

    def release(self):
        self.crashed |= self.reading  # what segfaults in FFmpeg
        self.released_by = threading.current_thread()


@pytest.fixture
def capture(monkeypatch):
    fake = types.SimpleNamespace(VideoCapture=Capture, CAP_FFMPEG=1900, CAP_PROP_BUFFERSIZE=38,
                                 CAP_PROP_OPEN_TIMEOUT_MSEC=53, CAP_PROP_READ_TIMEOUT_MSEC=54)
    monkeypatch.setitem(sys.modules, "cv2", fake)
    monkeypatch.setattr(OpenCVFFmpeg, "close_wait_s", 0.1)
    monkeypatch.setattr(Capture, "made", [])

    def configure(*script):
        monkeypatch.setattr(Capture, "script", list(script))
    return configure


def wait_for(condition, timeout=5.0):
    end = time.monotonic() + timeout
    while not condition() and time.monotonic() < end:
        time.sleep(0.01)
    assert condition()


def source(**kwargs):
    return OpenCVFFmpeg("rtsp://cam/1", native=True, reopen_delay_ms=50, **kwargs)


def test_close_during_a_blocked_read_leaves_the_release_to_the_reader(capture):
    capture(True, 0.6)
    video = source()
    assert video.read() is not None
    (cap,) = Capture.made
    wait_for(lambda: cap.reading)
    reader = video._thread
    video.close()
    assert cap.released_by is None  # close() gave up waiting and touched nothing
    wait_for(lambda: cap.released_by is not None)
    assert cap.released_by is reader and not cap.crashed
    wait_for(lambda: not reader.is_alive())


def test_restart_does_not_revive_the_blocked_reader(capture):
    capture(True, 0.6)
    video = source()
    video.read()
    old_cap = Capture.made[0]
    wait_for(lambda: old_cap.reading)
    old = video._thread
    video.close()
    capture()
    assert video.read() is not None  # a new reader with its own capture
    wait_for(lambda: not old.is_alive())
    assert len(Capture.made) == 2 and old_cap.released_by is old
    assert Capture.made[1].released_by is None and not Capture.made[1].crashed
    video.close()


def test_frames_buffered_before_a_long_silence_are_dropped(capture):
    capture(True, 0.5, True, True, True)
    video = source(stale_after_ms=200, read_timeout_ms=3000)
    assert video.read() is not None
    capture()
    assert video.read() is not None
    first, second = Capture.made
    assert first.steps == [True, True, True]  # not read, let alone shown
    assert first.released_by is not None and second.released_by is None
    video.close()


def test_waiting_for_the_first_keyframe_is_not_a_silence(capture):
    capture(0.5)
    video = source(stale_after_ms=200)
    assert video.read() is not None
    assert len(Capture.made) == 1
    video.close()


def test_network_streams_get_timeouts_and_files_none(capture):
    capture()
    for url, expected in (("rtsp://cam/1", [53, 15000, 54, 10000]), ("/clip.mp4", []), ("file:///clip.mp4", [])):
        video = OpenCVFFmpeg(url, native=True)
        video.read()
        video.close()
        assert Capture.made[-1].params == expected


def test_native_source_passes_the_stream_limits_on(capture):
    capture()
    custom = {"stream_open_timeout_ms": 7000, "stream_read_timeout_ms": 6000, "stale_after_ms": 3000}
    for limits, params, stale_after in (({}, [53, 15000, 54, 10000], 5.0), (custom, [53, 7000, 54, 6000], 3.0)):
        video = NativeVideoSource("rtsp://cam/1", decoder="cv2_ffmpeg", **limits)
        assert video.read() is not None
        video.close()
        assert Capture.made[-1].params == params
        assert video.active.stale_after == stale_after


REAL = """
import sys, time
from retail_core.video import OpenCVFFmpeg
OpenCVFFmpeg.close_wait_s = 0.1
video = OpenCVFFmpeg(sys.argv[1], native=True, stream_read_timeout_ms=1500)
assert video.read() is not None
time.sleep(0.7)
reader = video._thread
video.close()
assert reader.is_alive(), "the read was not blocked"
reader.join(10)
assert not reader.is_alive()
print("survived")
"""


def test_real_decoder_survives_close_on_a_silent_stream():
    cv2 = pytest.importorskip("cv2")
    jpeg = cv2.imencode(".jpg", np.random.default_rng(0).integers(0, 255, (120, 160, 3), np.uint8))[1].tobytes()
    part = b"--b\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n%s\r\n" % (len(jpeg), jpeg)
    done = threading.Event()

    def serve(listener):
        while not done.is_set():
            try:
                conn, _ = listener.accept()
            except OSError:
                return
            conn.recv(4096)
            conn.sendall(b"HTTP/1.0 200 OK\r\nContent-Type: multipart/x-mixed-replace; boundary=b\r\n\r\n" + part * 30)
            keep.append(conn)  # then silence, with the connection open

    keep: list = []
    with socket.create_server(("127.0.0.1", 0)) as listener:
        threading.Thread(target=serve, args=(listener,), daemon=True).start()
        run = subprocess.run([sys.executable, "-c", REAL, f"http://127.0.0.1:{listener.getsockname()[1]}/v.mjpg"],
                             cwd=pathlib.Path(__file__).resolve().parents[2], capture_output=True, text=True, timeout=60)
        done.set()
    assert run.returncode == 0 and "survived" in run.stdout, (run.returncode, run.stdout, run.stderr[-800:])
