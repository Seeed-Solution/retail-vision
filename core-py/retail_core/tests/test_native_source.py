"""NativeVideoSource: original pixels, reconnect versus decoder fallback."""
import subprocess
import sys

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from retail_core import native
from retail_core.video import OpenCVFFmpeg, redact_url, scrub


class FakeMpp:
    """Plays one scripted pipeline per start()."""

    backend_name = "gstreamer_mpp"
    script = []

    def __init__(self, *_args):
        self.pipeline = None
        self.encoded = self.delivered = False
        self.unsupported = None
        self.runs = list(self.script)

    def start(self):
        run = self.runs.pop(0)
        if isinstance(run, Exception):
            raise run
        self.encoded, self.frames = run
        self.frames = list(self.frames)
        self.delivered = False
        self.pipeline = object()

    def read(self):
        if not self.frames:
            raise RuntimeError("stream reached EOS")
        self.delivered = True
        return self.frames.pop(0)

    def close(self):
        self.pipeline = None


FRAME = np.zeros((1080, 1920, 3), np.uint8)


@pytest.fixture
def mpp(monkeypatch):
    def build(*script):
        monkeypatch.setattr(FakeMpp, "script", script)
        monkeypatch.setattr(native, "GStreamerMPPNative", FakeMpp)
        monkeypatch.setattr(native.time, "sleep", lambda _s: None)
        source = native.NativeVideoSource("rtsp://user:secret@cam/1", decoder="gstreamer_mpp")
        monkeypatch.setattr(source._software, "read", lambda: None)
        return source
    return build


def pump(source, count):
    frames = []
    for _ in range(count):
        source._retry_at = 0.0
        frames.append(source.read())
    return frames


def test_lost_stream_reconnects_on_hardware(mpp):
    source = mpp((True, [FRAME]), (False, []), (False, []), (True, [FRAME]))
    frames = pump(source, 5)
    assert [f is not None for f in frames] == [True, False, False, False, True]
    status = source.status()
    assert status["hardware"] and status["decoder"] == "gstreamer_mpp"
    assert status["reconnects"] == 3 and status["resolution"] == [1920, 1080]


def test_missing_plugin_falls_back_at_once(mpp):
    source = mpp(RuntimeError("missing GStreamer element: mppvideodec"))
    assert source.read() is None
    status = source.status()
    assert status["decoder"] == "cv2_ffmpeg" and not status["hardware"]
    assert "mppvideodec" in status["fallback_reason"]


def test_decoder_without_output_falls_back_after_two_attempts(mpp):
    source = mpp((True, []), (True, []))
    source.read()
    assert source.status()["hardware"]
    pump(source, 1)
    assert not source.status()["hardware"]


URLS = [
    "rtsp://admin:s3cret@127.0.0.1:9/live",
    "rtsp://admin:s3cret%21@127.0.0.1:9/live",
    "rtsp://admin:x/s3cret@127.0.0.1:9/live",
    "rtsp://admin:x@s3cret@127.0.0.1:9/live",
    "rtsp://127.0.0.1:9/user=admin&password=s3cret&channel=1",
    "rtsp://127.0.0.1:9/live?password=s3cret",
    "rtsp://127.0.0.1:9?password=s3cret",
]


@pytest.mark.parametrize("url", URLS)
def test_messages_carry_no_credentials(url):
    assert "s3cret" not in redact_url(url)
    decoded = url.replace("%21", "!")
    assert "s3cret" not in scrub(f"cannot open '{url}' ({decoded})", url)


@pytest.mark.parametrize("url", URLS)
def test_failed_streams_leak_nothing(mpp, monkeypatch, capfd, url):
    """Status, our log and OpenCV's own stderr, for a camera that is down."""
    source = mpp(RuntimeError(f"cannot open {url}"))
    source.url = url
    source.read()
    monkeypatch.undo()
    reader = native.NativeVideoSource(url, decoder="cv2_ffmpeg", read_timeout_ms=300)
    try:
        reader.read()
    finally:
        reader.close()
    out, err = capfd.readouterr()
    assert "hardware decode unavailable" in out
    assert "s3cret" not in out + err + str(source.status()) + str(reader.status())


def test_bare_credentials_are_removed():
    text = scrub("401 for admin:s3cret! (s3cret!)", "rtsp://admin:s3cret%21@cam/live")
    assert "s3cret" not in text


def test_host_is_kept_for_diagnosis():
    assert redact_url("rtsp://admin:s3cret@cam:554/live") == "rtsp://cam:554"
    assert redact_url("/videos/clip.mp4") == "/videos/clip.mp4"


def test_auto_reports_why_software_is_used(monkeypatch):
    monkeypatch.setattr(native.os.path, "exists", lambda _p: False)
    status = native.NativeVideoSource("rtsp://cam/1").status()
    assert status["decoder"] == "cv2_ffmpeg"
    assert native.MPP_DEVICE in status["fallback_reason"]


def test_nv12_respects_row_and_plane_alignment():
    width, height, stride, rows = 6, 4, 16, 8
    data = np.full(stride * rows * 3 // 2, 255, np.uint8)
    y = np.arange(width * height, dtype=np.uint8).reshape(height, width) + 60
    for row in range(height):
        data[row * stride:row * stride + width] = y[row]
    for row in range(height // 2):
        start = stride * (rows + row)
        data[start:start + width] = 128
    frame = native.nv12_to_bgr(data.tobytes(), width, height, (stride, stride),
                               (0, stride * rows))
    packed = np.concatenate([y.reshape(-1), np.full(width * height // 2, 128, np.uint8)])
    expected = cv2.cvtColor(packed.reshape(height * 3 // 2, width), cv2.COLOR_YUV2BGR_NV12)
    assert np.array_equal(frame, expected)


@pytest.fixture
def clip(tmp_path):
    path = str(tmp_path / "clip.avi")
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 25, (320, 180))
    if not writer.isOpened():
        pytest.skip("OpenCV has no MJPG writer")
    for _ in range(5):
        writer.write(np.full((180, 320, 3), (200, 40, 20), np.uint8))
    writer.release()
    return path


def test_file_loops_at_original_resolution(clip):
    source = native.NativeVideoSource(clip, loop_file=True)
    try:
        frames = [source.read() for _ in range(12)]
        assert all(f is not None and f.shape == (180, 320, 3) for f in frames)
        assert frames[0][90, 160, 0] > frames[0][90, 160, 2]  # BGR order kept
        assert source.status()["reconnects"] == 0
    finally:
        source.close()


def test_default_output_is_still_the_rgb_letterbox(clip):
    source = OpenCVFFmpeg(clip, size=64)
    try:
        frame = source.read()
        assert frame.shape == (64, 64, 3)
        assert frame[32, 32, 2] > frame[32, 32, 0]
        assert tuple(frame[0, 0]) == (114, 114, 114)
    finally:
        source.close()


def test_import_needs_neither_opencv_nor_gstreamer():
    code = ("import sys; sys.modules['cv2'] = sys.modules['gi'] = None; "
            "import retail_core.native, retail_core.video_mpp, retail_core.video as v; "
            "assert 'gstreamer_mpp' in v.available_sources()")
    subprocess.run([sys.executable, "-c", code], check=True)
