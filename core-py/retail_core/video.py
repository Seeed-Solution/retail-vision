"""Shared GStreamer RTSP video I/O.

The pipeline shape (rtspsrc -> depay -> parse -> decoder -> RGB appsink) and
the software-decode fallback are identical on every platform; only the
hardware decoder element differs, so backends register theirs by name with
`register_source`. Rockchip's mppvideodec lives in video_mpp.py and registers
itself when imported.

Every source letterboxes to the model input by default. Two-stage models that
crop from the original picture use `retail_core.native` instead.

Adapted from the fall-detection RKNN runtime. The OpenCV/FFmpeg fallback of
that implementation was replaced by a GStreamer software path so the image
does not have to carry opencv-python-headless (~350 MB installed); the boards
used here have under 2 GB of free disk. The active backend is reported in
every published payload as `source_backend`, so a silent downgrade from
`gstreamer_mpp` to `gstreamer_soft` is visible in the MQTT stream itself.

A third backend, `cv2_ffmpeg`, exists for images whose OpenCV is built with
`GStreamer: NO` (the NVIDIA Jetson ultralytics images are), where neither
GStreamer path can be constructed at all. It is opt-in per config and imports
cv2 lazily, so nothing changes for the RK boards.
"""
from __future__ import annotations

import os
import re
import threading
import time
from urllib.parse import unquote

import numpy as np


def redact_url(url):
    """Reduce a stream URL to scheme and host.

    Cameras take credentials in the user info, the path or the query, and
    passwords may contain an unescaped "/" or "@". Only the host is kept, and
    not even that when it cannot be told apart from a password.
    """
    scheme, sep, rest = str(url).partition("://")
    if not sep:
        return str(url)
    authority, _, tail = rest.partition("/")
    if "@" in tail:
        return f"{scheme}://<redacted>"
    return f"{scheme}://{authority.rpartition('@')[2].partition('?')[0]}"


def scrub(text, url):
    """Remove the stream URL, any other URL and the credentials from a message."""
    url = str(url)
    text = str(text).replace(url, redact_url(url))
    text = re.sub(r"\w+://[^\s\"'<>]+", lambda m: redact_url(m.group()), text)
    user_info = url.partition("://")[2].rpartition("@")[0]
    password = user_info.partition(":")[2]
    for secret in (user_info, unquote(user_info), password, unquote(password)):
        if secret:
            text = text.replace(secret, "<redacted>")
    return text


def aspect_fit_geometry(source_w: int, source_h: int, size: int = 640):
    if source_w <= 0 or source_h <= 0 or size <= 0:
        raise ValueError("source dimensions and size must be positive")
    scale = min(size / source_w, size / source_h)
    scaled_w = int(round(source_w * scale))
    scaled_h = int(round(source_h * scale))
    return scaled_w, scaled_h, (size - scaled_w) // 2, (size - scaled_h) // 2


def pad_scaled_rgb(scaled: np.ndarray, size: int = 640, color: int = 114):
    if scaled.dtype != np.uint8 or scaled.ndim != 3 or scaled.shape[2] != 3:
        raise ValueError("scaled image must be HWC uint8 RGB")
    height, width = scaled.shape[:2]
    if width > size or height > size:
        raise ValueError("scaled image does not fit the letterbox canvas")
    left, top = (size - width) // 2, (size - height) // 2
    canvas = np.full((size, size, 3), color, dtype=np.uint8)
    canvas[top:top + height, left:left + width] = scaled
    return canvas


def copy_strided_rgb_to_letterbox(data, width: int, height: int, stride: int,
                                  size: int = 640, color: int = 114):
    """Copy mapped, potentially row-aligned RGB into an owned letterbox canvas."""
    if width <= 0 or height <= 0 or stride < width * 3:
        raise ValueError("invalid mapped RGB dimensions or stride")
    if len(data) < stride * height:
        raise ValueError("mapped RGB buffer is shorter than its negotiated layout")
    borrowed = np.ndarray((height, width, 3), dtype=np.uint8, buffer=data,
                          strides=(stride, 3, 1))
    return pad_scaled_rgb(borrowed, size, color)


def resize_nearest(image: np.ndarray, out_w: int, out_h: int):
    """NumPy nearest-neighbour resize; only used on the rare oversize path."""
    h, w = image.shape[:2]
    ys = (np.arange(out_h) * (h / out_h)).astype(np.int32).clip(0, h - 1)
    xs = (np.arange(out_w) * (w / out_w)).astype(np.int32).clip(0, w - 1)
    return image[ys][:, xs]


class _GstBase:
    reconnects = False      # a lost stream needs close() and a new start()

    def __init__(self, url, size=640, transport="tcp", codec="h264",
                 latency_ms=100, appsink_timeout_ms=2000, appsink_queue=3, **_):
        self.url = url
        self.size = int(size)
        self.transport = transport
        self.codec = str(codec).lower()
        self.latency_ms = int(latency_ms)
        self.timeout_ns = int(appsink_timeout_ms) * 1_000_000
        self.appsink_queue = max(1, int(appsink_queue))
        self.pipeline = self.sink = self.bus = None
        self.Gst = None
        self.GstVideo = None

    def _import_gi(self):
        try:
            import gi
            gi.require_version("Gst", "1.0")
            gi.require_version("GstRtsp", "1.0")
            gi.require_version("GstVideo", "1.0")
            from gi.repository import Gst, GstRtsp, GstVideo
        except Exception as exc:
            raise RuntimeError("PyGObject GStreamer bindings are unavailable") from exc
        if self.codec not in ("h264", "h265"):
            raise ValueError(f"unsupported RTSP codec: {self.codec}")
        Gst.init(None)
        self.Gst, self.GstVideo = Gst, GstVideo
        return Gst, GstRtsp

    def _make(self, factory, name):
        element = self.Gst.ElementFactory.make(factory, name)
        if element is None:
            raise RuntimeError(f"missing GStreamer element: {factory}")
        return element

    def _make_hw_parser(self, codec):
        """Parser that repeats SPS/PPS(/VPS) before every IDR.

        By default, sets carried only in the SDP are emitted once, so a hardware
        decoder that joins mid-GOP gets the next IDR without them.
        """
        parser = self._make(f"{codec}parse", "parser")
        parser.set_property("config-interval", -1)
        return parser

    def _configure_source(self, source, GstRtsp):
        source.set_property("location", self.url)
        source.set_property("latency", self.latency_ms)
        source.set_property("drop-on-latency", True)
        source.set_property("protocols",
                            GstRtsp.RTSPLowerTrans.TCP if self.transport == "tcp"
                            else GstRtsp.RTSPLowerTrans.UDP)

    def _configure_sink(self, sink):
        sink.set_property("sync", False)
        # Depth 1 means read() can only hand back the frame arriving next, so
        # any jitter costs a whole frame period. A small queue absorbs that for
        # at most a couple of frames of latency; drop=True keeps the reader on
        # recent frames.
        sink.set_property("max-buffers", self.appsink_queue)
        sink.set_property("drop", True)
        sink.set_property("emit-signals", False)

    def _bus_error(self):
        if self.bus is None:
            return None
        message = self.bus.pop_filtered(self.Gst.MessageType.ERROR | self.Gst.MessageType.EOS)
        if message is None:
            return None
        if message.type == self.Gst.MessageType.ERROR:
            error, debug = message.parse_error()
            return RuntimeError(scrub(f"{self.backend_name} error: {error}; {debug or ''}",
                                      self.url))
        return RuntimeError(f"{self.backend_name} stream reached EOS")

    def _pull(self):
        if self.pipeline is None:
            self.start()
        error = self._bus_error()
        if error:
            self.close()
            raise error
        sample = self.sink.emit("try-pull-sample", self.timeout_ns)
        if sample is None:
            error = self._bus_error()
            if error:
                self.close()
                raise error
            # A pull that simply timed out is not fatal. Tearing the pipeline
            # down here means the next read() rebuilds the RTSP connection from
            # scratch, which cannot finish inside one appsink timeout either --
            # that is how hardware decode never survives its own startup and
            # every deployment silently falls back to software.
            return None
        return sample

    def close(self):
        if self.pipeline is not None:
            self.pipeline.set_state(self.Gst.State.NULL)
        self.pipeline = self.sink = self.bus = None


class GStreamerSoftware(_GstBase):
    """CPU decode fallback: avdec_* + videoscale add-borders letterbox."""

    backend_name = "gstreamer_soft"

    def start(self):
        Gst, GstRtsp = self._import_gi()
        pipeline = Gst.Pipeline.new("retail-rtsp-soft")
        source = self._make("rtspsrc", "source")
        depay = self._make(f"rtp{self.codec}depay", "depay")
        parser = self._make(f"{self.codec}parse", "parser")
        decoder = self._make(f"avdec_{self.codec}", "decoder")
        convert = self._make("videoconvert", "convert")
        scale = self._make("videoscale", "scale")
        capsfilter = self._make("capsfilter", "rgb-caps")
        sink = self._make("appsink", "sink")
        self._configure_source(source, GstRtsp)
        scale.set_property("add-borders", True)
        capsfilter.set_property("caps", Gst.Caps.from_string(
            f"video/x-raw,format=RGB,width={self.size},height={self.size},"
            "pixel-aspect-ratio=1/1"))
        self._configure_sink(sink)
        chain = (source, depay, parser, decoder, convert, scale, capsfilter, sink)
        for element in chain:
            pipeline.add(element)
        previous = depay
        for element in (parser, decoder, convert, scale, capsfilter, sink):
            if not previous.link(element):
                raise RuntimeError(f"failed to link {previous.get_name()} -> {element.get_name()}")
            previous = element
        expected = self.codec.upper()

        def on_pad_added(_source, pad):
            caps = pad.get_current_caps() or pad.query_caps(None)
            structure = caps.get_structure(0) if caps and caps.get_size() else None
            if (structure and structure.get_string("media") == "video"
                    and structure.get_string("encoding-name") == expected):
                pad.link(depay.get_static_pad("sink"))

        source.connect("pad-added", on_pad_added)
        if pipeline.set_state(Gst.State.PLAYING) == Gst.StateChangeReturn.FAILURE:
            pipeline.set_state(Gst.State.NULL)
            raise RuntimeError("GStreamer software pipeline refused PLAYING state")
        self.pipeline, self.sink, self.bus = pipeline, sink, pipeline.get_bus()

    def read(self):
        sample = self._pull()
        if sample is None:
            return None
        sample_caps = sample.get_caps()
        caps = sample_caps.get_structure(0)
        width, height = int(caps.get_value("width")), int(caps.get_value("height"))
        buffer = sample.get_buffer()
        ok, mapped = buffer.map(self.Gst.MapFlags.READ)
        if not ok:
            raise RuntimeError("failed to map GStreamer appsink buffer")
        try:
            video_info = self.GstVideo.VideoInfo.new_from_caps(sample_caps)
            stride = int(video_info.stride[0])
            borrowed = np.ndarray((height, width, 3), dtype=np.uint8,
                                  buffer=mapped.data, strides=(stride, 3, 1))
            frame = np.ascontiguousarray(borrowed)
        finally:
            buffer.unmap(mapped)
        return frame


# Limits for network streams read through OpenCV/FFmpeg. Slow cameras need several
# seconds to answer, and after a short pause the running connection recovers faster
# than a new one, which has to wait for a keyframe again.
STREAM_OPEN_TIMEOUT_MS = 15000
STREAM_READ_TIMEOUT_MS = 10000
STALE_AFTER_MS = 5000


class OpenCVFFmpeg:
    """cv2.VideoCapture source for images without GStreamer in OpenCV.

    Two properties of `cv2.VideoCapture` shape this class:

    1. `read()` is not thread-safe. On the FFmpeg backend two concurrent reads
       trip `Assertion fctx->async_lock failed at libavcodec/pthread_frame.c:175`
       and abort the whole process -- not an exception, an abort. A single
       background thread therefore owns the capture object; `read()` only ever
       reads a frame the thread has already published.
    2. FFmpeg keeps an internal packet queue, so a consumer slower than the
       stream falls further behind forever. The background thread drains at
       source rate and keeps only the newest frame, so `read()` always returns
       current video and the queue never grows.

    Reconnects are handled inside the thread: a dead RTSP source makes `read()`
    return None (which the caller already treats as "retry later"), never an
    exception, so a network blip cannot turn into a container restart loop.

    The thread is also the only one that releases the capture. A read on a
    silent network stream blocks for up to `stream_read_timeout_ms`; releasing from
    `close()` meanwhile frees memory FFmpeg is still using and crashes the
    process. `close()` therefore only asks the thread to end.

    After a long block FFmpeg first hands out the packets it had buffered, which
    look like live video but are as old as the block. After more than
    `stale_after_ms` without data the capture is reopened instead.
    """

    backend_name = "cv2_ffmpeg"
    reconnects = True
    close_wait_s = 3.0

    def __init__(self, url, size=640, transport="tcp", read_timeout_ms=5000,
                 reopen_delay_ms=1000, read_failure_limit=10, native=False,
                 loop_file=False, stream_open_timeout_ms=STREAM_OPEN_TIMEOUT_MS,
                 stream_read_timeout_ms=STREAM_READ_TIMEOUT_MS,
                 stale_after_ms=STALE_AFTER_MS, **_):
        self.url = url
        self.size = int(size)
        self.native = bool(native)  # original-resolution BGR, no letterbox
        self.loop_file = bool(loop_file)
        self.opened = 0
        self.transport = str(transport).lower()
        self.read_timeout = max(0.05, int(read_timeout_ms) / 1000.0)
        self.reopen_delay = max(0.05, int(reopen_delay_ms) / 1000.0)
        self.read_failure_limit = max(1, int(read_failure_limit))
        self.live = "://" in self.url and not self.url.startswith("file://")
        self.stream_open_timeout_ms = int(stream_open_timeout_ms)
        self.stream_read_timeout_ms = int(stream_read_timeout_ms)
        self.stale_after = int(stale_after_ms) / 1000.0
        self._cv2 = None
        self._thread = None
        self._stop = threading.Event()  # one per thread: a restart cannot revive an old one
        self._cond = threading.Condition()
        self._frame = None
        self._seq = 0
        self._consumed = 0

    # -- lifecycle --------------------------------------------------------
    def start(self):
        import cv2  # lazy: the RK image does not carry OpenCV at all
        self._cv2 = cv2
        if self.url.startswith("rtsp://") and self.transport in ("tcp", "udp"):
            # Read by the FFmpeg backend when the capture is opened, so it has
            # to be in the environment before VideoCapture() is constructed.
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
                f"rtsp_transport;{self.transport}")
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._reader, args=(self._stop,),
                                        name=f"cv2-reader-{id(self):x}",
                                        daemon=True)
        self._thread.start()

    def close(self):
        self._stop.set()
        with self._cond:
            self._consumed = self._seq  # nothing from before close() is returned later
            self._cond.notify_all()
        thread, self._thread = self._thread, None
        if thread is not None:
            thread.join(timeout=self.close_wait_s)

    # -- background reader ------------------------------------------------
    def _open(self):
        cv2 = self._cv2
        timeouts = [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, self.stream_open_timeout_ms,
                    cv2.CAP_PROP_READ_TIMEOUT_MSEC, self.stream_read_timeout_ms] if self.live else []
        cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG, timeouts)
        if not cap.isOpened():
            cap.release()
            return None
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        return cap

    def _reader(self, stop):
        while not stop.is_set():
            cap = self._open()
            if cap is not None:
                self.opened += 1
                print(f"[video] cv2_ffmpeg opened {redact_url(self.url)}", flush=True)
                try:
                    reason = self._read_until_lost(cap, stop)
                finally:
                    cap.release()
                if reason:
                    print(f"[video] cv2_ffmpeg reopening: {reason}", flush=True)
            stop.wait(self.reopen_delay)

    def _read_until_lost(self, cap, stop):
        """Publish frames until `stop` (returns None) or until the capture has to be reopened."""
        failures, delivered = 0, False
        while not stop.is_set():
            started = time.monotonic()
            ok, frame = cap.read()
            blocked = time.monotonic() - started
            # Before the first frame a wait is normal: the decoder needs a keyframe.
            if self.live and delivered and blocked > self.stale_after:
                return f"no data for {blocked:.1f} s"
            if not ok or frame is None:
                failures += 1
                if self.loop_file and failures == 1:
                    cap.set(self._cv2.CAP_PROP_POS_FRAMES, 0)
                elif failures >= self.read_failure_limit:
                    return f"{failures} failed reads"
                continue
            failures, delivered = 0, True
            if not self.native:
                frame = self._letterbox(frame)
            with self._cond:
                if stop.is_set():
                    return None
                self._frame = frame
                self._seq += 1
                self._cond.notify_all()
        return None

    def _letterbox(self, bgr):
        """BGR frame of any size -> owned RGB letterbox canvas of self.size."""
        cv2 = self._cv2
        height, width = bgr.shape[:2]
        scaled_w, scaled_h, _, _ = aspect_fit_geometry(width, height, self.size)
        interpolation = cv2.INTER_AREA if scaled_w < width else cv2.INTER_LINEAR
        scaled = cv2.resize(bgr, (scaled_w, scaled_h), interpolation=interpolation)
        return pad_scaled_rgb(cv2.cvtColor(scaled, cv2.COLOR_BGR2RGB), self.size)

    # -- consumer ---------------------------------------------------------
    def read(self):
        if self._thread is None:
            self.start()
        deadline = time.monotonic() + self.read_timeout
        with self._cond:
            while self._seq == self._consumed:
                remaining = deadline - time.monotonic()
                if remaining <= 0 or self._stop.is_set():
                    return None
                self._cond.wait(remaining)
            self._consumed = self._seq
            return self._frame


class FallbackVideoSource:
    """Chooses the decoder at startup, then keeps it across stream outages.

    Until the first frame a failure means the decoder may not work here, so the
    fallback is tried and, without one, the error ends the process. After that a
    failure means the stream was lost: the same decoder is reopened until frames
    return, and the caller keeps its counts.
    """

    def __init__(self, primary, fallback=None, strict=False, failure_limit=3):
        self.primary = primary
        self.fallback = fallback
        self.strict = strict
        self.failure_limit = max(1, int(failure_limit))
        self.active = primary
        self.failures = 0
        self.delivered = False
        self.lost = False

    @property
    def active_backend(self):
        return self.active.backend_name

    def _switch(self, exc):
        if self.strict or self.fallback is None or self.active is self.fallback:
            raise exc
        self.active.close()
        self.active = self.fallback
        self.failures = 0
        print(f"[video] primary failed, switching to {self.active_backend}: {exc}", flush=True)

    def _fail(self, exc):
        if not self.delivered:
            self._switch(exc)
            return
        self.failures = 0
        self.active.close()
        if not self.lost:
            self.lost = True
            print(f"[video] stream lost, reconnecting with {self.active_backend}: {exc}", flush=True)

    def read(self):
        try:
            frame = self.active.read()
        except Exception as exc:
            self._fail(exc)
            return None
        if frame is not None:
            self.failures = 0
            self.delivered = True
            if self.lost:
                self.lost = False
                print(f"[video] stream back on {self.active_backend}", flush=True)
            return frame
        self.failures += 1
        if self.failures >= self.failure_limit and not self.active.reconnects:
            self._fail(RuntimeError(f"{self.active_backend} returned no frame {self.failures} times"))
        return None

    def close(self):
        self.active.close()
        if self.fallback is not None and self.fallback is not self.active:
            self.fallback.close()


_SOURCES = {}


def register_source(name, cls):
    """Backends register their hardware decoder implementation by name."""
    _SOURCES[name] = cls


def available_sources():
    return sorted(_SOURCES)


def create_video_source(stream, config, size):
    video = dict(config.get("video", {}))
    video.update(stream.get("video", {}))
    backend = str(video.get("backend", "gstreamer_mpp"))
    strict = bool(video.get("strict", False))
    fallback_name = str(video.get("fallback", "gstreamer_soft"))
    if backend not in _SOURCES:
        raise ValueError(f"unsupported video backend: {backend} "
                         f"(registered: {available_sources()})")
    if fallback_name not in ("none", "gstreamer_soft"):
        raise ValueError(f"unsupported video fallback: {fallback_name}")
    kwargs = dict(url=stream["rtsp_url"], size=size,
                  transport=stream.get("transport", "tcp"), **video)
    for key in ("backend", "strict", "fallback", "failure_limit"):
        kwargs.pop(key, None)
    primary = _SOURCES[backend](**kwargs)
    fallback = None
    if backend != "gstreamer_soft" and fallback_name == "gstreamer_soft":
        fallback = GStreamerSoftware(**kwargs)
    return FallbackVideoSource(primary, fallback, strict,
                               int(video.get("failure_limit", 3)))


def validate_backend_config(config):
    """Constructors are intentionally not started during config validation."""
    dummy = {"id": "validate", "rtsp_url": "rtsp://127.0.0.1/validate"}
    create_video_source(dummy, config, int(config.get("input_size", 640))).close()


register_source("gstreamer_soft", GStreamerSoftware)
register_source("cv2_ffmpeg", OpenCVFFmpeg)
