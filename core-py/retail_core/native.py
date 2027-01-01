"""Original-resolution frames for applications that crop and run a second model.

The sources in video.py scale to the detector input, which is right for a
single-stage detector and wrong for OCR or face attributes: the second model
needs the pixels the scale threw away. `NativeVideoSource` returns the newest
frame as an owned BGR array at the resolution of the stream.

Decoding is Rockchip MPP when the board offers it, OpenCV/FFmpeg otherwise.
Needs OpenCV; the hardware path also needs PyGObject, the GStreamer RTP and
parser plugins, and mppvideodec.
"""
from __future__ import annotations

import os
import time

import numpy as np

from .video import (STALE_AFTER_MS, STREAM_OPEN_TIMEOUT_MS, STREAM_READ_TIMEOUT_MS,
                    OpenCVFFmpeg, _GstBase, scrub)

MPP_DEVICE = "/dev/mpp_service"
DECODERS = ("auto", "gstreamer_mpp", "cv2_ffmpeg")


def nv12_to_bgr(data, width, height, strides, offsets):
    """Convert mapped, possibly row-aligned NV12 into an owned BGR array."""
    import cv2

    y = np.ndarray((height, width), np.uint8, data, offsets[0], (strides[0], 1))
    uv = np.ndarray(((height + 1) // 2, (width + 1) // 2, 2), np.uint8, data,
                    offsets[1], (strides[1], 2, 1))
    return cv2.cvtColorTwoPlane(y, uv, cv2.COLOR_YUV2BGR_NV12)


class GStreamerMPPNative(_GstBase):
    """RTSP H.264/H.265 -> mppvideodec -> NV12 appsink holding one frame.

    The decoder keeps up with the stream inside GStreamer; only frames that are
    actually read are converted to BGR. No RGA is involved.
    """

    backend_name = "gstreamer_mpp"

    def __init__(self, url, transport="tcp", read_timeout_ms=1000):
        super().__init__(url, transport=transport, appsink_queue=1,
                         appsink_timeout_ms=read_timeout_ms)
        self.encoded = False    # the stream format or data reached the decoder
        self.delivered = False  # a decoded frame came out
        self.unsupported = None

    def start(self):
        Gst, GstRtsp = self._import_gi()
        self.encoded = self.delivered = False
        self.unsupported = None
        pipeline = Gst.Pipeline.new("native-rtsp-mpp")
        source = self._make("rtspsrc", "source")
        decoder = self._make("mppvideodec", "decoder")
        capsfilter = self._make("capsfilter", "nv12-caps")
        sink = self._make("appsink", "sink")
        self._configure_source(source, GstRtsp)
        capsfilter.set_property("caps", Gst.Caps.from_string("video/x-raw,format=NV12"))
        self._configure_sink(sink)
        for element in (source, decoder, capsfilter, sink):
            pipeline.add(element)
        if not (decoder.link(capsfilter) and capsfilter.link(sink)):
            raise RuntimeError("failed to link the MPP pipeline")

        # Caps count as data: a decoder that fails to initialise rejects them, so
        # it never sees a buffer.
        def on_encoded(_pad, info):
            event = info.get_event()
            if event is not None and event.type != Gst.EventType.CAPS:
                return Gst.PadProbeReturn.OK
            self.encoded = True
            return Gst.PadProbeReturn.REMOVE

        decoder.get_static_pad("sink").add_probe(
            Gst.PadProbeType.BUFFER | Gst.PadProbeType.EVENT_DOWNSTREAM, on_encoded)

        def on_pad_added(_source, pad):
            caps = pad.get_current_caps() or pad.query_caps(None)
            structure = caps.get_structure(0) if caps and caps.get_size() else None
            if structure is None or structure.get_string("media") != "video":
                return
            codec = str(structure.get_string("encoding-name")).lower()
            if codec not in ("h264", "h265"):
                self.unsupported = f"no hardware path for RTSP codec {codec}"
                return
            try:
                depay = self._make(f"rtp{codec}depay", "depay")
                parser = self._make_hw_parser(codec)
            except RuntimeError as exc:
                self.unsupported = str(exc)
                return
            pipeline.add(depay)
            pipeline.add(parser)
            if not (depay.link(parser) and parser.link(decoder)):
                self.unsupported = f"failed to link the {codec} parser"
                return
            parser.sync_state_with_parent()
            depay.sync_state_with_parent()
            pad.link(depay.get_static_pad("sink"))

        source.connect("pad-added", on_pad_added)
        self.pipeline, self.sink, self.bus = pipeline, sink, pipeline.get_bus()
        if pipeline.set_state(Gst.State.PLAYING) == Gst.StateChangeReturn.FAILURE:
            error = self._bus_error()
            self.close()
            raise error or RuntimeError("MPP pipeline refused PLAYING state")

    def read(self):
        sample = self._pull()
        if sample is None:
            return None
        caps = sample.get_caps()
        info = self.GstVideo.VideoInfo.new_from_caps(caps)
        buffer = sample.get_buffer()
        # MPP aligns rows and planes; the caps alone describe a packed layout.
        layout = self.GstVideo.buffer_get_video_meta(buffer) or info
        ok, mapped = buffer.map(self.Gst.MapFlags.READ)
        if not ok:
            raise RuntimeError("failed to map GStreamer appsink buffer")
        try:
            frame = nv12_to_bgr(mapped.data, info.width, info.height,
                                layout.stride, layout.offset)
        finally:
            buffer.unmap(mapped)
        self.delivered = True
        return frame


class NativeVideoSource:
    """Newest original-resolution BGR frame, with reconnect and decoder fallback.

    Call `read()` from one thread. It waits up to `read_timeout_ms` and returns
    None when there is no new frame, so a frame is never returned twice.

    A lost stream and a decoder that does not work are handled differently. A
    lost stream is reopened with the same decoder, waiting 1 s and doubling to
    15 s. Hardware decode is given up, until the process restarts, only when it
    cannot start or when data reached it twice without a frame coming out.

    `stream_open_timeout_ms`, `stream_read_timeout_ms` and `stale_after_ms` apply
    to software decoding of network streams, see `OpenCVFFmpeg`.
    """

    def __init__(self, url, decoder="auto", transport="tcp", loop_file=False,
                 read_timeout_ms=1000, stall_ms=5000, reconnect_max_ms=15000,
                 stream_open_timeout_ms=STREAM_OPEN_TIMEOUT_MS,
                 stream_read_timeout_ms=STREAM_READ_TIMEOUT_MS,
                 stale_after_ms=STALE_AFTER_MS):
        if decoder not in DECODERS:
            raise ValueError(f"unsupported decoder: {decoder} (expected one of {DECODERS})")
        self.url = str(url)
        self.read_timeout = int(read_timeout_ms) / 1000.0
        self.stall = int(stall_ms) / 1000.0
        self.reconnect_max = int(reconnect_max_ms) / 1000.0
        self.fallback_reason = None
        self.resolution = None
        self._reconnects = 0
        self._backoff = 1.0
        self._retry_at = 0.0
        self._decode_failures = 0
        self._last_frame = None
        self._progress = time.monotonic()
        self._software = OpenCVFFmpeg(self.url, transport=transport, native=True,
                                      loop_file=loop_file, read_failure_limit=1,
                                      read_timeout_ms=read_timeout_ms,
                                      stream_open_timeout_ms=stream_open_timeout_ms,
                                      stream_read_timeout_ms=stream_read_timeout_ms,
                                      stale_after_ms=stale_after_ms)
        self._hardware = None
        if decoder != "cv2_ffmpeg":
            if not self.url.startswith(("rtsp://", "rtsps://")):
                self.fallback_reason = "hardware decode is only used for RTSP"
            elif decoder == "auto" and not os.path.exists(MPP_DEVICE):
                self.fallback_reason = f"{MPP_DEVICE} is not available"
            else:
                self._hardware = GStreamerMPPNative(self.url, transport, read_timeout_ms)

    @property
    def active(self):
        return self._hardware or self._software

    def status(self):
        now = time.monotonic()
        reconnects = self._reconnects + max(0, self._software.opened - 1)
        return {
            "decoder": self.active.backend_name,
            "hardware": self._hardware is not None,
            "fallback_reason": self.fallback_reason,
            "connected": self._last_frame is not None and now - self._last_frame < self.stall,
            "resolution": self.resolution,
            "reconnects": reconnects,
        }

    def read(self):
        frame = self._software.read() if self._hardware is None else self._read_hardware()
        if frame is not None:
            self._last_frame = self._progress = time.monotonic()
            self._backoff = 1.0
            self._decode_failures = 0
            self.resolution = [int(frame.shape[1]), int(frame.shape[0])]
        return frame

    def close(self):
        if self._hardware is not None:
            self._hardware.close()
        self._software.close()

    def _read_hardware(self):
        source = self._hardware
        if source.pipeline is None:
            wait = self._retry_at - time.monotonic()
            if wait > 0:
                time.sleep(min(wait, self.read_timeout))
                return None
            self._progress = time.monotonic()
            try:
                source.start()
            except Exception as exc:
                self._use_software(exc)
                return None
        try:
            frame = source.read()
        except Exception as exc:
            self._pipeline_failed(exc)
            return None
        if frame is None and (source.unsupported
                              or time.monotonic() - self._progress > self.stall):
            self._pipeline_failed(f"no frame for {self.stall:g} s")
        return frame

    def _pipeline_failed(self, reason):
        source = self._hardware
        source.close()
        if source.unsupported:
            self._use_software(source.unsupported)
            return
        if source.encoded and not source.delivered:
            self._decode_failures += 1
            if self._decode_failures >= 2:
                self._use_software(reason)
                return
        self._reconnects += 1
        self._retry_at = time.monotonic() + self._backoff
        self._log(f"stream lost, reopening in {self._backoff:g} s: {reason}")
        self._backoff = min(self._backoff * 2, self.reconnect_max)

    def _use_software(self, reason):
        self._hardware.close()
        self._hardware = None
        self.fallback_reason = scrub(reason, self.url)
        self._log(f"hardware decode unavailable, using {self._software.backend_name}: "
                  f"{self.fallback_reason}")

    def _log(self, text):
        print(f"[video] {scrub(text, self.url)}", flush=True)
