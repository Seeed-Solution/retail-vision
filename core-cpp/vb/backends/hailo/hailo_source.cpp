// Hailo frame source: fall's GStreamer pipeline as a §6.1 FrameSource
// (spec BASE-1 §M2.3) + W1-1c programmatic controlled file:// loop via
// filesrc(/proc/self/fd/N) ! decodebin (no gst_parse_launch for file://).
#include "hailo_source.h"

#include <gst/app/gstappsink.h>
#include <gst/gst.h>
#include <gst/video/video.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <utility>

#include "runtime_config.h"
#include "sources/demux_bridge_gst.h"
#include "sources/file_url.h"
#include "sources/gst_offline_util.h"
#include "sources/gst_source.h"

namespace vb {
namespace hailo_source {

bool validate_source_url(const std::string& url, std::string& err) {
    err.clear();
    if (url.rfind("test://", 0) == 0) return true;
    if (is_file_uri_prefix(url)) {
        return validate_controlled_file_url(url, err);
    }
    const bool uri = url.rfind("rtsp://", 0) == 0 || url.rfind("rtsps://", 0) == 0 ||
                     url.rfind("http://", 0) == 0 || url.rfind("https://", 0) == 0;
    if (!uri) {
        err = "hailo source: url must start with rtsp://, rtsps://, file:///, "
              "http(s):// or test://";
        return false;
    }
    for (char c : url) {
        if (c == '!' || c == '"' || c == '\'' || c == '`' || c == ';' ||
            c == '\\' || c == '\n' || c == '\r' || c == ' ' || c == '\t') {
            err = "hailo source: url contains a character the launch-string "
                  "composition forbids (! \" ' ` ; \\ whitespace)";
            return false;
        }
    }
    return true;
}

std::string pipeline_prefix(const std::string& url, const RtspSettings& rtsp) {
    std::ostringstream q;
    if (url.rfind("test://", 0) == 0)
        q << "videotestsrc is-live=true pattern=ball ! video/x-raw,framerate=30/1 ";
    else if (url.rfind("file://", 0) == 0)
        q << "uridecodebin uri=\"" << url << "\" ";
    else
        q << "rtspsrc location=\"" << url << "\" latency=" << rtsp.latency_ms
          << " protocols=tcp" << (rtsp.drop_on_latency ? " drop-on-latency=true" : "")
          << " ! " << vb::hailo_config::rtspDepayChain(rtsp.codec) << " ";
    q << "! videoconvert ! videoscale ! video/x-raw,format=RGB,width=640,height=640 ";
    return q.str();
}

}  // namespace hailo_source

namespace {

double now_ms_epoch() {
    using namespace std::chrono;
    return duration<double, std::milli>(system_clock::now().time_since_epoch()).count();
}

struct HailoPadClosure {
    std::shared_ptr<DemuxBridgeCore> bridge;
};

void destroy_hailo_pad_closure(gpointer data, GClosure* /*closure*/) {
    delete static_cast<HailoPadClosure*>(data);
}

void on_hailo_decode_pad_added(GstElement* /*decode*/, GstPad* pad, gpointer user_data) {
    auto* cl = static_cast<HailoPadClosure*>(user_data);
    if (!cl || !cl->bridge) return;
    DemuxBridgeCore::PadEntryGuard guard(*cl->bridge);
    if (!guard.enter()) return;

    GstCaps* caps = gst_pad_get_current_caps(pad);
    if (!caps) caps = gst_pad_query_caps(pad, nullptr);
    bool video = false;
    if (caps && !gst_caps_is_empty(caps) && !gst_caps_is_any(caps) &&
        gst_caps_get_size(caps) > 0) {
        const char* name = gst_structure_get_name(gst_caps_get_structure(caps, 0));
        video = name != nullptr && g_str_has_prefix(name, "video/");
    }
    if (caps) gst_caps_unref(caps);
    if (!video) return;

    GstElement* target = nullptr;
    {
        std::lock_guard<std::mutex> lk(cl->bridge->mu);
        if (cl->bridge->closing || !cl->bridge->decoder_ptr) return;
        target = GST_ELEMENT(gst_object_ref(GST_OBJECT(cl->bridge->decoder_ptr)));
    }
    GstPad* sinkpad = gst_element_get_static_pad(target, "sink");
    if (sinkpad) {
        if (!gst_pad_is_linked(sinkpad)) gst_pad_link(pad, sinkpad);
        gst_object_unref(sinkpad);
    }
    gst_object_unref(target);
}

class HailoSource : public FrameSource {
public:
    HailoSource(StreamSpec spec, hailo_source::RtspSettings rtsp)
        : spec_(std::move(spec)),
          rtsp_(std::move(rtsp)),
          is_file_(is_file_uri_prefix(spec_.url)),
          ctl_(&shutdown_requested_) {}
    ~HailoSource() override { shutdown(); }

    bool preflight(std::string& err) {
        if (!hailo_source::validate_source_url(spec_.url, err)) return false;
        try {
            hailo_source::RtspSettings probe = rtsp_;
            probe.validate();
        } catch (const std::exception& e) {
            err = std::string("hailo source: ") + e.what();
            return false;
        }
        return true;
    }

    bool open(std::string& err) override {
        return open_until(steady_now_s() + kGstOpenTimeoutS, err, nullptr);
    }

    bool open_until(double deadline_mono_s, std::string& err,
                    bool* non_retryable = nullptr) override {
        auto build_fn = [&](std::string& berr, bool* bnr) -> std::shared_ptr<DemuxGstSession> {
            return is_file_ ? build_file_session(berr, bnr) : build_live_session(berr);
        };
        auto step_fn = [](const std::shared_ptr<DemuxGstSession>& s, int slice_ms,
                          std::string& serr) {
            return step_gst_session_start(s, slice_ms, serr);
        };
        auto td_fn = [](const std::shared_ptr<DemuxGstSession>& s) {
            return teardown_gst_session(s);
        };
        return ctl_.open_until(deadline_mono_s, build_fn, step_fn, td_fn, err, non_retryable);
    }

    int read(FrameBuf& out, int timeout_ms) override {
        auto sess = ctl_.acquire_for_read();
        if (!sess) return kReadError;
        GstElement* sink = nullptr;
        GstElement* pipeline = nullptr;
        const GstAcquireStatus as = sess->acquire_elements(sink, pipeline);
        if (as == GstAcquireStatus::Eof) return kReadEof;
        if (as != GstAcquireStatus::Ok) return kReadError;
        const GstClockTime ns =
            (timeout_ms == 0) ? 0
                              : static_cast<GstClockTime>(timeout_ms > 0 ? timeout_ms : 1000) *
                                    GST_MSECOND;
        GstSample* sample = gst_app_sink_try_pull_sample(GST_APP_SINK(sink), ns);
        if (!sample) {
            return handle_gst_empty_sample(sess, sink, pipeline, is_file_, timeout_ms);
        }

        GstCaps* caps = gst_sample_get_caps(sample);
        GstVideoInfo info;
        if (!caps || !gst_video_info_from_caps(&info, caps)) {
            gst_sample_unref(sample);
            gst_object_unref(sink);
            gst_object_unref(pipeline);
            return kReadError;
        }
        GstBuffer* buf = gst_sample_get_buffer(sample);
        GstVideoFrame frame;
        if (!buf || !gst_video_frame_map(&frame, &info, buf, GST_MAP_READ)) {
            gst_sample_unref(sample);
            gst_object_unref(sink);
            gst_object_unref(pipeline);
            return kReadError;
        }
        const int w = static_cast<int>(GST_VIDEO_INFO_WIDTH(&info));
        const int h = static_cast<int>(GST_VIDEO_INFO_HEIGHT(&info));
        const int src_stride = GST_VIDEO_FRAME_PLANE_STRIDE(&frame, 0);
        bool size_ok = w > 0 && h > 0 && w <= kGstMaxDim && h <= kGstMaxDim &&
                       src_stride >= w * 3;
        size_t row = 0, need = 0;
        if (size_ok) {
            row = static_cast<size_t>(w) * 3;
            size_ok = row != 0 && static_cast<size_t>(h) <= kGstMaxFrameBytes / row;
            if (size_ok) need = row * static_cast<size_t>(h);
        }
        if (!size_ok || need > kGstMaxFrameBytes) {
            gst_video_frame_unmap(&frame);
            gst_sample_unref(sample);
            gst_object_unref(sink);
            gst_object_unref(pipeline);
            return kReadError;
        }
        auto pixels = std::make_shared<std::vector<uint8_t>>(need);
        for (int y = 0; y < h; ++y) {
            std::memcpy(pixels->data() + static_cast<size_t>(y) * row,
                        reinterpret_cast<const uint8_t*>(GST_VIDEO_FRAME_PLANE_DATA(&frame, 0)) +
                            static_cast<size_t>(y) * static_cast<size_t>(src_stride),
                        row);
        }
        const double now_mono = steady_now_s();
        if (is_file_) {
            record_file_frame_end(sess, now_mono, buf, &info);
        }
        gst_video_frame_unmap(&frame);
        gst_sample_unref(sample);
        gst_object_unref(sink);
        gst_object_unref(pipeline);

        out.stream_index = 0;
        out.seq = next_seq_.fetch_add(1, std::memory_order_relaxed);
        out.wall_ms = now_ms_epoch();
        out.t_mono_s = now_mono;
        out.w = w;
        out.h = h;
        out.stride = static_cast<int32_t>(row);
        out.fmt = PixFmt::RGB888;
        out.mem = Mem::Host;
        out.host = pixels->data();
        out.full_host = out.host;
        out.full_stride = out.stride;
        out.full_w = w;
        out.full_h = h;
        out.hold = pixels;
        return kReadFrame;
    }

    void close() override {
        ctl_.close_impl(false, [](const std::shared_ptr<DemuxGstSession>& s) {
            return teardown_gst_session(s);
        });
    }

    void shutdown() override {
        ctl_.close_impl(true, [](const std::shared_ptr<DemuxGstSession>& s) {
            return teardown_gst_session(s);
        });
    }

    const char* decode_path() const override {
        return (!is_file_ && rtsp_.codec == "h265") ? "hw" : "sw";
    }

private:
    std::shared_ptr<DemuxGstSession> build_file_session(std::string& err, bool* non_retryable) {
        ValidatedFileSource vf;
        if (!open_controlled_file(spec_.url, vf, err)) {
            if (non_retryable) *non_retryable = true;
            return nullptr;
        }
        const char* factories[6] = {"filesrc", "decodebin", "videoconvert",
                                    "videoscale", "capsfilter", "appsink"};
        GstElement* els[6] = {};
        for (int i = 0; i < 6; ++i) {
            els[i] = gst_element_factory_make(factories[i], nullptr);
            if (!els[i]) {
                err = std::string("hailo source: GStreamer element unavailable: ") + factories[i];
                for (GstElement* e : els)
                    if (e) gst_object_unref(e);
                return nullptr;
            }
        }
        GstElement* fsrc = els[0];
        GstElement* decode = els[1];
        GstElement* conv = els[2];
        GstElement* scale = els[3];
        GstElement* capsf = els[4];
        GstElement* sink = els[5];

        g_object_set(fsrc, "location", vf.proc_fd_path.c_str(), nullptr);
        g_object_set(decode, "expose-all-streams", FALSE, nullptr);
        GstCaps* caps = gst_caps_new_simple(
            "video/x-raw", "format", G_TYPE_STRING, "RGB",
            "width", G_TYPE_INT, 640, "height", G_TYPE_INT, 640, nullptr);
        g_object_set(capsf, "caps", caps, nullptr);
        gst_caps_unref(caps);
        g_object_set(sink, "max-buffers", 2u, "drop", TRUE, "sync", TRUE,
                     "max-lateness", static_cast<gint64>(-1), "emit-signals", FALSE, nullptr);

        GstElement* pl = gst_pipeline_new("vb-hailo-file-source");
        if (!pl) {
            err = "hailo source: gst_pipeline_new failed";
            for (GstElement* e : els) gst_object_unref(e);
            return nullptr;
        }
        gst_bin_add_many(GST_BIN(pl), fsrc, decode, conv, scale, capsf, sink, nullptr);
        if (!gst_element_link(fsrc, decode) || !gst_element_link(conv, scale) ||
            !gst_element_link(scale, capsf) || !gst_element_link(capsf, sink)) {
            err = "hailo source: failed to link controlled file pipeline";
            gst_element_set_state(pl, GST_STATE_NULL);
            gst_object_unref(pl);
            return nullptr;
        }

        auto sess = std::make_shared<DemuxGstSession>();
        sess->pipeline = pl;
        sess->demux = GST_ELEMENT(gst_object_ref(decode));
        sess->decoder = GST_ELEMENT(gst_object_ref(conv));
        sess->sink = GST_ELEMENT(gst_object_ref(sink));
        sess->file_fd = std::move(vf.read_fd);
        {
            std::lock_guard<std::mutex> lk(sess->bridge->mu);
            sess->bridge->pipeline_ptr = pl;
            sess->bridge->decoder_ptr = conv;
        }
        auto* cl = new HailoPadClosure{sess->bridge};
        sess->pad_added_id = g_signal_connect_data(
            decode, "pad-added", G_CALLBACK(on_hailo_decode_pad_added),
            cl, destroy_hailo_pad_closure, static_cast<GConnectFlags>(0));
        return sess;
    }

    std::shared_ptr<DemuxGstSession> build_live_session(std::string& err) {
        if (rtsp_.codec == "h265") {
            ::setenv("GST_GL_PLATFORM", "egl", 0);
            ::setenv("GST_GL_WINDOW", "surfaceless", 0);
            ::setenv("GST_GL_API", "gles2", 0);
        }
        const std::string desc = hailo_source::pipeline_prefix(spec_.url, rtsp_) +
                                 "! appsink name=sink max-buffers=2 drop=true "
                                 "sync=false emit-signals=true";
        GError* e = nullptr;
        GstElement* pl = gst_parse_launch(desc.c_str(), &e);
        if (!pl) {
            err = std::string("hailo source: pipeline creation failed: ") +
                  (e ? e->message : "unknown error");
            if (e) g_error_free(e);
            return nullptr;
        }
        if (e) g_error_free(e);
        GstElement* sink = gst_bin_get_by_name(GST_BIN(pl), "sink");
        if (!sink) {
            err = "hailo source: appsink missing from the pipeline";
            gst_element_set_state(pl, GST_STATE_NULL);
            gst_object_unref(pl);
            return nullptr;
        }
        auto sess = std::make_shared<DemuxGstSession>();
        sess->pipeline = pl;
        sess->sink = sink;
        return sess;
    }

    StreamSpec spec_;
    hailo_source::RtspSettings rtsp_;
    bool is_file_ = false;
    SessionController<DemuxGstSession> ctl_;
    std::atomic<uint64_t> next_seq_{0};
};

struct GstInit {
    GstInit() { gst_init(nullptr, nullptr); }
};

}  // namespace

std::unique_ptr<FrameSource> make_hailo_source(const StreamSpec& s,
                                               const hailo_source::RtspSettings& rtsp,
                                               std::string& err) {
    static GstInit init;
    err.clear();
    auto src = std::make_unique<HailoSource>(s, rtsp);
    if (!src->preflight(err)) return nullptr;
    return src;
}

namespace {
int py_round_int(float v) {
    const float f = std::floor(v), r = v - f;
    return r > 0.5f ? static_cast<int>(f) + 1 : (r < 0.5f ? static_cast<int>(f) : ((static_cast<int>(f) % 2 == 0) ? static_cast<int>(f) : static_cast<int>(f) + 1));
}
std::shared_ptr<std::vector<uint8_t>> letterbox_rgb_u8(const uint8_t* src, int sw, int sh, int stride, const LetterboxGeom& g) {
    const int mw = g.model_w, mh = g.model_h, iw0 = static_cast<int>(g.pad_x), ih0 = static_cast<int>(g.pad_y);
    const int iw = py_round_int(static_cast<float>(sw) * g.scale), ih = py_round_int(static_cast<float>(sh) * g.scale);
    auto out = std::make_shared<std::vector<uint8_t>>(static_cast<size_t>(mw) * mh * 3, static_cast<uint8_t>(114));
    for (int y = ih0; y < std::min(mh, ih0 + ih); ++y) {
        if (y < 0) continue;
        const float sy = (y - ih0 + 0.5f) / g.scale - 0.5f;
        int y0 = static_cast<int>(std::floor(sy)); float fy = sy - y0;
        if (y0 < 0) { y0 = 0; fy = 0.0f; } else if (y0 > sh - 1) { y0 = sh - 1; fy = 0.0f; }
        const int y1 = std::min(y0 + 1, sh - 1); uint8_t* drow = out->data() + static_cast<size_t>(y) * mw * 3;
        for (int x = iw0; x < std::min(mw, iw0 + iw); ++x) {
            if (x < 0) continue;
            const float sx = (x - iw0 + 0.5f) / g.scale - 0.5f;
            int x0 = static_cast<int>(std::floor(sx)); float fx = sx - x0;
            if (x0 < 0) { x0 = 0; fx = 0.0f; } else if (x0 > sw - 1) { x0 = sw - 1; fx = 0.0f; }
            const int x1 = std::min(x0 + 1, sw - 1);
            const uint8_t *p00 = src + static_cast<size_t>(y0) * stride + x0 * 3, *p01 = src + static_cast<size_t>(y0) * stride + x1 * 3;
            const uint8_t *p10 = src + static_cast<size_t>(y1) * stride + x0 * 3, *p11 = src + static_cast<size_t>(y1) * stride + x1 * 3;
            for (int c = 0; c < 3; ++c) {
                const float v = (p00[c] * (1.0f - fx) + p01[c] * fx) * (1.0f - fy) + (p10[c] * (1.0f - fx) + p11[c] * fx) * fy;
                drow[x * 3 + c] = static_cast<uint8_t>(std::clamp<long>(std::lround(v), 0, 255));
            }
        }
    }
    return out;
}
class HailoOfflineSource final : public GstOfflineBase {
public:
    bool build(const OfflineSourceSpec& spec, std::string& err) {
        if (spec.model_w <= 0 || spec.model_h <= 0 || spec.model_w > kGstMaxDim || spec.model_h > kGstMaxDim) { err = "hailo offline source requires positive model_w/model_h"; return false; }
        model_w_ = spec.model_w; model_h_ = spec.model_h;
        GstElement* e[5] = {};
        if (!(e[0] = gst_offline_make_file_src(spec.in_fd, err))) return false;
        const char* nm[4] = {"decodebin", "videoconvert", "capsfilter", "appsink"};
        for (int i = 0; i < 4; ++i) if (!(e[i + 1] = gst_element_factory_make(nm[i], nullptr))) {
            err = std::string("GStreamer element unavailable: ") + nm[i]; for (GstElement* x : e) if (x) gst_object_unref(x); return false;
        }
        GstCaps* oc = gst_caps_new_simple("video/x-raw", "format", G_TYPE_STRING, "RGB", "pixel-aspect-ratio", GST_TYPE_FRACTION, 1, 1,
                                          "width", GST_TYPE_INT_RANGE, 1, kGstMaxDim, "height", GST_TYPE_INT_RANGE, 1, kGstMaxDim, nullptr);
        g_object_set(e[3], "caps", oc, nullptr); gst_caps_unref(oc);
        g_object_set(e[4], "drop", FALSE, "max-buffers", 2u, "sync", FALSE, "emit-signals", FALSE, nullptr);
        if (!(pipeline_ = gst_pipeline_new("vb-offline-hailo"))) { err = "gst_pipeline_new failed"; for (GstElement* x : e) gst_object_unref(x); return false; }
        gst_bin_add_many(GST_BIN(pipeline_), e[0], e[1], e[2], e[3], e[4], nullptr);
        if (!gst_element_link(e[0], e[1]) || !gst_element_link_many(e[2], e[3], e[4], nullptr)) { err = "failed to link hailo offline pipeline"; close(); return false; }
        sink_ = GST_ELEMENT(gst_object_ref(e[4]));
        pad_state_ = std::make_shared<PadState>(); pad_state_->pipeline = pipeline_; pad_state_->video_target = e[2];
        if (!gst_offline_connect_demux(pad_state_, e[1], false)) { err = "signal connect failed"; close(); return false; }
        in_fd_ = spec.in_fd; return true;  // single-owner takeover only after full pipeline build succeeds
    }
    const char* decode_path() const override { return "sw"; }
protected:
    bool extract_sample(GstSample* s, uint64_t pidx, int64_t prev_pts, OfflineFrame& out, std::string& err) override {
        GstCaps* caps = gst_sample_get_caps(s); GstVideoInfo vi{};
        if (!caps || !gst_video_info_from_caps(&vi, caps)) { err = "hailo offline: invalid sample caps"; return false; }
        if (vi.par_n != 1 || vi.par_d != 1) { err = "hailo offline: non-square pixel-aspect-ratio"; return false; }
        OfflineFrame raw;
        if (!gst_offline_extract_rgb(s, pidx, prev_pts, raw, err)) return false;
        const LetterboxGeom g = LetterboxGeom::fit(raw.orig_w, raw.orig_h, model_w_, model_h_, Align::Center);
        if (py_round_int(static_cast<float>(raw.orig_w) * g.scale) < 1 || py_round_int(static_cast<float>(raw.orig_h) * g.scale) < 1) {
            err = "hailo offline: scaled letterbox dimension collapsed to 0"; return false;
        }
        auto lb = letterbox_rgb_u8(raw.buf.host, raw.orig_w, raw.orig_h, raw.buf.stride, g);
        out = OfflineFrame{}; out.orig_w = raw.orig_w; out.orig_h = raw.orig_h;
        out.media_pts_ns = raw.media_pts_ns; out.presentation_index = pidx;
        out.buf.seq = pidx; out.buf.w = out.buf.full_w = model_w_; out.buf.h = out.buf.full_h = model_h_;
        out.buf.stride = out.buf.full_stride = model_w_ * 3; out.buf.fmt = PixFmt::RGB888; out.buf.mem = Mem::Host;
        out.buf.host = out.buf.full_host = lb->data(); out.buf.hold = std::move(lb);
        out.buf.letterboxed = true; out.buf.geom = g; return true;
    }
private:
    int model_w_ = 0, model_h_ = 0;
};
}  // namespace
std::unique_ptr<OfflineSource> make_hailo_offline_source(const OfflineSourceSpec& s, std::string& err) {
    static GstInit init; auto src = std::make_unique<HailoOfflineSource>(); if (!src->build(s, err)) { src->close(); return nullptr; } return src;
}

}  // namespace vb
