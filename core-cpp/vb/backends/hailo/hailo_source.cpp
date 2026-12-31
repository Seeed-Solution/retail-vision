// Hailo frame source: fall's GStreamer pipeline as a §6.1 FrameSource
// (spec BASE-1 §M2.3). Pipeline shape from fall main.cpp pipelinePrefix /
// sharedPipeline (origin/main@eb72e1e); read loop modelled on the M1.9
// generic source (try_pull_sample, EOS-vs-timeout disambiguation, row-wise
// copy into a tightly packed RGB buffer).
#include "hailo_source.h"

#include <gst/app/gstappsink.h>
#include <gst/gst.h>
#include <gst/video/video.h>

#include <chrono>
#include <cstdio>
#include <cstring>
#include <deque>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <utility>

#include "runtime_config.h"
#include "sources/gst_offline_util.h"
#include "sources/gst_source.h"

namespace vb {
namespace hailo_source {

bool validate_source_url(const std::string& url, std::string& err) {
    if (url.rfind("test://", 0) == 0) return true;
    const bool uri = url.rfind("rtsp://", 0) == 0 || url.rfind("rtsps://", 0) == 0 ||
                     url.rfind("file://", 0) == 0 || url.rfind("http://", 0) == 0 ||
                     url.rfind("https://", 0) == 0;
    if (!uri) {
        err = "hailo source: url must start with rtsp://, rtsps://, file://, "
              "http(s):// or test://";
        return false;
    }
    // Composed into a gst_parse_launch string: reject launch-syntax and
    // whitespace characters. (fall composes the same string without this
    // check; the base refuses instead of trusting the config source.)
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
        q << "uridecodebin uri=\"" << url << "\" ! videorate ! video/x-raw,framerate=15/1 ";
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

double now_s() {
    using namespace std::chrono;
    return duration_cast<duration<double>>(steady_clock::now().time_since_epoch()).count();
}

class HailoSource : public FrameSource {
public:
    HailoSource(StreamSpec spec, hailo_source::RtspSettings rtsp)
        : spec_(std::move(spec)), rtsp_(std::move(rtsp)) {}
    ~HailoSource() override { close(); }

    // Validate URL/settings and construct the GStreamer pipeline without
    // transitioning to PLAYING; Runtime::add_stream_locked manages open()
    // under active_source and open_timeout_s (M2).
    bool preflight(std::string& err) {
        std::lock_guard<std::mutex> lk(mu_);
        return build_locked(err);
    }

    bool open(std::string& err) override {
        std::lock_guard<std::mutex> lk(mu_);
        if (playing_) return true;
        if (!pipeline_ && !build_locked(err)) return false;
        if (gst_element_set_state(pipeline_, GST_STATE_PLAYING) ==
            GST_STATE_CHANGE_FAILURE) {
            err = "hailo source: pipeline failed to start";
            close_locked();
            return false;
        }
        playing_ = true;
        next_seq_ = 0;
        eos_ = false;
        return true;
    }

    int read(FrameBuf& out, int timeout_ms) override {
        GstElement* sink = nullptr;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (!playing_ || !pipeline_ || !sink_) return -1;
            // Hold a reference across the pull: close() may unref sink_ from
            // another thread while we are blocked in try_pull_sample().
            sink = GST_ELEMENT(gst_object_ref(sink_));
        }
        GstSample* sample = gst_app_sink_try_pull_sample(
            GST_APP_SINK(sink), (timeout_ms > 0 ? timeout_ms : 1000) * GST_MSECOND);
        if (!sample) {
            // try_pull_sample returns NULL immediately once the appsink is EOS
            // with its queue drained; ask the sink directly so stream end is
            // reported the moment it is true (M1.9 review finding).
            const bool sink_eos = gst_app_sink_is_eos(GST_APP_SINK(sink));
            gst_object_unref(sink);
            std::lock_guard<std::mutex> lk(mu_);
            if (!pipeline_) return -1;
            if (eos_) return -1;
            GstBus* bus = gst_element_get_bus(pipeline_);
            int rc = sink_eos ? -1 : 0;
            if (bus) {
                GstMessage* msg;
                while ((msg = gst_bus_pop(bus)) != nullptr) {
                    if (GST_MESSAGE_TYPE(msg) == GST_MESSAGE_EOS ||
                        GST_MESSAGE_TYPE(msg) == GST_MESSAGE_ERROR) {
                        if (GST_MESSAGE_TYPE(msg) == GST_MESSAGE_ERROR) {
                            GError* e = nullptr;
                            gchar* dbg = nullptr;
                            gst_message_parse_error(msg, &e, &dbg);
                            std::fprintf(stderr, "hailo source: pipeline error: %s (%s)\n",
                                         e ? e->message : "?", dbg ? dbg : "");
                            if (e) g_error_free(e);
                            g_free(dbg);
                        }
                        rc = -1;
                        eos_ = true;
                    }
                    gst_message_unref(msg);
                }
                gst_object_unref(bus);
            }
            return rc;
        }

        GstCaps* caps = gst_sample_get_caps(sample);
        GstVideoInfo info;
        if (!caps || !gst_video_info_from_caps(&info, caps)) {
            gst_sample_unref(sample);
            gst_object_unref(sink);
            return -1;
        }
        GstBuffer* buf = gst_sample_get_buffer(sample);
        GstVideoFrame frame;
        if (!buf || !gst_video_frame_map(&frame, &info, buf, GST_MAP_READ)) {
            gst_sample_unref(sample);
            gst_object_unref(sink);
            return -1;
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
            return -1;
        }
        // The model canvas is fixed by the caps (640x640 RGB); rows are still
        // copied individually because videoconvert may pad the row stride.
        auto pixels = std::make_shared<std::vector<uint8_t>>(need);
        for (int y = 0; y < h; ++y) {
            std::memcpy(pixels->data() + static_cast<size_t>(y) * row,
                        reinterpret_cast<const uint8_t*>(GST_VIDEO_FRAME_PLANE_DATA(&frame, 0)) +
                            static_cast<size_t>(y) * static_cast<size_t>(src_stride),
                        row);
        }
        gst_video_frame_unmap(&frame);
        gst_sample_unref(sample);
        gst_object_unref(sink);

        uint64_t seq;
        {
            std::lock_guard<std::mutex> lk(mu_);
            seq = next_seq_++;
        }
        out.stream_index = 0;
        out.seq = seq;
        out.wall_ms = now_ms_epoch();
        out.t_mono_s = now_s();
        out.w = w;
        out.h = h;
        out.stride = static_cast<int32_t>(row);
        out.fmt = PixFmt::RGB888;
        out.mem = Mem::Host;
        out.host = pixels->data();
        out.full_w = w;
        out.full_h = h;
        out.hold = pixels;
        return 1;
    }

    void close() override {
        std::lock_guard<std::mutex> lk(mu_);
        close_locked();
    }

    const char* decode_path() const override {
        // h265 pins the stateless V4L2 decoder + GL convert/scale (Pi 5 has
        // HEVC hardware only); everything else decodes in software.
        return rtsp_.codec == "h265" ? "hw" : "sw";
    }

private:
    bool build_locked(std::string& err) {
        if (pipeline_) return true;
        if (!hailo_source::validate_source_url(spec_.url, err)) return false;
        try {
            hailo_source::RtspSettings probe = rtsp_;  // validate() throws
            probe.validate();
        } catch (const std::exception& e) {
            err = std::string("hailo source: ") + e.what();
            return false;
        }
        if (rtsp_.codec == "h265") {
            // fall main.cpp: pin the GL backend for gldownload before the
            // pipeline is created; do not overwrite caller-set values.
            ::setenv("GST_GL_PLATFORM", "egl", 0);
            ::setenv("GST_GL_WINDOW", "surfaceless", 0);
            ::setenv("GST_GL_API", "gles2", 0);
        }
        const std::string desc = hailo_source::pipeline_prefix(spec_.url, rtsp_) +
                                 "! appsink name=sink max-buffers=2 drop=true "
                                 "sync=false emit-signals=true";
        GError* e = nullptr;
        pipeline_ = gst_parse_launch(desc.c_str(), &e);
        if (!pipeline_) {
            err = std::string("hailo source: pipeline creation failed: ") +
                  (e ? e->message : "unknown error");
            if (e) g_error_free(e);
            return false;
        }
        sink_ = gst_bin_get_by_name(GST_BIN(pipeline_), "sink");
        if (!sink_) {
            err = "hailo source: appsink missing from the pipeline";
            close_locked();
            return false;
        }
        return true;
    }

    void close_locked() {
        if (sink_) {
            gst_object_unref(sink_);
            sink_ = nullptr;
        }
        if (pipeline_) {
            gst_element_set_state(pipeline_, GST_STATE_NULL);
            gst_object_unref(pipeline_);
            pipeline_ = nullptr;
        }
        playing_ = false;
    }

    StreamSpec spec_;
    hailo_source::RtspSettings rtsp_;
    std::mutex mu_;
    GstElement* pipeline_ = nullptr;
    GstElement* sink_ = nullptr;
    bool playing_ = false;
    bool eos_ = false;
    uint64_t next_seq_ = 0;
};

struct GstInit {
    GstInit() { gst_init(nullptr, nullptr); }
};

}  // namespace

std::unique_ptr<FrameSource> make_hailo_source(const StreamSpec& s,
                                               const hailo_source::RtspSettings& rtsp,
                                               std::string& err) {
    static GstInit init;  // idempotent
    err.clear();
    auto src = std::make_unique<HailoSource>(s, rtsp);
    // Preflight only: validate URL/settings and instantiate GStreamer elements
    // without entering PLAYING; Runtime owns open() under deadline/cancel (M2).
    if (!src->preflight(err)) return nullptr;
    return src;
}

namespace {
constexpr size_t kHailoMetaQueueMax = 16;
struct HailoPreScaleMeta { int64_t pts_ns = -1; int32_t pre_w = 0, pre_h = 0; };
struct HailoMetaQueue { std::mutex mu; std::deque<HailoPreScaleMeta> entries; };
void set_pad_fatal(const std::shared_ptr<PadState>& st, const std::string& msg) {
    std::lock_guard<std::mutex> lk(st->pad_mu); if (st->fatal_err.empty()) st->fatal_err = msg; st->cv.notify_all();
}
GstPadProbeReturn hailo_prescale_probe(GstPad* pad, GstPadProbeInfo* info, gpointer ud) {
    auto st = *static_cast<std::shared_ptr<PadState>*>(ud); PadCallbackGuard guard(st); if (!guard) return GST_PAD_PROBE_OK;
    auto* hq = static_cast<HailoMetaQueue*>(st->extra.get()); if (!hq) return GST_PAD_PROBE_OK;
    if (info->type & GST_PAD_PROBE_TYPE_EVENT_DOWNSTREAM) {
        if (GstEvent* ev = GST_PAD_PROBE_INFO_EVENT(info); ev && GST_EVENT_TYPE(ev) == GST_EVENT_FLUSH_START) {
            std::lock_guard<std::mutex> lk(hq->mu); hq->entries.clear();
        }
        return GST_PAD_PROBE_OK;
    }
    if (!(info->type & GST_PAD_PROBE_TYPE_BUFFER)) return GST_PAD_PROBE_OK;
    GstBuffer* buf = GST_PAD_PROBE_INFO_BUFFER(info); GstCaps* caps = gst_pad_get_current_caps(pad); GstVideoInfo vi{};
    const bool caps_ok = caps && gst_video_info_from_caps(&vi, caps); if (caps) gst_caps_unref(caps);
    if (!buf || !caps_ok) { set_pad_fatal(st, "hailo offline: invalid pre-scale buffer or caps"); return GST_PAD_PROBE_DROP; }
    if (vi.par_n != 1 || vi.par_d != 1) { set_pad_fatal(st, "hailo offline: non-square pixel-aspect-ratio"); return GST_PAD_PROBE_DROP; }
    const int32_t pw = static_cast<int32_t>(GST_VIDEO_INFO_WIDTH(&vi)), ph = static_cast<int32_t>(GST_VIDEO_INFO_HEIGHT(&vi));
    if (pw <= 0 || ph <= 0 || pw > kGstMaxDim || ph > kGstMaxDim) { set_pad_fatal(st, "hailo offline: pre-scale dimensions out of bounds"); return GST_PAD_PROBE_DROP; }
    int64_t pts_ns = -1; std::string perr;
    if (!gst_offline_check_pts(buf, -1, pts_ns, perr)) { set_pad_fatal(st, "hailo offline: " + perr); return GST_PAD_PROBE_DROP; }
    std::lock_guard<std::mutex> lk(hq->mu);
    if (hq->entries.size() >= kHailoMetaQueueMax) { set_pad_fatal(st, "hailo offline: pre-scale metadata queue overflow"); return GST_PAD_PROBE_DROP; }
    hq->entries.push_back({pts_ns, pw, ph}); return GST_PAD_PROBE_OK;
}
class HailoOfflineSource final : public GstOfflineBase {
public:
    bool build(const OfflineSourceSpec& spec, std::string& err) {
        if (spec.in_fd < 0) { err = "hailo offline source requires pre-opened regular fd"; return false; }
        if (spec.model_w <= 0 || spec.model_h <= 0 || spec.model_w > kGstMaxDim || spec.model_h > kGstMaxDim) { err = "hailo offline source requires positive model_w/model_h"; return false; }
        model_w_ = spec.model_w; model_h_ = spec.model_h;
        const char* nm[7] = {"fdsrc", "decodebin", "videoconvert", "capsfilter", "videoscale", "capsfilter", "appsink"}; GstElement* e[7] = {};
        for (int i = 0; i < 7; ++i) if (!(e[i] = gst_element_factory_make(nm[i], nullptr))) {
            err = std::string("GStreamer element unavailable: ") + nm[i]; for (GstElement* x : e) if (x) gst_object_unref(x); return false;
        }
        g_object_set(e[0], "fd", spec.in_fd, nullptr);
        GstCaps* pc = gst_caps_new_simple("video/x-raw", "pixel-aspect-ratio", GST_TYPE_FRACTION, 1, 1, "width", GST_TYPE_INT_RANGE, 1, kGstMaxDim, "height", GST_TYPE_INT_RANGE, 1, kGstMaxDim, nullptr);
        GstCaps* oc = gst_caps_new_simple("video/x-raw", "format", G_TYPE_STRING, "RGB", "width", G_TYPE_INT, model_w_, "height", G_TYPE_INT, model_h_, "pixel-aspect-ratio", GST_TYPE_FRACTION, 1, 1, nullptr);
        g_object_set(e[3], "caps", pc, nullptr); g_object_set(e[4], "add-borders", TRUE, nullptr); g_object_set(e[5], "caps", oc, nullptr);
        gst_caps_unref(pc); gst_caps_unref(oc);
        g_object_set(e[6], "drop", FALSE, "max-buffers", 2u, "sync", FALSE, "emit-signals", FALSE, nullptr);
        if (!(pipeline_ = gst_pipeline_new("vb-offline-hailo"))) { err = "gst_pipeline_new failed"; for (GstElement* x : e) gst_object_unref(x); return false; }
        gst_bin_add_many(GST_BIN(pipeline_), e[0], e[1], e[2], e[3], e[4], e[5], e[6], nullptr);
        if (!gst_element_link(e[0], e[1]) || !gst_element_link_many(e[2], e[3], e[4], e[5], e[6], nullptr)) { err = "failed to link hailo offline pipeline"; close(); return false; }
        sink_ = GST_ELEMENT(gst_object_ref(e[6])); meta_q_ = std::make_shared<HailoMetaQueue>();
        pad_state_ = std::make_shared<PadState>(); pad_state_->pipeline = pipeline_; pad_state_->video_target = e[2]; pad_state_->extra = meta_q_;
        GstPad* sc = gst_element_get_static_pad(e[4], "sink");
        const bool pok = sc && add_pad_probe_tracked(pad_state_, sc, static_cast<GstPadProbeType>(GST_PAD_PROBE_TYPE_BUFFER | GST_PAD_PROBE_TYPE_EVENT_DOWNSTREAM), &hailo_prescale_probe);
        if (sc) gst_object_unref(sc);
        if (!pok || !gst_offline_connect_demux(pad_state_, e[1], false)) { err = "signal/probe connect failed"; close(); return false; }
        in_fd_ = spec.in_fd; return true;  // single-owner takeover only after full pipeline build succeeds
    }
    const char* decode_path() const override { return "sw"; }
protected:
    void on_open_reset() override { std::lock_guard<std::mutex> lk(meta_q_->mu); meta_q_->entries.clear(); }
    void on_closed() override { if (meta_q_) { std::lock_guard<std::mutex> lk(meta_q_->mu); meta_q_->entries.clear(); meta_q_.reset(); } }
    bool check_eos(std::string& err) override {
        std::lock_guard<std::mutex> lk(meta_q_->mu);
        if (meta_q_->entries.empty()) return true;
        err = "hailo offline: pre-scale metadata queue non-empty at EOS"; return false;
    }
    bool extract_sample(GstSample* s, uint64_t pidx, int64_t prev_pts, OfflineFrame& out, std::string& err) override {
        if (!gst_offline_extract_rgb(s, pidx, prev_pts, out, err)) return false;
        if (out.buf.w != model_w_ || out.buf.h != model_h_) { err = "hailo offline: scaled frame size mismatch"; return false; }
        HailoPreScaleMeta m{};
        { std::lock_guard<std::mutex> lk(meta_q_->mu); if (meta_q_->entries.empty()) { err = "hailo offline: pre-scale metadata queue empty"; return false; } m = meta_q_->entries.front(); meta_q_->entries.pop_front(); }
        if (m.pts_ns != out.media_pts_ns) { err = "hailo offline: pre-scale PTS mismatch"; return false; }
        out.orig_w = m.pre_w; out.orig_h = m.pre_h; out.buf.letterboxed = true;
        out.buf.geom = LetterboxGeom::fit(m.pre_w, m.pre_h, model_w_, model_h_, Align::Center); return true;
    }
private:
    int model_w_ = 0, model_h_ = 0; std::shared_ptr<HailoMetaQueue> meta_q_;
};
}  // namespace
std::unique_ptr<OfflineSource> make_hailo_offline_source(const OfflineSourceSpec& s, std::string& err) {
    static GstInit init; auto src = std::make_unique<HailoOfflineSource>(); if (!src->build(s, err)) { src->close(); return nullptr; } return src;
}

}  // namespace vb
