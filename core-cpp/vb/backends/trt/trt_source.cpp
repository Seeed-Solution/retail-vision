// Jetson NVDEC RTSP & controlled file:// frame source (BASE-1 M2.2 + W1-1c).
//
// RTSP: rtspsrc ! rtph264/265depay ! h264/265parse ! nvv4l2decoder ! nvvidconv ! BGRx ! appsink
// File: filesrc(/proc/self/fd/N) ! qtdemux ! h264/265parse ! nvv4l2decoder ! nvvidconv ! BGRx ! appsink
// Shares SessionController<DemuxGstSession> (3-level lock order, monotonic seq).
#include "trt_source.h"

#include <gst/app/gstappsink.h>
#include <gst/gst.h>
#include <gst/video/video.h>

#include <atomic>
#include <cctype>
#include <chrono>
#include <cstring>
#include <mutex>
#include <optional>

#include "sources/demux_bridge_gst.h"
#include "sources/file_url.h"
#include "sources/gst_offline_util.h"
#include "sources/gst_parser_util.h"
#include "sources/gst_source.h"
#include "vb/json.h"

namespace vb {
namespace {

double wall_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(system_clock::now().time_since_epoch()).count();
}

constexpr guint kTrtRtspLowerTransUdp = 1u << 0;
constexpr guint kTrtRtspLowerTransTcp = 1u << 2;

struct TrtRtspPadClosure {
    std::shared_ptr<DemuxBridgeCore> bridge;
    const char* enc = "H264";
};

void destroy_trt_rtsp_pad_closure(gpointer data, GClosure* /*closure*/) {
    delete static_cast<TrtRtspPadClosure*>(data);
}

void on_trt_rtsp_pad_added(GstElement* /*src*/, GstPad* pad, gpointer user_data) {
    auto* cl = static_cast<TrtRtspPadClosure*>(user_data);
    if (!cl || !cl->bridge) return;
    DemuxBridgeCore::PadEntryGuard guard(*cl->bridge);
    if (!guard.enter()) return;

    GstCaps* caps = gst_pad_get_current_caps(pad);
    if (!caps) caps = gst_pad_query_caps(pad, nullptr);
    bool yes = false;
    if (caps && gst_caps_get_size(caps)) {
        const GstStructure* s = gst_caps_get_structure(caps, 0);
        const char* m = gst_structure_get_string(s, "media");
        const char* e = gst_structure_get_string(s, "encoding-name");
        yes = m && e && std::strcmp(m, "video") == 0 && std::strcmp(e, cl->enc) == 0;
    }
    if (caps) gst_caps_unref(caps);
    if (!yes) return;

    GstElement* next = nullptr;
    {
        std::lock_guard<std::mutex> lk(cl->bridge->mu);
        if (cl->bridge->closing || !cl->bridge->decoder_ptr) return;
        next = GST_ELEMENT(gst_object_ref(GST_OBJECT(cl->bridge->decoder_ptr)));
    }
    GstPad* q = gst_element_get_static_pad(next, "sink");
    if (q) {
        if (!gst_pad_is_linked(q)) gst_pad_link(pad, q);
        gst_object_unref(q);
    }
    gst_object_unref(next);
}

class NvSource final : public FrameSource {
public:
    explicit NvSource(StreamSpec s)
        : spec_(std::move(s)),
          is_file_(is_file_uri_prefix(spec_.url)),
          ctl_(&shutdown_requested_) {}
    ~NvSource() override { shutdown(); }

    bool preflight(std::string& e) {
        if (is_file_) return validate_controlled_file_url(spec_.url, e);
        if (spec_.url.rfind("rtsp://", 0) != 0 && spec_.url.rfind("rtsps://", 0) != 0) {
            e = "NVDEC source only supports rtsp(s):// or controlled file:/// urls";
            return false;
        }
        std::string codec, transport;
        return parse_rtsp_opts(codec, transport, e);
    }

    bool open(std::string& e) override {
        return open_until(steady_now_s() + 5.0, e, nullptr);
    }

    bool open_until(double deadline_mono_s, std::string& e,
                    bool* non_retryable = nullptr) override {
        auto build_fn = [&](std::string& berr, bool* bnr) -> std::shared_ptr<DemuxGstSession> {
            return is_file_ ? build_file_session(berr, bnr) : build_rtsp_session(berr);
        };
        auto step_fn = [](const std::shared_ptr<DemuxGstSession>& s, int slice_ms,
                          std::string& serr) {
            return step_gst_session_start(s, slice_ms, serr);
        };
        auto td_fn = [](const std::shared_ptr<DemuxGstSession>& s) {
            return teardown_gst_session(s);
        };
        return ctl_.open_until(deadline_mono_s, build_fn, step_fn, td_fn, e, non_retryable);
    }

    int read(FrameBuf& o, int timeout_ms) override {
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
        GstSample* s = gst_app_sink_try_pull_sample(GST_APP_SINK(sink), ns);
        if (!s) {
            return handle_gst_empty_sample(sess, sink, pipeline, is_file_, timeout_ms);
        }

        GstCaps* c = gst_sample_get_caps(s);
        GstVideoInfo info{};
        GstBuffer* b = gst_sample_get_buffer(s);
        std::string why;
        int w = 0, h = 0, stride = 0;
        if (!c || !b || !gst_video_info_from_caps(&info, c))
            why = "invalid NVDEC sample";
        else if (GST_VIDEO_INFO_FORMAT(&info) != GST_VIDEO_FORMAT_BGRx)
            why = "NVDEC sample is not negotiated BGRx";
        else {
            w = GST_VIDEO_INFO_WIDTH(&info);
            h = GST_VIDEO_INFO_HEIGHT(&info);
        }
        if (why.empty()) {
            GstVideoFrame vf;
            if (!gst_video_frame_map(&vf, &info, b, GST_MAP_READ)) {
                why = "BGRx sample cannot be mapped";
            } else {
                stride = GST_VIDEO_FRAME_PLANE_STRIDE(&vf, 0);
                if (w <= 0 || h <= 0 || w > 8192 || h > 8192 || stride < w * 4) {
                    why = "invalid BGRx stride/geometry";
                }
                if (why.empty()) {
                    auto pix = std::make_shared<std::vector<uint8_t>>(static_cast<size_t>(w) * h * 3);
                    const auto* src = static_cast<const uint8_t*>(GST_VIDEO_FRAME_PLANE_DATA(&vf, 0));
                    for (int y = 0; y < h; ++y) {
                        for (int x = 0; x < w; ++x) {
                            uint8_t* d = pix->data() + (static_cast<size_t>(y) * w + x) * 3;
                            const uint8_t* q = src + static_cast<size_t>(y) * stride + x * 4;
                            d[0] = q[0]; d[1] = q[1]; d[2] = q[2];
                        }
                    }
                    const double now_mono = steady_now_s();
                    if (is_file_) record_file_frame_end(sess, now_mono, b, &info);
                    gst_video_frame_unmap(&vf);
                    gst_sample_unref(s);
                    gst_object_unref(sink);
                    gst_object_unref(pipeline);
                    o.stream_index = 0;
                    o.seq = seq_.fetch_add(1, std::memory_order_relaxed);
                    o.wall_ms = wall_ms();
                    o.t_mono_s = now_mono;
                    o.w = w; o.h = h; o.stride = w * 3;
                    o.fmt = PixFmt::BGR888; o.mem = Mem::Host;
                    o.host = pix->data(); o.full_host = o.host;
                    o.full_stride = o.stride; o.full_w = w; o.full_h = h;
                    o.hold = pix;
                    return kReadFrame;
                }
                gst_video_frame_unmap(&vf);
            }
        }
        gst_sample_unref(s);
        gst_object_unref(sink);
        gst_object_unref(pipeline);
        std::lock_guard<std::mutex> lk(sess->read_mu);
        sess->failed = why.empty() ? "NVDEC frame rejected" : why;
        return kReadError;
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

    const char* decode_path() const override { return "nvdec"; }

private:
    bool parse_rtsp_opts(std::string& codec, std::string& transport, std::string& e) const {
        codec = "h264";
        try {
            if (spec_.options_json != "{}" && !spec_.options_json.empty()) {
                auto j = json_parse(spec_.options_json);
                codec = j.value("codec", codec);
            }
        } catch (...) {
            e = "invalid stream options";
            return false;
        }
        for (char& c : codec) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        transport = spec_.transport;
        for (char& c : transport)
            c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (!transport.empty() && transport != "tcp" && transport != "udp") {
            e = "NVDEC source supports transport tcp or udp";
            return false;
        }
        if (codec != "h264" && codec != "avc" && codec != "h265" && codec != "hevc") {
            e = "NVDEC source supports codec h264 or h265";
            return false;
        }
        return true;
    }

    std::shared_ptr<DemuxGstSession> build_file_session(std::string& e, bool* non_retryable) {
        ValidatedFileSource vf;
        if (!open_controlled_file(spec_.url, vf, e)) {
            if (non_retryable) *non_retryable = true;
            return nullptr;
        }
        const char* factories[6] = {"filesrc", "qtdemux", "nvv4l2decoder",
                                    "nvvidconv", "capsfilter", "appsink"};
        GstElement* els[6] = {};
        for (int i = 0; i < 6; ++i) {
            els[i] = gst_element_factory_make(factories[i], nullptr);
            if (!els[i]) {
                e = std::string("required NVDEC plugin unavailable: ") + factories[i];
                for (GstElement* q : els)
                    if (q) gst_object_unref(q);
                return nullptr;
            }
        }
        g_object_set(els[0], "location", vf.proc_fd_path.c_str(), nullptr);
        GstCaps* caps = gst_caps_new_simple("video/x-raw", "format", G_TYPE_STRING, "BGRx", nullptr);
        g_object_set(els[4], "caps", caps, nullptr);
        gst_caps_unref(caps);
        g_object_set(els[5], "max-buffers", 2u, "drop", TRUE, "sync", TRUE,
                     "max-lateness", static_cast<gint64>(-1), "emit-signals", FALSE, nullptr);

        GstElement* pl = gst_pipeline_new("vb-nvdec-file-source");
        if (!pl) {
            e = "failed to allocate NVDEC file pipeline";
            for (GstElement* q : els) gst_object_unref(q);
            return nullptr;
        }
        gst_bin_add_many(GST_BIN(pl), els[0], els[1], els[2], els[3], els[4], els[5], nullptr);
        if (!gst_element_link(els[0], els[1]) ||
            !gst_element_link_many(els[2], els[3], els[4], els[5], nullptr)) {
            e = "failed to link NVDEC file pipeline";
            gst_element_set_state(pl, GST_STATE_NULL);
            gst_object_unref(pl);
            return nullptr;
        }

        auto sess = std::make_shared<DemuxGstSession>();
        sess->pipeline = pl;
        sess->demux = GST_ELEMENT(gst_object_ref(els[1]));
        sess->decoder = GST_ELEMENT(gst_object_ref(els[2]));
        sess->sink = GST_ELEMENT(gst_object_ref(els[5]));
        sess->file_fd = std::move(vf.read_fd);
        sess->require_demux_link = true;
        connect_demux_signals(sess, DemuxSignalClosure{});
        return sess;
    }

    std::shared_ptr<DemuxGstSession> build_rtsp_session(std::string& e) {
        std::string codec, transport;
        if (!parse_rtsp_opts(codec, transport, e)) return nullptr;
        const guint protocols =
            (transport == "udp") ? kTrtRtspLowerTransUdp : kTrtRtspLowerTransTcp;
        const char* depay = (codec == "h264" || codec == "avc") ? "rtph264depay" : "rtph265depay";
        const char* parse = (codec == "h264" || codec == "avc") ? "h264parse" : "h265parse";
        const char* enc = (codec == "h264" || codec == "avc") ? "H264" : "H265";

        GstElement* a = gst_element_factory_make("rtspsrc", nullptr);
        GstElement* d = gst_element_factory_make(depay, nullptr);
        GstElement* p = gst_element_factory_make(parse, nullptr);
        GstElement* n = gst_element_factory_make("nvv4l2decoder", nullptr);
        GstElement* v = gst_element_factory_make("nvvidconv", nullptr);
        GstElement* f = gst_element_factory_make("capsfilter", nullptr);
        GstElement* s = gst_element_factory_make("appsink", nullptr);
        if (!a || !d || !p || !n || !v || !f || !s) {
            for (GstElement* q : {a, d, p, n, v, f, s})
                if (q) gst_object_unref(q);
            e = "required NVDEC plugin unavailable (rtspsrc/depay/parser/nvv4l2decoder/nvvidconv/appsink)";
            return nullptr;
        }
        g_object_set(a, "location", spec_.url.c_str(), "protocols", protocols,
                     "latency", 100, "drop-on-latency", TRUE, nullptr);
        resend_parameter_sets_with_idr(p);
        GstCaps* caps = gst_caps_new_simple("video/x-raw", "format", G_TYPE_STRING, "BGRx", nullptr);
        g_object_set(f, "caps", caps, nullptr);
        gst_caps_unref(caps);
        g_object_set(s, "max-buffers", 2u, "drop", TRUE, "sync", FALSE,
                     "emit-signals", FALSE, nullptr);

        GstElement* pl = gst_pipeline_new("vb-nvdec-source");
        if (!pl) {
            for (GstElement* q : {a, d, p, n, v, f, s}) gst_object_unref(q);
            e = "failed to allocate NVDEC pipeline";
            return nullptr;
        }
        gst_bin_add_many(GST_BIN(pl), a, d, p, n, v, f, s, nullptr);
        if (!gst_element_link_many(d, p, n, v, f, s, nullptr)) {
            gst_element_set_state(pl, GST_STATE_NULL);
            gst_object_unref(pl);
            e = "failed to link NVDEC pipeline";
            return nullptr;
        }

        auto sess = std::make_shared<DemuxGstSession>();
        sess->pipeline = pl;
        sess->demux = GST_ELEMENT(gst_object_ref(a));
        sess->decoder = GST_ELEMENT(gst_object_ref(d));
        sess->sink = GST_ELEMENT(gst_object_ref(s));
        {
            std::lock_guard<std::mutex> lk(sess->bridge->mu);
            sess->bridge->pipeline_ptr = pl;
            sess->bridge->decoder_ptr = d;
        }
        auto* cl = new TrtRtspPadClosure{sess->bridge, enc};
        sess->pad_added_id = g_signal_connect_data(
            a, "pad-added", G_CALLBACK(on_trt_rtsp_pad_added),
            cl, destroy_trt_rtsp_pad_closure, static_cast<GConnectFlags>(0));
        return sess;
    }

    StreamSpec spec_;
    bool is_file_ = false;
    SessionController<DemuxGstSession> ctl_;
    std::atomic<uint64_t> seq_{0};
};

struct Init {
    Init() { gst_init(nullptr, nullptr); }
};

}  // namespace

std::unique_ptr<FrameSource> make_trt_source(const StreamSpec& s, std::string& e) {
    static Init i;
    auto p = std::make_unique<NvSource>(s);
    if (!p->preflight(e)) return nullptr;
    return p;
}

namespace {
bool extract_trt_bgrx_sample(GstSample* s, uint64_t pidx, int64_t prev_pts, OfflineFrame& out, std::string& err) {
    GstCaps* caps = gst_sample_get_caps(s); GstBuffer* buf = gst_sample_get_buffer(s); GstVideoInfo info{};
    if (!caps || !buf || !gst_video_info_from_caps(&info, caps)) { err = "trt offline: invalid sample"; return false; }
    int64_t pts_ns = -1; if (!gst_offline_check_pts(buf, prev_pts, pts_ns, err)) return false;
    if (GST_VIDEO_INFO_FORMAT(&info) != GST_VIDEO_FORMAT_BGRx) { err = "trt offline: expected BGRx"; return false; }
    GstVideoFrame vf; if (!gst_video_frame_map(&vf, &info, buf, GST_MAP_READ)) { err = "trt offline: BGRx map failed"; return false; }
    const int w = static_cast<int>(GST_VIDEO_INFO_WIDTH(&info)), h = static_cast<int>(GST_VIDEO_INFO_HEIGHT(&info));
    const int stride = GST_VIDEO_FRAME_PLANE_STRIDE(&vf, 0); const size_t row = w > 0 ? static_cast<size_t>(w) * 3 : 0;
    if (w <= 0 || h <= 0 || w > kGstMaxDim || h > kGstMaxDim || stride < w * 4 || row == 0 || static_cast<size_t>(h) > kGstMaxFrameBytes / row) {
        gst_video_frame_unmap(&vf); err = "trt offline: BGRx geometry out of bounds"; return false;
    }
    auto pix = std::make_shared<std::vector<uint8_t>>(row * static_cast<size_t>(h));
    const auto* src = static_cast<const uint8_t*>(GST_VIDEO_FRAME_PLANE_DATA(&vf, 0));
    for (int y = 0; y < h; ++y) {
        uint8_t* dr = pix->data() + static_cast<size_t>(y) * row;
        const uint8_t* sr = src + static_cast<size_t>(y) * static_cast<size_t>(stride);
        for (int x = 0; x < w; ++x) { dr[x * 3] = sr[x * 4]; dr[x * 3 + 1] = sr[x * 4 + 1]; dr[x * 3 + 2] = sr[x * 4 + 2]; }
    }
    gst_video_frame_unmap(&vf);
    out = OfflineFrame{}; out.buf.seq = pidx; out.buf.w = out.buf.full_w = out.orig_w = w; out.buf.h = out.buf.full_h = out.orig_h = h;
    out.buf.stride = out.buf.full_stride = w * 3; out.buf.fmt = PixFmt::BGR888; out.buf.mem = Mem::Host;
    out.buf.host = out.buf.full_host = pix->data(); out.buf.hold = std::move(pix);
    out.media_pts_ns = pts_ns; out.presentation_index = pidx; return true;
}
class TrtOfflineSource final : public GstOfflineBase {
public:
    bool build(int in_fd, std::string& err) {
        GstElement* e[6] = {};
        if (!(e[0] = gst_offline_make_file_src(in_fd, err))) return false;
        const char* nm[5] = {"decodebin", "nvv4l2decoder", "nvvidconv", "capsfilter", "appsink"};
        for (int i = 0; i < 5; ++i) if (!(e[i + 1] = gst_element_factory_make(nm[i], nullptr))) {
            err = std::string("GStreamer element unavailable: ") + nm[i]; for (GstElement* x : e) if (x) gst_object_unref(x); return false;
        }
        GstCaps* caps = gst_caps_new_simple("video/x-raw", "format", G_TYPE_STRING, "BGRx", "width", GST_TYPE_INT_RANGE, 1, kGstMaxDim, "height", GST_TYPE_INT_RANGE, 1, kGstMaxDim, nullptr);
        g_object_set(e[4], "caps", caps, nullptr); gst_caps_unref(caps);
        g_object_set(e[5], "drop", FALSE, "max-buffers", 2u, "sync", FALSE, "emit-signals", FALSE, nullptr);
        if (!(pipeline_ = gst_pipeline_new("vb-offline-nvdec"))) { err = "gst_pipeline_new failed"; for (GstElement* x : e) gst_object_unref(x); return false; }
        gst_bin_add_many(GST_BIN(pipeline_), e[0], e[1], e[2], e[3], e[4], e[5], nullptr);
        if (!gst_element_link(e[0], e[1]) || !gst_element_link_many(e[2], e[3], e[4], e[5], nullptr)) { err = "failed to link NVDEC offline pipeline"; close(); return false; }
        sink_ = GST_ELEMENT(gst_object_ref(e[5]));
        pad_state_ = std::make_shared<PadState>(); pad_state_->pipeline = pipeline_; pad_state_->video_target = e[2];
        if (!gst_offline_connect_demux(pad_state_, e[1], true)) { err = "signal connect failed"; close(); return false; }
        in_fd_ = in_fd; return true;  // single-owner takeover only after full pipeline build succeeds
    }
    const char* decode_path() const override { return "nvdec"; }
protected:
    bool extract_sample(GstSample* s, uint64_t p, int64_t prev, OfflineFrame& o, std::string& e) override { return extract_trt_bgrx_sample(s, p, prev, o, e); }
};
}  // namespace
std::unique_ptr<OfflineSource> make_trt_offline_source(const OfflineSourceSpec& s, std::string& err) {
    static Init i; auto p = std::make_unique<TrtOfflineSource>(); if (!p->build(s.in_fd, err)) { p->close(); return nullptr; } return p;
}

}  // namespace vb
