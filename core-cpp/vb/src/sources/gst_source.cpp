// Generic GStreamer frame source (spec BASE-1 §8 M1.9 + W1-1c controlled
// file:// loop via filesrc(/proc/self/fd/N) ! decodebin, VB_WITH_GST only).
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <mutex>

#include <gst/app/gstappsink.h>
#include <gst/gst.h>
#include <gst/video/video.h>

#include "sources/demux_bridge_gst.h"
#include "sources/file_url.h"
#include "sources/gst_source.h"
#include "sources/gst_offline_util.h"
#include "sources/offline_source.h"

#include <optional>
#include <unistd.h>

namespace vb {
namespace {

double now_ms_epoch() {
    using namespace std::chrono;
    return duration<double, std::milli>(system_clock::now().time_since_epoch()).count();
}

std::mutex g_file_hook_mu;
std::function<void(const ValidatedFileSource&)> g_file_open_hook;
std::function<void()> g_read_after_sess_hook;
std::function<void(void*)> g_read_after_els_hook;

struct DecodePadClosure {
    std::shared_ptr<DemuxBridgeCore> bridge;
    GstElement* next = nullptr;  // borrowed while pipeline lives; guarded by bridge->mu
};

void destroy_decode_pad_closure(gpointer data, GClosure* /*closure*/) {
    delete static_cast<DecodePadClosure*>(data);
}

void on_decode_pad_added(GstElement* /*decode*/, GstPad* pad, gpointer user_data) {
    auto* cl = static_cast<DecodePadClosure*>(user_data);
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

class GstSource : public FrameSource {
public:
    explicit GstSource(StreamSpec spec)
        : spec_(std::move(spec)),
          is_file_(is_file_uri_prefix(spec_.url)),
          ctl_(&shutdown_requested_) {}
    ~GstSource() override { shutdown(); }

    // Eager URL validation at create_source() time without starting playback.
    bool preflight(std::string& err) {
        const SourceUrlKind kind = classify_source_url(spec_.url, err);
        if (kind == SourceUrlKind::Rejected) return false;
        kind_ = kind;
        return true;
    }

    bool open(std::string& err) override {
        return open_until(steady_now_s() + kGstOpenTimeoutS, err, nullptr);
    }

    bool open_until(double deadline_mono_s, std::string& err,
                    bool* non_retryable = nullptr) override {
        auto build_fn = [&](std::string& berr, bool* bnr) -> std::shared_ptr<DemuxGstSession> {
            return build_session(berr, bnr);
        };
        auto step_fn = [](const std::shared_ptr<DemuxGstSession>& s, int slice_ms,
                          std::string& serr) {
            return step_gst_session_start(s, slice_ms, serr);
        };
        auto td_fn = [](const std::shared_ptr<DemuxGstSession>& s) {
            return teardown_gst_session(s);
        };
        const bool ok = ctl_.open_until(deadline_mono_s, build_fn, step_fn, td_fn,
                                        err, non_retryable);
        if (!ok && !err.empty()) {
            std::lock_guard<std::mutex> lk(log_mu_);
            if (err != last_open_err_) {
                last_open_err_ = err;
                std::fprintf(stderr, "gst source: open failed: %s\n", err.c_str());
            }
        }
        return ok;
    }

    int read(FrameBuf& out, int timeout_ms) override {
        auto sess = ctl_.acquire_for_read();
        if (!sess) return kReadError;
        std::function<void()> h_sess;
        std::function<void(void*)> h_els;
        {
            std::lock_guard<std::mutex> lk(g_file_hook_mu);
            h_sess = g_read_after_sess_hook;
            h_els = g_read_after_els_hook;
        }
        if (h_sess) h_sess();
        GstElement* sink = nullptr;
        GstElement* pipeline = nullptr;
        const GstAcquireStatus as = sess->acquire_elements(sink, pipeline);
        if (as == GstAcquireStatus::Eof) return kReadEof;
        if (as != GstAcquireStatus::Ok) return kReadError;
        if (h_els) h_els(pipeline);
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
        out.stride = w * 3;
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

    const char* decode_path() const override { return "sw"; }

private:
    std::shared_ptr<DemuxGstSession> build_session(std::string& err, bool* non_retryable) {
        if (is_file_) return build_controlled_file_session(err, non_retryable);
        if (kind_ == SourceUrlKind::Uri) return build_uri_session(err);
        return build_parse_session(err);
    }

    std::shared_ptr<DemuxGstSession> build_controlled_file_session(std::string& err,
                                                                   bool* non_retryable) {
        ValidatedFileSource vf;
        if (!open_controlled_file(spec_.url, vf, err)) {
            if (non_retryable) *non_retryable = true;
            return nullptr;
        }
        {
            std::function<void(const ValidatedFileSource&)> hook;
            {
                std::lock_guard<std::mutex> lk(g_file_hook_mu);
                hook = g_file_open_hook;
            }
            if (hook) hook(vf);
        }

        const char* factories[7] = {"filesrc", "decodebin", "capsfilter", "videoconvert",
                                    "videoscale", "capsfilter", "appsink"};
        GstElement* els[7] = {};
        for (int i = 0; i < 7; ++i) {
            els[i] = gst_element_factory_make(factories[i], nullptr);
            if (!els[i]) {
                err = std::string("GStreamer element unavailable: ") + factories[i];
                for (GstElement* e : els)
                    if (e) gst_object_unref(e);
                return nullptr;
            }
        }
        GstElement* fsrc = els[0];
        GstElement* decode = els[1];
        GstElement* srccaps = els[2];
        GstElement* conv = els[3];
        GstElement* scale = els[4];
        GstElement* outcaps = els[5];
        GstElement* sink = els[6];

        g_object_set(fsrc, "location", vf.proc_fd_path.c_str(), nullptr);
        g_object_set(decode, "expose-all-streams", FALSE, nullptr);

        GstCaps* in_caps = gst_caps_new_simple(
            "video/x-raw", "width", GST_TYPE_INT_RANGE, 1, kGstMaxDim, "height",
            GST_TYPE_INT_RANGE, 1, kGstMaxDim, nullptr);
        g_object_set(srccaps, "caps", in_caps, nullptr);
        gst_caps_unref(in_caps);

        GstCaps* out_caps = gst_caps_new_simple(
            "video/x-raw", "format", G_TYPE_STRING, "RGB", "width",
            GST_TYPE_INT_RANGE, 1, kGstMaxDim, "height", GST_TYPE_INT_RANGE, 1,
            kGstMaxDim, nullptr);
        g_object_set(outcaps, "caps", out_caps, nullptr);
        gst_caps_unref(out_caps);

        // W1-1c §5.1: controlled file:// branch uses sync=TRUE + max-lateness=-1.
        g_object_set(sink, "max-buffers", 2u, "drop", TRUE, "sync", TRUE,
                     "max-lateness", static_cast<gint64>(-1), "emit-signals", FALSE, nullptr);

        GstElement* pl = gst_pipeline_new("vb-file-source");
        if (!pl) {
            err = "gst_pipeline_new failed";
            for (GstElement* e : els) gst_object_unref(e);
            return nullptr;
        }
        gst_bin_add_many(GST_BIN(pl), fsrc, decode, srccaps, conv, scale, outcaps, sink, nullptr);
        if (!gst_element_link(fsrc, decode) || !gst_element_link(srccaps, conv) ||
            !gst_element_link(conv, scale) || !gst_element_link(scale, outcaps) ||
            !gst_element_link(outcaps, sink)) {
            err = "failed to link controlled file source pipeline";
            gst_element_set_state(pl, GST_STATE_NULL);
            gst_object_unref(pl);
            return nullptr;
        }

        auto sess = std::make_shared<DemuxGstSession>();
        sess->pipeline = pl;
        sess->demux = GST_ELEMENT(gst_object_ref(decode));
        sess->decoder = GST_ELEMENT(gst_object_ref(srccaps));
        sess->sink = GST_ELEMENT(gst_object_ref(sink));
        sess->file_fd = std::move(vf.read_fd);
        sess->require_demux_link = false;
        {
            std::lock_guard<std::mutex> lk(sess->bridge->mu);
            sess->bridge->pipeline_ptr = pl;
            sess->bridge->decoder_ptr = srccaps;
        }
        auto* cl = new DecodePadClosure{sess->bridge, srccaps};
        sess->pad_added_id = g_signal_connect_data(
            decode, "pad-added", G_CALLBACK(on_decode_pad_added),
            cl, destroy_decode_pad_closure, static_cast<GConnectFlags>(0));
        return sess;
    }

    std::shared_ptr<DemuxGstSession> build_uri_session(std::string& err) {
        const char* factories[6] = {"uridecodebin", "capsfilter", "videoconvert",
                                    "videoscale", "capsfilter", "appsink"};
        GstElement* els[6] = {};
        for (int i = 0; i < 6; ++i) {
            els[i] = gst_element_factory_make(factories[i], nullptr);
            if (!els[i]) {
                err = std::string("GStreamer element unavailable: ") + factories[i];
                for (GstElement* e : els)
                    if (e) gst_object_unref(e);
                return nullptr;
            }
        }
        GstElement* decode = els[0];
        GstElement* srccaps = els[1];
        GstElement* conv = els[2];
        GstElement* scale = els[3];
        GstElement* outcaps = els[4];
        GstElement* sink = els[5];

        g_object_set(decode, "uri", spec_.url.c_str(), nullptr);
        g_object_set(decode, "expose-all-streams", FALSE, nullptr);
        g_object_set(decode, "buffer-size", 2 * 1024 * 1024, nullptr);
        GstCaps* in_caps = gst_caps_new_simple(
            "video/x-raw", "width", GST_TYPE_INT_RANGE, 1, kGstMaxDim, "height",
            GST_TYPE_INT_RANGE, 1, kGstMaxDim, nullptr);
        g_object_set(srccaps, "caps", in_caps, nullptr);
        gst_caps_unref(in_caps);
        GstCaps* out_caps = gst_caps_new_simple(
            "video/x-raw", "format", G_TYPE_STRING, "RGB", "width",
            GST_TYPE_INT_RANGE, 1, kGstMaxDim, "height", GST_TYPE_INT_RANGE, 1,
            kGstMaxDim, nullptr);
        g_object_set(outcaps, "caps", out_caps, nullptr);
        gst_caps_unref(out_caps);
        g_object_set(sink, "max-buffers", 1u, "drop", TRUE, "sync", FALSE,
                     "emit-signals", FALSE, nullptr);

        GstElement* pl = gst_pipeline_new("vb-source");
        if (!pl) {
            err = "gst_pipeline_new failed";
            for (GstElement* e : els) gst_object_unref(e);
            return nullptr;
        }
        gst_bin_add_many(GST_BIN(pl), decode, srccaps, conv, scale, outcaps, sink, nullptr);
        if (!gst_element_link(srccaps, conv) || !gst_element_link(conv, scale) ||
            !gst_element_link(scale, outcaps) || !gst_element_link(outcaps, sink)) {
            err = "failed to link the frame source pipeline";
            gst_element_set_state(pl, GST_STATE_NULL);
            gst_object_unref(pl);
            return nullptr;
        }

        auto sess = std::make_shared<DemuxGstSession>();
        sess->pipeline = pl;
        sess->demux = GST_ELEMENT(gst_object_ref(decode));
        sess->decoder = GST_ELEMENT(gst_object_ref(srccaps));
        sess->sink = GST_ELEMENT(gst_object_ref(sink));
        {
            std::lock_guard<std::mutex> lk(sess->bridge->mu);
            sess->bridge->pipeline_ptr = pl;
            sess->bridge->decoder_ptr = srccaps;
        }
        auto* cl = new DecodePadClosure{sess->bridge, srccaps};
        sess->pad_added_id = g_signal_connect_data(
            decode, "pad-added", G_CALLBACK(on_decode_pad_added),
            cl, destroy_decode_pad_closure, static_cast<GConnectFlags>(0));
        return sess;
    }

    std::shared_ptr<DemuxGstSession> build_parse_session(std::string& err) {
        const std::string desc =
            spec_.url +
            " ! videoconvert ! videoscale ! video/x-raw,format=RGB,width=[1," +
            std::to_string(kGstMaxDim) + "],height=[1," +
            std::to_string(kGstMaxDim) +
            "] ! appsink name=sink max-buffers=1 drop=true sync=false";
        GError* gerr = nullptr;
        GstElement* pl = gst_parse_launch(desc.c_str(), &gerr);
        if (!pl) {
            err = gerr && gerr->message ? gerr->message : "gst_parse_launch failed";
            if (gerr) g_error_free(gerr);
            return nullptr;
        }
        if (gerr) g_error_free(gerr);
        GstElement* sink = gst_bin_get_by_name(GST_BIN(pl), "sink");
        if (!sink || !GST_IS_APP_SINK(sink)) {
            if (sink) gst_object_unref(sink);
            err = "pipeline has no appsink";
            gst_element_set_state(pl, GST_STATE_NULL);
            gst_object_unref(pl);
            return nullptr;
        }
        gst_app_sink_set_emit_signals(GST_APP_SINK(sink), FALSE);
        auto sess = std::make_shared<DemuxGstSession>();
        sess->pipeline = pl;
        sess->sink = sink;  // owns ref from gst_bin_get_by_name
        return sess;
    }

    StreamSpec spec_;
    bool is_file_ = false;
    SourceUrlKind kind_ = SourceUrlKind::Rejected;
    SessionController<DemuxGstSession> ctl_;
    std::atomic<uint64_t> next_seq_{0};
    std::mutex log_mu_;
    std::string last_open_err_;
};

struct GstInit {
    GstInit() { gst_init(nullptr, nullptr); }
};

}  // namespace

void set_gst_file_open_hook_for_test(std::function<void(const ValidatedFileSource&)> hook) {
    std::lock_guard<std::mutex> lk(g_file_hook_mu);
    g_file_open_hook = std::move(hook);
}

void set_gst_read_hooks_for_test(std::function<void()> after_acquire_session,
                                 std::function<void(void* pipeline)> after_acquire_elements) {
    std::lock_guard<std::mutex> lk(g_file_hook_mu);
    g_read_after_sess_hook = std::move(after_acquire_session);
    g_read_after_els_hook = std::move(after_acquire_elements);
}

std::unique_ptr<FrameSource> make_gst_source(const StreamSpec& s, std::string& err) {
    static GstInit init;
    auto src = std::make_unique<GstSource>(s);
    if (!src->preflight(err)) return nullptr;
    return src;
}

namespace {
class CpuGstOfflineSource : public OfflineSource {
public:
    CpuGstOfflineSource() = default;
    ~CpuGstOfflineSource() override { close(); }
    bool build(int in_fd, std::string& err) {
        GstElement* e[7] = {};
        if (!(e[0] = gst_offline_make_file_src(in_fd, err))) return false;
        const char* nm[6] = {"decodebin", "capsfilter", "videoconvert", "videoscale", "capsfilter", "appsink"};
        for (int i = 0; i < 6; ++i) if (!(e[i + 1] = gst_element_factory_make(nm[i], nullptr))) {
            err = std::string("GStreamer element unavailable: ") + nm[i];
            for (GstElement* x : e) if (x) gst_object_unref(x);
            return false;
        }
        GstCaps* ic = gst_caps_new_simple("video/x-raw", "width", GST_TYPE_INT_RANGE, 1, kGstMaxDim, "height", GST_TYPE_INT_RANGE, 1, kGstMaxDim, nullptr);
        GstCaps* oc = gst_caps_new_simple("video/x-raw", "format", G_TYPE_STRING, "RGB", "width", GST_TYPE_INT_RANGE, 1, kGstMaxDim, "height", GST_TYPE_INT_RANGE, 1, kGstMaxDim, nullptr);
        g_object_set(e[2], "caps", ic, nullptr); g_object_set(e[5], "caps", oc, nullptr);
        gst_caps_unref(ic); gst_caps_unref(oc);
        g_object_set(e[6], "drop", FALSE, "max-buffers", 2u, "sync", FALSE, "emit-signals", FALSE, nullptr);
        if (!(pipeline_ = gst_pipeline_new("vb-offline-cpu"))) { err = "gst_pipeline_new failed"; for (GstElement* x : e) gst_object_unref(x); return false; }
        gst_bin_add_many(GST_BIN(pipeline_), e[0], e[1], e[2], e[3], e[4], e[5], e[6], nullptr);
        if (!gst_element_link(e[0], e[1]) || !gst_element_link_many(e[2], e[3], e[4], e[5], e[6], nullptr)) { err = "failed to link pipeline"; close(); return false; }
        sink_ = GST_ELEMENT(gst_object_ref(e[6]));
        pad_state_ = std::make_shared<PadState>(); pad_state_->pipeline = pipeline_; pad_state_->video_target = e[2];
        if (!connect_pad_signal(pad_state_, e[1], "autoplug-continue", G_CALLBACK(gst_offline_autoplug_continue)) ||
            !connect_pad_signal(pad_state_, e[1], "pad-added", G_CALLBACK(gst_offline_pad_added)) ||
            !connect_pad_signal(pad_state_, e[1], "no-more-pads", G_CALLBACK(gst_offline_no_more_pads))) { err = "signal connect failed"; close(); return false; }
        in_fd_ = in_fd;  // take ownership only after full pipeline build succeeds
        return true;
    }
    bool open(const OfflineStopCheck& stop, std::string& err) override {
        if (!pipeline_ || !sink_) { err = "pipeline not built"; return false; }
        next_pidx_ = 1; prev_pts_ns_ = -1; first_frame_.reset();
        if (!gst_offline_open_loop(pipeline_, sink_, pad_state_, stop, first_frame_, prev_pts_ns_, err)) { close(); return false; }
        return true;
    }
    OfflineReadStatus read(OfflineFrame& out, int ms, const OfflineStopCheck& stop, std::string& err) override {
        if (!pipeline_ || !sink_) { err = "pipeline closed"; return OfflineReadStatus::Error; }
        return gst_offline_read_loop(pipeline_, sink_, pad_state_, ms, stop, first_frame_, next_pidx_, prev_pts_ns_, out, err);
    }
    void close() override { first_frame_.reset(); close_pad_state(pad_state_, pipeline_, sink_, in_fd_); pad_state_.reset(); }
    const char* decode_path() const override { return "sw"; }
    const char* pts_source() const override { return "media_pts"; }
private:
    int in_fd_ = -1; GstElement *pipeline_ = nullptr, *sink_ = nullptr;
    std::shared_ptr<PadState> pad_state_; std::optional<OfflineFrame> first_frame_;
    uint64_t next_pidx_ = 1; int64_t prev_pts_ns_ = -1;
};
}  // namespace
std::unique_ptr<OfflineSource> make_cpu_gst_offline_source(const OfflineSourceSpec& spec, std::string& err) {
    static GstInit init;
    auto src = std::make_unique<CpuGstOfflineSource>();
    if (!src->build(spec.in_fd, err)) { src->close(); return nullptr; }
    return src;
}

}  // namespace vb
