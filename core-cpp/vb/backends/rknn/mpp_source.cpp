// Rockchip MPP RTSP & controlled file:// frame source (spec BASE-1 §M2.1 + W1-1c).
//
// RTSP: rtspsrc ! rtph264/265depay ! h264/265parse ! mppvideodec ! NV12(DMABuf) ! appsink
// File: filesrc(/proc/self/fd/N) ! qtdemux ! h264/265parse ! mppvideodec ! NV12(DMABuf) ! appsink
// Both paths share SessionController<DemuxGstSession> (3-level lock order, no
// source lock held across GStreamer state transitions, monotonic seq across loops).
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

#include <sys/mman.h>
#include <unistd.h>

#include <gst/allocators/gstdmabuf.h>
#include <gst/app/gstappsink.h>
#include <gst/gst.h>
#include <gst/video/video.h>

#include "mpp_source.h"
#include "sources/demux_bridge_gst.h"
#include "sources/file_url.h"
#include "sources/gst_offline_util.h"
#include "sources/gst_parser_util.h"
#include "vb/json.h"

namespace vb {
namespace {

double now_ms_epoch() {
    using namespace std::chrono;
    return duration<double, std::milli>(system_clock::now().time_since_epoch()).count();
}

constexpr int kMppFormatNv12 = 23;
constexpr int kMppMaxDim = 8192;
constexpr guint kRtspLowerTransUdp = 1u << 0;
constexpr guint kRtspLowerTransTcp = 1u << 2;

struct CodecElements {
    const char* depay;
    const char* parse;
    const char* encoding_name;
};

struct RtspPadClosure {
    std::shared_ptr<DemuxBridgeCore> bridge;
    const char* encoding_name = "";
};

void destroy_rtsp_pad_closure(gpointer data, GClosure* /*closure*/) {
    delete static_cast<RtspPadClosure*>(data);
}

void on_rtsp_pad_added(GstElement* /*src*/, GstPad* pad, gpointer user_data) {
    auto* cl = static_cast<RtspPadClosure*>(user_data);
    if (!cl || !cl->bridge) return;
    DemuxBridgeCore::PadEntryGuard guard(*cl->bridge);
    if (!guard.enter()) return;

    GstCaps* caps = gst_pad_get_current_caps(pad);
    if (!caps) caps = gst_pad_query_caps(pad, nullptr);
    bool wanted = false;
    if (caps && gst_caps_get_size(caps) > 0) {
        const GstStructure* st = gst_caps_get_structure(caps, 0);
        const char* media = gst_structure_get_string(st, "media");
        const char* encoding = gst_structure_get_string(st, "encoding-name");
        wanted = media && encoding && std::strcmp(media, "video") == 0 &&
                 std::strcmp(encoding, cl->encoding_name) == 0;
    }
    if (caps) gst_caps_unref(caps);
    if (!wanted) return;

    GstElement* next = nullptr;
    {
        std::lock_guard<std::mutex> lk(cl->bridge->mu);
        if (cl->bridge->closing || !cl->bridge->decoder_ptr) return;
        next = GST_ELEMENT(gst_object_ref(GST_OBJECT(cl->bridge->decoder_ptr)));
    }
    GstPad* sinkpad = gst_element_get_static_pad(next, "sink");
    if (sinkpad) {
        if (!gst_pad_is_linked(sinkpad)) gst_pad_link(pad, sinkpad);
        gst_object_unref(sinkpad);
    }
    gst_object_unref(next);
}

bool codec_elements(const StreamSpec& spec, CodecElements& out, std::string& err) {
    std::string codec = "h264";
    if (!spec.options_json.empty() && spec.options_json != "{}") {
        try {
            Json j = json_parse(spec.options_json);
            auto it = j.find("codec");
            if (it != j.end() && it->is_string()) codec = it->get<std::string>();
        } catch (const std::exception& e) {
            err = std::string("stream options: ") + e.what();
            return false;
        }
    }
    for (char& c : codec)
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    if (codec == "h264" || codec == "avc") {
        out = {"rtph264depay", "h264parse", "H264"};
        return true;
    }
    if (codec == "h265" || codec == "hevc") {
        out = {"rtph265depay", "h265parse", "H265"};
        return true;
    }
    err = "rknn source: unsupported options.codec '" + codec + "' (h264|h265)";
    return false;
}

class MppSource : public FrameSource {
public:
    explicit MppSource(StreamSpec spec)
        : spec_(std::move(spec)),
          is_file_(is_file_uri_prefix(spec_.url)),
          ctl_(&shutdown_requested_) {}
    ~MppSource() override { shutdown(); }

    bool preflight(std::string& err) {
        if (is_file_) return validate_controlled_file_url(spec_.url, err);
        CodecElements codec{};
        if (!codec_elements(spec_, codec, err)) return false;
        if (spec_.url.rfind("rtsp://", 0) != 0 && spec_.url.rfind("rtsps://", 0) != 0) {
            err = "rknn source: only rtsp:// or controlled file:/// urls are supported (got '" +
                  spec_.url + "')";
            return false;
        }
        return true;
    }

    bool open(std::string& err) override {
        return open_until(steady_now_s() + kOpenTimeoutS, err, nullptr);
    }

    bool open_until(double deadline_mono_s, std::string& err,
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
        const bool ok = ctl_.open_until(deadline_mono_s, build_fn, step_fn, td_fn,
                                        err, non_retryable);
        if (!ok && !err.empty()) {
            std::lock_guard<std::mutex> lk(log_mu_);
            if (err != last_open_err_) {
                last_open_err_ = err;
                std::fprintf(stderr, "rknn source: open failed: %s\n", err.c_str());
            }
        }
        return ok;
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
        GstBuffer* buf = gst_sample_get_buffer(sample);
        std::string why;
        if (!caps || !buf || !gst_video_info_from_caps(&info, caps)) {
            why = "sample has no usable video caps";
        } else if (!gst_caps_features_contains(gst_caps_get_features(caps, 0),
                                               GST_CAPS_FEATURE_MEMORY_DMABUF)) {
            why = "decoded buffer is not memory:DMABuf";
        } else if (GST_VIDEO_INFO_FORMAT(&info) != GST_VIDEO_FORMAT_NV12) {
            why = "decoded buffer is not NV12";
        }
        int w = 0, h = 0, y_stride = 0, uv_stride = 0, planes = 0, hstride = 0;
        size_t layout_bytes = 0;
        gsize y_off = 0, uv_off = 0;
        if (why.empty()) {
            GstVideoMeta* vmeta = gst_buffer_get_video_meta(buf);
            if (vmeta) {
                if (vmeta->format != GST_VIDEO_FORMAT_NV12)
                    why = "decoded GstVideoMeta is not NV12";
                w = static_cast<int>(vmeta->width);
                h = static_cast<int>(vmeta->height);
                y_stride = static_cast<int>(vmeta->stride[0]);
                planes = static_cast<int>(vmeta->n_planes);
                uv_stride = planes == 2 ? vmeta->stride[1] : 0;
                y_off = vmeta->offset[0];
                uv_off = planes == 2 ? vmeta->offset[1] : 0;
            } else {
                w = static_cast<int>(GST_VIDEO_INFO_WIDTH(&info));
                h = static_cast<int>(GST_VIDEO_INFO_HEIGHT(&info));
                y_stride = GST_VIDEO_INFO_PLANE_STRIDE(&info, 0);
                planes = GST_VIDEO_INFO_N_PLANES(&info);
                uv_stride = GST_VIDEO_INFO_PLANE_STRIDE(&info, 1);
                y_off = GST_VIDEO_INFO_PLANE_OFFSET(&info, 0);
                uv_off = GST_VIDEO_INFO_PLANE_OFFSET(&info, 1);
            }
            if (w <= 0 || h <= 0 || w > kMppMaxDim || h > kMppMaxDim || (w % 2) || (h % 2)) {
                why = "invalid NV12 geometry from mppvideodec";
            } else if (y_stride < w) {
                why = "invalid NV12 Y stride from mppvideodec";
            }
        }
        int fd = -1;
        if (why.empty()) {
            if (gst_buffer_n_memory(buf) != 1) {
                why = "dma_nv12 supports exactly one GstMemory";
            } else {
                GstMemory* mem = gst_buffer_peek_memory(buf, 0);
                if (!mem || !gst_is_dmabuf_memory(mem)) {
                    why = "GstMemory is not DMA-BUF";
                } else {
                    gsize memory_offset = 0;
                    const gsize memory_size = gst_memory_get_sizes(mem, &memory_offset, nullptr);
                    if (!nv12_dmabuf_layout(w, h, y_stride, uv_stride, planes,
                                            y_off, uv_off, memory_offset, memory_size,
                                            hstride, layout_bytes)) {
                        why = "unsupported NV12 DMA-BUF layout";
                    } else {
                        fd = gst_dmabuf_memory_get_fd(mem);
                        if (fd < 0) why = "gst_dmabuf_memory_get_fd returned a negative fd";
                    }
                }
            }
        }
        if (!why.empty()) {
            gst_sample_unref(sample);
            gst_object_unref(sink);
            gst_object_unref(pipeline);
            std::lock_guard<std::mutex> lk(sess->read_mu);
            sess->failed = why;
            return kReadError;
        }

        if (!nv12_dumped_.exchange(true)) {
            const char* nv12_path = std::getenv("VB_RK_DUMP_NV12");
            if (nv12_path && *nv12_path) {
                void* mapped = mmap(nullptr, layout_bytes, PROT_READ, MAP_SHARED, fd, 0);
                if (mapped != MAP_FAILED) {
                    if (std::FILE* nf = std::fopen(nv12_path, "wb")) {
                        std::fwrite(mapped, 1, layout_bytes, nf);
                        std::fclose(nf);
                    }
                    munmap(mapped, layout_bytes);
                }
            }
        }

        const double now_mono = steady_now_s();
        if (is_file_) {
            record_file_frame_end(sess, now_mono, buf, &info);
        }

        out.stream_index = 0;
        out.seq = next_seq_.fetch_add(1, std::memory_order_relaxed);
        out.wall_ms = now_ms_epoch();
        out.t_mono_s = now_mono;
        out.w = w;
        out.h = h;
        out.stride = y_stride;
        out.hstride = hstride;
        out.fmt = PixFmt::NV12;
        out.mem = Mem::DmaBuf;
        out.host = nullptr;
        out.dmabuf_fd = fd;
        out.full_w = w;
        out.full_h = h;
        out.hold = std::shared_ptr<GstSample>(sample, [](GstSample* s) { gst_sample_unref(s); });
        gst_object_unref(sink);
        gst_object_unref(pipeline);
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

    const char* decode_path() const override { return "mpp"; }

private:
    bool configure_mpp_tail(GstElement* decoder, GstElement* capsfilter, GstElement* sink,
                            bool file_mode, std::string& err) {
        g_object_set(decoder, "fast-mode", TRUE, "format", kMppFormatNv12, nullptr);
        if (!g_object_class_find_property(G_OBJECT_GET_CLASS(decoder), "dma-feature")) {
            err = "mppvideodec has no dma-feature property: cannot produce DMA-BUF NV12";
            return false;
        }
        g_object_set(decoder, "dma-feature", TRUE, nullptr);
        GstCaps* caps = gst_caps_new_simple(
            "video/x-raw", "format", G_TYPE_STRING, "NV12", "width",
            GST_TYPE_INT_RANGE, 1, kMppMaxDim, "height", GST_TYPE_INT_RANGE, 1,
            kMppMaxDim, nullptr);
        gst_caps_set_features(
            caps, 0, gst_caps_features_new(GST_CAPS_FEATURE_MEMORY_DMABUF, nullptr));
        g_object_set(capsfilter, "caps", caps, nullptr);
        gst_caps_unref(caps);
        if (file_mode) {
            g_object_set(sink, "max-buffers", 2u, "drop", TRUE, "sync", TRUE,
                         "max-lateness", static_cast<gint64>(-1), "emit-signals", FALSE, nullptr);
        } else {
            g_object_set(sink, "max-buffers", 3u, "drop", TRUE, "sync", FALSE,
                         "emit-signals", FALSE, nullptr);
        }
        return true;
    }

    std::shared_ptr<DemuxGstSession> build_file_session(std::string& err, bool* non_retryable) {
        ValidatedFileSource vf;
        if (!open_controlled_file(spec_.url, vf, err)) {
            if (non_retryable) *non_retryable = true;
            return nullptr;
        }
        const char* factories[5] = {"filesrc", "qtdemux", "mppvideodec", "capsfilter", "appsink"};
        GstElement* els[5] = {};
        for (int i = 0; i < 5; ++i) {
            els[i] = gst_element_factory_make(factories[i], nullptr);
            if (!els[i]) {
                err = std::string("GStreamer element unavailable: ") + factories[i];
                for (GstElement* e : els)
                    if (e) gst_object_unref(e);
                return nullptr;
            }
        }
        g_object_set(els[0], "location", vf.proc_fd_path.c_str(), nullptr);
        if (!configure_mpp_tail(els[2], els[3], els[4], /*file_mode=*/true, err)) {
            for (GstElement* e : els) gst_object_unref(e);
            return nullptr;
        }
        GstElement* pl = gst_pipeline_new("vb-mpp-file-source");
        if (!pl) {
            err = "gst_pipeline_new failed";
            for (GstElement* e : els) gst_object_unref(e);
            return nullptr;
        }
        gst_bin_add_many(GST_BIN(pl), els[0], els[1], els[2], els[3], els[4], nullptr);
        if (!gst_element_link(els[0], els[1]) || !gst_element_link(els[2], els[3]) ||
            !gst_element_link(els[3], els[4])) {
            err = "failed to link MPP file source pipeline";
            gst_element_set_state(pl, GST_STATE_NULL);
            gst_object_unref(pl);
            return nullptr;
        }

        auto sess = std::make_shared<DemuxGstSession>();
        sess->pipeline = pl;
        sess->demux = GST_ELEMENT(gst_object_ref(els[1]));
        sess->decoder = GST_ELEMENT(gst_object_ref(els[2]));
        sess->sink = GST_ELEMENT(gst_object_ref(els[4]));
        sess->file_fd = std::move(vf.read_fd);
        sess->require_demux_link = true;
        connect_demux_signals(sess, DemuxSignalClosure{});
        return sess;
    }

    std::shared_ptr<DemuxGstSession> build_rtsp_session(std::string& err) {
        CodecElements codec{};
        if (!codec_elements(spec_, codec, err)) return nullptr;
        const char* factories[6] = {"rtspsrc", codec.depay, codec.parse,
                                    "mppvideodec", "capsfilter", "appsink"};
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
        bool tcp = (spec_.transport != "udp");
        if (!spec_.options_json.empty() && spec_.options_json != "{}") {
            try {
                Json j = json_parse(spec_.options_json);
                if (auto it = j.find("transport"); it != j.end() && it->is_string())
                    tcp = it->get<std::string>() != "udp";
            } catch (...) {
            }
        }
        g_object_set(els[0], "location", spec_.url.c_str(), "latency", 100,
                     "drop-on-latency", TRUE, "protocols",
                     tcp ? kRtspLowerTransTcp : kRtspLowerTransUdp, nullptr);
        resend_parameter_sets_with_idr(els[2]);
        if (!configure_mpp_tail(els[3], els[4], els[5], /*file_mode=*/false, err)) {
            for (GstElement* e : els) gst_object_unref(e);
            return nullptr;
        }
        GstElement* pl = gst_pipeline_new("vb-mpp-source");
        if (!pl) {
            err = "gst_pipeline_new failed";
            for (GstElement* e : els) gst_object_unref(e);
            return nullptr;
        }
        gst_bin_add_many(GST_BIN(pl), els[0], els[1], els[2], els[3], els[4], els[5], nullptr);
        if (!gst_element_link_many(els[1], els[2], els[3], els[4], els[5], nullptr)) {
            err = "failed to link MPP RTSP pipeline";
            gst_element_set_state(pl, GST_STATE_NULL);
            gst_object_unref(pl);
            return nullptr;
        }

        auto sess = std::make_shared<DemuxGstSession>();
        sess->pipeline = pl;
        sess->demux = GST_ELEMENT(gst_object_ref(els[0]));
        sess->decoder = GST_ELEMENT(gst_object_ref(els[1]));
        sess->sink = GST_ELEMENT(gst_object_ref(els[5]));
        {
            std::lock_guard<std::mutex> lk(sess->bridge->mu);
            sess->bridge->pipeline_ptr = pl;
            sess->bridge->decoder_ptr = els[1];
        }
        auto* cl = new RtspPadClosure{sess->bridge, codec.encoding_name};
        sess->pad_added_id = g_signal_connect_data(
            els[0], "pad-added", G_CALLBACK(on_rtsp_pad_added),
            cl, destroy_rtsp_pad_closure, static_cast<GConnectFlags>(0));
        return sess;
    }

    static constexpr double kOpenTimeoutS = 5.0;
    StreamSpec spec_;
    bool is_file_ = false;
    SessionController<DemuxGstSession> ctl_;
    std::atomic<uint64_t> next_seq_{0};
    std::atomic<bool> nv12_dumped_{false};
    std::mutex log_mu_;
    std::string last_open_err_;
};

struct GstInit {
    GstInit() { gst_init(nullptr, nullptr); }
};

}  // namespace

std::unique_ptr<FrameSource> make_mpp_source(const StreamSpec& s, std::string& err) {
    static GstInit init;
    auto src = std::make_unique<MppSource>(s);
    if (!src->preflight(err)) {
        std::fprintf(stderr, "rknn source: %s (%s)\n",
                     err.empty() ? "pipeline refused" : err.c_str(), s.url.c_str());
        return nullptr;
    }
    return src;
}

namespace {
bool extract_mpp_nv12_sample(GstSample* s, uint64_t pidx, int64_t prev_pts, OfflineFrame& out, std::string& err) {
    GstCaps* caps = gst_sample_get_caps(s); GstBuffer* buf = gst_sample_get_buffer(s); GstVideoInfo info{};
    if (!caps || !buf || !gst_video_info_from_caps(&info, caps)) { err = "rknn offline: invalid video sample"; return false; }
    int64_t pts_ns = -1; if (!gst_offline_check_pts(buf, prev_pts, pts_ns, err)) return false;
    if (!gst_caps_features_contains(gst_caps_get_features(caps, 0), GST_CAPS_FEATURE_MEMORY_DMABUF) ||
        GST_VIDEO_INFO_FORMAT(&info) != GST_VIDEO_FORMAT_NV12) { err = "rknn offline: expected DMABuf NV12"; return false; }
    int w = 0, h = 0, ys = 0, uvs = 0, pl = 0, hs = 0; gsize y_off = 0, uv_off = 0;
    if (GstVideoMeta* vm = gst_buffer_get_video_meta(buf)) {
        if (vm->format != GST_VIDEO_FORMAT_NV12) { err = "rknn offline: GstVideoMeta is not NV12"; return false; }
        w = static_cast<int>(vm->width); h = static_cast<int>(vm->height); ys = static_cast<int>(vm->stride[0]);
        pl = static_cast<int>(vm->n_planes); uvs = pl == 2 ? static_cast<int>(vm->stride[1]) : 0; y_off = vm->offset[0]; uv_off = pl == 2 ? vm->offset[1] : 0;
    } else {
        w = static_cast<int>(GST_VIDEO_INFO_WIDTH(&info)); h = static_cast<int>(GST_VIDEO_INFO_HEIGHT(&info));
        ys = GST_VIDEO_INFO_PLANE_STRIDE(&info, 0); pl = GST_VIDEO_INFO_N_PLANES(&info);
        uvs = GST_VIDEO_INFO_PLANE_STRIDE(&info, 1); y_off = GST_VIDEO_INFO_PLANE_OFFSET(&info, 0); uv_off = GST_VIDEO_INFO_PLANE_OFFSET(&info, 1);
    }
    if (w <= 0 || h <= 0 || w > kMppMaxDim || h > kMppMaxDim || (w % 2) || (h % 2) || ys < w) { err = "rknn offline: invalid NV12 geometry"; return false; }
    if (gst_buffer_n_memory(buf) != 1) { err = "rknn offline: dma_nv12 requires 1 GstMemory"; return false; }
    GstMemory* mem = gst_buffer_peek_memory(buf, 0);
    if (!mem || !gst_is_dmabuf_memory(mem)) { err = "rknn offline: GstMemory is not DMA-BUF"; return false; }
    gsize moff = 0; const gsize msz = gst_memory_get_sizes(mem, &moff, nullptr); size_t lb = 0;
    if (!nv12_dmabuf_layout(w, h, ys, uvs, pl, y_off, uv_off, moff, msz, hs, lb)) { err = "rknn offline: unsupported NV12 DMA-BUF layout"; return false; }
    const int fd = gst_dmabuf_memory_get_fd(mem); if (fd < 0) { err = "rknn offline: negative DMA-BUF fd"; return false; }
    out = OfflineFrame{}; out.buf.seq = pidx; out.buf.w = out.buf.full_w = out.orig_w = w; out.buf.h = out.buf.full_h = out.orig_h = h;
    out.buf.stride = ys; out.buf.hstride = hs; out.buf.fmt = PixFmt::NV12; out.buf.mem = Mem::DmaBuf; out.buf.dmabuf_fd = fd;
    gst_sample_ref(s); out.buf.hold = std::shared_ptr<GstSample>(s, [](GstSample* p) { gst_sample_unref(p); });
    out.media_pts_ns = pts_ns; out.presentation_index = pidx; return true;
}
class MppOfflineSource final : public GstOfflineBase {
public:
    bool build(int in_fd, std::string& err) {
        GstElement* e[5] = {};
        if (!(e[0] = gst_offline_make_file_src(in_fd, err))) return false;
        const char* nm[4] = {"decodebin", "mppvideodec", "capsfilter", "appsink"};
        for (int i = 0; i < 4; ++i) if (!(e[i + 1] = gst_element_factory_make(nm[i], nullptr))) {
            err = std::string("GStreamer element unavailable: ") + nm[i]; for (GstElement* x : e) if (x) gst_object_unref(x); return false;
        }
        if (!g_object_class_find_property(G_OBJECT_GET_CLASS(e[2]), "dma-feature")) {
            err = "mppvideodec has no dma-feature property"; for (GstElement* x : e) gst_object_unref(x); return false;
        }
        g_object_set(e[2], "format", kMppFormatNv12, "dma-feature", TRUE, "fast-mode", FALSE, nullptr);
        GstCaps* caps = gst_caps_new_simple("video/x-raw", "format", G_TYPE_STRING, "NV12", "width", GST_TYPE_INT_RANGE, 1, kMppMaxDim, "height", GST_TYPE_INT_RANGE, 1, kMppMaxDim, nullptr);
        gst_caps_set_features(caps, 0, gst_caps_features_new(GST_CAPS_FEATURE_MEMORY_DMABUF, nullptr));
        g_object_set(e[3], "caps", caps, nullptr); gst_caps_unref(caps);
        g_object_set(e[4], "drop", FALSE, "max-buffers", 2u, "sync", FALSE, "emit-signals", FALSE, nullptr);
        if (!(pipeline_ = gst_pipeline_new("vb-offline-mpp"))) { err = "gst_pipeline_new failed"; for (GstElement* x : e) gst_object_unref(x); return false; }
        gst_bin_add_many(GST_BIN(pipeline_), e[0], e[1], e[2], e[3], e[4], nullptr);
        if (!gst_element_link(e[0], e[1]) || !gst_element_link_many(e[2], e[3], e[4], nullptr)) { err = "failed to link MPP offline pipeline"; close(); return false; }
        sink_ = GST_ELEMENT(gst_object_ref(e[4]));
        pad_state_ = std::make_shared<PadState>(); pad_state_->pipeline = pipeline_; pad_state_->video_target = e[2];
        if (!gst_offline_connect_demux(pad_state_, e[1], true)) { err = "signal connect failed"; close(); return false; }
        in_fd_ = in_fd; return true;  // single-owner takeover only after full pipeline build succeeds
    }
    const char* decode_path() const override { return "mpp"; }
protected:
    bool extract_sample(GstSample* s, uint64_t p, int64_t prev, OfflineFrame& o, std::string& e) override { return extract_mpp_nv12_sample(s, p, prev, o, e); }
};
}  // namespace
std::unique_ptr<OfflineSource> make_mpp_offline_source(const OfflineSourceSpec& s, std::string& err) {
    static GstInit init; auto src = std::make_unique<MppOfflineSource>(); if (!src->build(s.in_fd, err)) { src->close(); return nullptr; } return src;
}

}  // namespace vb
