// Shared GStreamer offline PadState & end-state helpers (M0-PR2, VB_WITH_GST).
#include "sources/gst_offline_util.h"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <limits>
#include <sys/stat.h>
#include <unistd.h>
#include <gst/app/gstappsink.h>
#include <gst/video/video.h>
#include "sources/gst_parser_util.h"
#include "sources/gst_source.h"
namespace vb {
namespace {
struct CallbackGuard {
    std::shared_ptr<PadState> st; bool entered = false;
    explicit CallbackGuard(std::shared_ptr<PadState> s) : st(std::move(s)) {
        if (!st) return; if (st->hook_before_enter) st->hook_before_enter();
        std::lock_guard<std::mutex> lk(st->pad_mu); if (!st->closing) { ++st->active_callbacks; entered = true; }
    }
    ~CallbackGuard() { if (!entered) return; std::lock_guard<std::mutex> lk(st->pad_mu); if (--st->active_callbacks == 0) st->cv.notify_all(); }
    explicit operator bool() const { return entered; }
};
bool is_non_video_elem(const char* n) {
    return n && (g_str_has_prefix(n, "audio/") || g_str_has_prefix(n, "text/") || g_str_has_prefix(n, "subtitle/") ||
                 g_str_has_prefix(n, "subpicture/") || g_str_has_prefix(n, "closedcaption/") ||
                 g_str_has_prefix(n, "application/x-subtitle") || !std::strcmp(n, "application/x-ssa") || !std::strcmp(n, "application/x-ass"));
}
bool is_container_caps(const GstCaps* caps) {
    if (!caps || gst_caps_is_any(caps) || gst_caps_is_empty(caps) || gst_caps_get_size(caps) != 1) return true;
    const GstStructure* s = gst_caps_get_structure(caps, 0);
    const char* n = gst_structure_get_name(s);
    if (!n) return false;
    if (!std::strcmp(n, "video/mpeg")) { gboolean sys = FALSE; return gst_structure_get_boolean(s, "systemstream", &sys) && sys; }
    return !std::strcmp(n, "video/quicktime") || !std::strcmp(n, "video/x-matroska") || !std::strcmp(n, "video/webm") ||
           !std::strcmp(n, "video/mpegts") || !std::strcmp(n, "video/x-msvideo") || !std::strcmp(n, "video/x-flv") ||
           !std::strcmp(n, "video/x-ms-asf") || !std::strcmp(n, "application/ogg") || !std::strcmp(n, "application/mxf") ||
           !std::strcmp(n, "application/x-id3");
}
void attach_fakesink(GstElement* pipe, GstPad* pad) {
    GstElement* fs = gst_element_factory_make("fakesink", nullptr); if (!fs) return;
    g_object_set(fs, "sync", FALSE, "async", FALSE, nullptr);
    if (!gst_bin_add(GST_BIN(pipe), fs)) { gst_object_unref(fs); return; }
    gst_element_sync_state_with_parent(fs);
    if (GstPad* sp = gst_element_get_static_pad(fs, "sink")) { gst_pad_link(pad, sp); gst_object_unref(sp); }
}
bool pad_fatal(const std::shared_ptr<PadState>& st, std::string& err) {
    std::lock_guard<std::mutex> lk(st->pad_mu); if (st->fatal_err.empty()) return false; err = st->fatal_err; return true;
}
bool drain_bus(GstElement* pipe, bool& saw_eos, std::string& err) {
    GstBus* bus = pipe ? gst_element_get_bus(pipe) : nullptr; if (!bus) return false;
    bool has_err = false;
    for (GstMessage* m = gst_bus_pop(bus); m; m = gst_bus_pop(bus)) {
        if (GST_MESSAGE_TYPE(m) == GST_MESSAGE_ERROR) {
            GError* ge = nullptr; gchar* dbg = nullptr; gst_message_parse_error(m, &ge, &dbg);
            if (!has_err) err = (ge && ge->message) ? ge->message : "gst error";
            has_err = true; if (ge) g_error_free(ge); g_free(dbg);
        } else if (GST_MESSAGE_TYPE(m) == GST_MESSAGE_EOS) saw_eos = true;
        gst_message_unref(m);
    }
    gst_object_unref(bus); return has_err;
}
OfflineReadStatus check_end_state(GstElement* pipe, GstElement* sink, const std::shared_ptr<PadState>& st, std::string& err) {
    bool saw_eos = false;
    if (drain_bus(pipe, saw_eos, err) || pad_fatal(st, err)) return OfflineReadStatus::Error;
    if (gst_app_sink_is_eos(GST_APP_SINK(sink)) || saw_eos) {
        bool eos2 = false; return (drain_bus(pipe, eos2, err) || pad_fatal(st, err)) ? OfflineReadStatus::Error : OfflineReadStatus::Eof;
    }
    return OfflineReadStatus::Timeout;
}
}  // namespace
bool gst_offline_check_pts(GstBuffer* buf, int64_t prev_pts, int64_t& pts_ns, std::string& err) {
    const GstClockTime pts = GST_BUFFER_PTS(buf);
    if (!GST_CLOCK_TIME_IS_VALID(pts) || pts > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) { err = "invalid media PTS"; return false; }
    pts_ns = static_cast<int64_t>(pts);
    if (prev_pts >= 0 && pts_ns < prev_pts) { err = "backward media PTS"; return false; }
    return true;
}
bool gst_offline_extract_rgb(GstSample* s, uint64_t pidx, int64_t prev_pts, OfflineFrame& out, std::string& err) {
    GstCaps* caps = gst_sample_get_caps(s); GstBuffer* buf = gst_sample_get_buffer(s); GstVideoInfo info;
    if (!caps || !buf || !gst_video_info_from_caps(&info, caps)) { err = "invalid sample"; return false; }
    int64_t pts_ns = -1;
    if (!gst_offline_check_pts(buf, prev_pts, pts_ns, err)) return false;
    GstVideoFrame vf; if (!gst_video_frame_map(&vf, &info, buf, GST_MAP_READ)) { err = "frame map failed"; return false; }
    const int w = static_cast<int>(GST_VIDEO_INFO_WIDTH(&info)), h = static_cast<int>(GST_VIDEO_INFO_HEIGHT(&info));
    const int stride = GST_VIDEO_FRAME_PLANE_STRIDE(&vf, 0); const size_t row = w > 0 ? static_cast<size_t>(w) * 3 : 0;
    if (w <= 0 || h <= 0 || w > kGstMaxDim || h > kGstMaxDim || stride < w * 3 || row == 0 || static_cast<size_t>(h) > kGstMaxFrameBytes / row) {
        gst_video_frame_unmap(&vf); err = "frame dimensions out of bounds"; return false;
    }
    auto px = std::make_shared<std::vector<uint8_t>>(row * static_cast<size_t>(h));
    const auto* src = reinterpret_cast<const uint8_t*>(GST_VIDEO_FRAME_PLANE_DATA(&vf, 0));
    for (int y = 0; y < h; ++y) std::memcpy(px->data() + static_cast<size_t>(y) * row, src + static_cast<size_t>(y) * static_cast<size_t>(stride), row);
    gst_video_frame_unmap(&vf);
    out = OfflineFrame{}; out.buf.seq = pidx; out.buf.w = out.buf.full_w = out.orig_w = w; out.buf.h = out.buf.full_h = out.orig_h = h;
    out.buf.stride = out.buf.full_stride = w * 3; out.buf.fmt = PixFmt::RGB888; out.buf.mem = Mem::Host;
    out.buf.host = out.buf.full_host = px->data(); out.buf.hold = std::move(px); out.media_pts_ns = pts_ns; out.presentation_index = pidx; return true;
}
void destroy_pad_state_closure(gpointer data, GClosure*) { delete static_cast<std::shared_ptr<PadState>*>(data); }
void destroy_pad_state_probe(gpointer data) { delete static_cast<std::shared_ptr<PadState>*>(data); }
bool connect_pad_signal(const std::shared_ptr<PadState>& st, GstElement* elem, const char* sig, GCallback cb) {
    auto* box = new std::shared_ptr<PadState>(st);
    gulong id = g_signal_connect_data(elem, sig, cb, box, &destroy_pad_state_closure, static_cast<GConnectFlags>(0));
    if (id == 0) { delete box; return false; }
    if (st->hook_after_dynamic_register) st->hook_after_dynamic_register();
    bool undo = false;
    { std::lock_guard<std::mutex> lk(st->pad_mu); if (st->closing) undo = true; else { gst_object_ref(elem); st->signals.push_back({elem, id}); } }
    if (undo) { if (g_signal_handler_is_connected(elem, id)) g_signal_handler_disconnect(elem, id); return false; }
    return true;
}
bool add_pad_probe_tracked(const std::shared_ptr<PadState>& st, GstPad* pad, GstPadProbeType mask, GstPadProbeCallback cb) {
    auto* box = new std::shared_ptr<PadState>(st);
    gulong id = gst_pad_add_probe(pad, mask, cb, box, &destroy_pad_state_probe);
    if (id == 0) { delete box; return false; }
    if (st->hook_after_dynamic_register) st->hook_after_dynamic_register();
    bool undo = false;
    { std::lock_guard<std::mutex> lk(st->pad_mu); if (st->closing) undo = true; else { gst_object_ref(pad); st->probes.push_back({pad, id}); } }
    if (undo) { gst_pad_remove_probe(pad, id); return false; }
    return true;
}
void close_pad_state(const std::shared_ptr<PadState>& st, GstElement*& pipeline, GstElement*& sink, int& in_fd) {
    if (st) {
        std::vector<SignalBinding> sigs; std::vector<ProbeBinding> probes;
        { std::lock_guard<std::mutex> lk(st->pad_mu); st->closing = true; sigs.swap(st->signals); probes.swap(st->probes); st->cv.notify_all(); }
        for (const auto& s : sigs) { if (g_signal_handler_is_connected(s.elem, s.handler_id)) g_signal_handler_disconnect(s.elem, s.handler_id); gst_object_unref(s.elem); }
        for (const auto& p : probes) { gst_pad_remove_probe(p.pad, p.probe_id); gst_object_unref(p.pad); }
        std::unique_lock<std::mutex> lk(st->pad_mu); st->cv.wait(lk, [&] { return st->active_callbacks == 0; }); st->pipeline = st->video_target = nullptr;
    }
    if (pipeline) { gst_element_set_state(pipeline, GST_STATE_NULL); gst_object_unref(pipeline); pipeline = nullptr; }
    if (sink) { gst_object_unref(sink); sink = nullptr; }
    if (in_fd >= 0) { ::close(in_fd); in_fd = -1; }
}
GstElement* gst_offline_make_file_src(int in_fd, std::string& err) {
    struct stat st{};
    if (in_fd < 0 || ::fstat(in_fd, &st) != 0 || !S_ISREG(st.st_mode)) { err = "offline source requires pre-opened regular fd"; return nullptr; }
    const std::string loc = "/proc/self/fd/" + std::to_string(in_fd);
    if (::access(loc.c_str(), R_OK) != 0) { err = "offline source cannot access " + loc; return nullptr; }
    GstElement* src = gst_element_factory_make("filesrc", nullptr);
    if (!src) { err = "GStreamer element unavailable: filesrc"; return nullptr; }
    g_object_set(src, "location", loc.c_str(), nullptr);
    return src;
}
gboolean gst_offline_autoplug_continue(GstElement*, GstPad*, GstCaps* caps, gpointer ud) {
    CallbackGuard guard(*static_cast<std::shared_ptr<PadState>*>(ud)); if (!guard) return FALSE;
    if (!caps || gst_caps_is_any(caps) || gst_caps_is_empty(caps) || !gst_caps_is_fixed(caps)) return TRUE;
    return is_non_video_elem(gst_structure_get_name(gst_caps_get_structure(caps, 0))) ? FALSE : TRUE;
}
gboolean gst_offline_autoplug_continue_demux(GstElement*, GstPad*, GstCaps* caps, gpointer ud) {
    CallbackGuard guard(*static_cast<std::shared_ptr<PadState>*>(ud)); if (!guard) return FALSE;
    return is_container_caps(caps) ? TRUE : FALSE;
}
void gst_offline_pad_added(GstElement*, GstPad* pad, gpointer ud) {
    auto st = *static_cast<std::shared_ptr<PadState>*>(ud); CallbackGuard guard(st); if (!guard) return;
    GstCaps* caps = gst_pad_get_current_caps(pad); if (!caps) caps = gst_pad_query_caps(pad, nullptr);
    bool is_video = caps && gst_caps_get_size(caps) > 0 && g_str_has_prefix(gst_structure_get_name(gst_caps_get_structure(caps, 0)), "video/");
    if (caps) gst_caps_unref(caps);
    bool claimed = false; GstElement *target = nullptr, *pipe = nullptr;
    { std::lock_guard<std::mutex> lk(st->pad_mu); if (st->closing) return; pipe = st->pipeline; target = st->video_target;
      if (is_video && !st->video_claimed && target) st->video_claimed = st->video_linking = claimed = true; }
    if (claimed) {
        GstPadLinkReturn lr = GST_PAD_LINK_REFUSED;
        if (GstPad* sp = gst_element_get_static_pad(target, "sink")) { if (!gst_pad_is_linked(sp)) lr = gst_pad_link(pad, sp); gst_object_unref(sp); }
        std::lock_guard<std::mutex> lk(st->pad_mu); st->video_linking = false;
        if (lr == GST_PAD_LINK_OK) st->video_linked = true; else if (st->fatal_err.empty()) st->fatal_err = "failed to link video pad";
        st->cv.notify_all(); return;
    }
    if (pipe) attach_fakesink(pipe, pad);
}
void gst_offline_pad_added_hw_parse(GstElement*, GstPad* pad, gpointer ud) {
    auto st = *static_cast<std::shared_ptr<PadState>*>(ud); CallbackGuard guard(st); if (!guard) return;
    GstCaps* caps = gst_pad_get_current_caps(pad); if (!caps) caps = gst_pad_query_caps(pad, nullptr);
    std::string sname;
    if (caps && gst_caps_get_size(caps) > 0) if (const char* n = gst_structure_get_name(gst_caps_get_structure(caps, 0))) sname = n;
    if (caps) gst_caps_unref(caps);
    const char* pname = (sname == "video/x-h264") ? "h264parse" : (sname == "video/x-h265" ? "h265parse" : nullptr);
    const bool is_vid = g_str_has_prefix(sname.c_str(), "video/") || g_str_has_prefix(sname.c_str(), "image/");
    bool claimed = false; GstElement *target = nullptr, *pipe = nullptr;
    { std::lock_guard<std::mutex> lk(st->pad_mu); if (st->closing) return; pipe = st->pipeline; target = st->video_target;
      if (pname && !st->video_claimed && target) st->video_claimed = st->video_linking = claimed = true;
      else if (is_vid && !pname && !st->video_claimed && st->fatal_err.empty()) { st->fatal_err = "unsupported video codec for hardware decode: " + sname; st->cv.notify_all(); } }
    if (claimed) {
        std::string lerr; bool ok = false;
        GstElement* parser = gst_element_factory_make(pname, nullptr);
        if (parser) resend_parameter_sets_with_idr(parser);
        if (!parser) lerr = std::string("GStreamer element unavailable: ") + pname;
        else if (!gst_bin_add(GST_BIN(pipe), parser)) { gst_object_unref(parser); lerr = std::string("failed to add ") + pname; }
        else if (!gst_element_link(parser, target)) { gst_bin_remove(GST_BIN(pipe), parser); lerr = std::string("failed to link ") + pname + " to decoder"; }
        else {
            gst_element_sync_state_with_parent(parser); GstPadLinkReturn lr = GST_PAD_LINK_REFUSED;
            if (GstPad* sp = gst_element_get_static_pad(parser, "sink")) { if (!gst_pad_is_linked(sp)) lr = gst_pad_link(pad, sp); gst_object_unref(sp); }
            if (lr == GST_PAD_LINK_OK) ok = true; else lerr = std::string("failed to link video pad to ") + pname;
        }
        std::lock_guard<std::mutex> lk(st->pad_mu); st->video_linking = false;
        if (ok) st->video_linked = true; else if (st->fatal_err.empty()) st->fatal_err = lerr;
        st->cv.notify_all(); return;
    }
    if (pipe) attach_fakesink(pipe, pad);
}
void gst_offline_no_more_pads(GstElement*, gpointer ud) {
    auto st = *static_cast<std::shared_ptr<PadState>*>(ud); CallbackGuard guard(st); if (!guard) return;
    if (st->hook_before_no_more_pads_wait) st->hook_before_no_more_pads_wait();
    std::unique_lock<std::mutex> lk(st->pad_mu); st->no_more_pads = true;
    if (st->video_claimed && st->video_linking) st->cv.wait(lk, [&] { return !st->video_linking || st->closing; });
    if (!st->closing && !st->video_linked && st->fatal_err.empty()) st->fatal_err = "no video stream found in media";
    st->cv.notify_all();
}
bool gst_offline_connect_demux(const std::shared_ptr<PadState>& st, GstElement* dec, bool hw) {
    return connect_pad_signal(st, dec, "autoplug-continue", G_CALLBACK(hw ? gst_offline_autoplug_continue_demux : gst_offline_autoplug_continue)) &&
           connect_pad_signal(st, dec, "pad-added", G_CALLBACK(hw ? gst_offline_pad_added_hw_parse : gst_offline_pad_added)) &&
           connect_pad_signal(st, dec, "no-more-pads", G_CALLBACK(gst_offline_no_more_pads));
}
bool gst_offline_open_loop(GstElement* pipe, GstElement* sink, const std::shared_ptr<PadState>& st,
                           const OfflineStopCheck& stop, std::optional<OfflineFrame>& first, int64_t& prev_pts,
                           std::string& err, const GstSampleExtractor& extract) {
    if (gst_element_set_state(pipe, GST_STATE_PLAYING) == GST_STATE_CHANGE_FAILURE) {
        bool eos = false; if (!drain_bus(pipe, eos, err)) err = "pipeline failed to enter PLAYING"; return false;
    }
    for (;;) {
        if (stop && stop()) return false;
        if (GstSample* s = gst_app_sink_try_pull_sample(GST_APP_SINK(sink), 50 * GST_MSECOND)) {
            OfflineFrame f;
            const bool ok = extract ? extract(s, 0, -1, f, err) : gst_offline_extract_rgb(s, 0, -1, f, err);
            gst_sample_unref(s);
            if (!ok || pad_fatal(st, err)) return false;
            std::lock_guard<std::mutex> lk(st->pad_mu); if (!st->video_linked) { err = "video pad not linked"; return false; }
            prev_pts = f.media_pts_ns; first = std::move(f); return true;
        }
        if (stop && stop()) return false;
        auto es = check_end_state(pipe, sink, st, err); if (es == OfflineReadStatus::Error) return false;
        if (es == OfflineReadStatus::Eof) { std::lock_guard<std::mutex> lk(st->pad_mu); err = st->video_linked ? "media contains 0 video frames" : "no video stream found in media"; return false; }
    }
}
OfflineReadStatus gst_offline_read_loop(GstElement* pipe, GstElement* sink, const std::shared_ptr<PadState>& st, int timeout_ms,
                                        const OfflineStopCheck& stop, std::optional<OfflineFrame>& first, uint64_t& next_pidx,
                                        int64_t& prev_pts, OfflineFrame& out, std::string& err, const GstSampleExtractor& extract) {
    if (stop && stop()) return OfflineReadStatus::Cancelled;
    if (first) { out = std::move(*first); first.reset(); return OfflineReadStatus::Frame; }
    const auto dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(std::max(1, timeout_ms));
    for (;;) {
        if (stop && stop()) return OfflineReadStatus::Cancelled;
        const int slice = static_cast<int>(std::clamp<int64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(dl - std::chrono::steady_clock::now()).count(), 1, 50));
        if (GstSample* s = gst_app_sink_try_pull_sample(GST_APP_SINK(sink), static_cast<GstClockTime>(slice) * GST_MSECOND)) {
            const bool ok = extract ? extract(s, next_pidx, prev_pts, out, err) : gst_offline_extract_rgb(s, next_pidx, prev_pts, out, err);
            gst_sample_unref(s);
            if (!ok || pad_fatal(st, err)) return OfflineReadStatus::Error;
            prev_pts = out.media_pts_ns; ++next_pidx; return OfflineReadStatus::Frame;
        }
        if (stop && stop()) return OfflineReadStatus::Cancelled;
        if (auto es = check_end_state(pipe, sink, st, err); es != OfflineReadStatus::Timeout) return es;
        if (std::chrono::steady_clock::now() >= dl) return OfflineReadStatus::Timeout;
    }
}
bool GstOfflineBase::open(const OfflineStopCheck& stop, std::string& err) {
    if (!pipeline_ || !sink_) { err = "pipeline not built"; return false; }
    next_pidx_ = 1; prev_pts_ns_ = -1; first_frame_.reset();
    auto ext = [this](GstSample* s, uint64_t p, int64_t prev, OfflineFrame& o, std::string& e) { return extract_sample(s, p, prev, o, e); };
    if (!gst_offline_open_loop(pipeline_, sink_, pad_state_, stop, first_frame_, prev_pts_ns_, err, ext)) { close(); return false; }
    return true;
}
OfflineReadStatus GstOfflineBase::read(OfflineFrame& out, int ms, const OfflineStopCheck& stop, std::string& err) {
    if (!pipeline_ || !sink_) { err = "pipeline closed"; return OfflineReadStatus::Error; }
    auto ext = [this](GstSample* s, uint64_t p, int64_t prev, OfflineFrame& o, std::string& e) { return extract_sample(s, p, prev, o, e); };
    return gst_offline_read_loop(pipeline_, sink_, pad_state_, ms, stop, first_frame_, next_pidx_, prev_pts_ns_, out, err, ext);
}
void GstOfflineBase::close() { first_frame_.reset(); close_pad_state(pad_state_, pipeline_, sink_, in_fd_); pad_state_.reset(); }
}  // namespace vb
