// Shared GStreamer offline PadState & end-state helpers (M0-PR2, VB_WITH_GST).
#pragma once
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>
#include <gst/gst.h>
#include "sources/offline_source.h"
namespace vb {
struct SignalBinding { GstElement* elem = nullptr; gulong handler_id = 0; };
struct ProbeBinding { GstPad* pad = nullptr; gulong probe_id = 0; };
struct PadState {
    std::mutex pad_mu; std::condition_variable cv;
    bool closing = false, video_claimed = false, video_linking = false, video_linked = false, no_more_pads = false;
    int active_callbacks = 0; std::string fatal_err;
    GstElement *pipeline = nullptr, *video_target = nullptr;
    std::vector<SignalBinding> signals; std::vector<ProbeBinding> probes;
    std::shared_ptr<void> extra;
    std::function<void()> hook_before_enter, hook_after_dynamic_register, hook_before_no_more_pads_wait;
};
struct PadCallbackGuard {
    std::shared_ptr<PadState> st; bool entered = false;
    explicit PadCallbackGuard(std::shared_ptr<PadState> s) : st(std::move(s)) {
        if (!st) return;
        if (st->hook_before_enter) st->hook_before_enter();
        std::lock_guard<std::mutex> lk(st->pad_mu); if (!st->closing) { ++st->active_callbacks; entered = true; }
    }
    ~PadCallbackGuard() { if (!entered) return; std::lock_guard<std::mutex> lk(st->pad_mu); if (--st->active_callbacks == 0) st->cv.notify_all(); }
    explicit operator bool() const { return entered; }
};
using GstSampleExtractor = std::function<bool(GstSample*, uint64_t, int64_t, OfflineFrame&, std::string&)>;
void destroy_pad_state_closure(gpointer data, GClosure*);
void destroy_pad_state_probe(gpointer data);
bool connect_pad_signal(const std::shared_ptr<PadState>& st, GstElement* elem, const char* sig, GCallback cb);
bool add_pad_probe_tracked(const std::shared_ptr<PadState>& st, GstPad* pad, GstPadProbeType mask, GstPadProbeCallback cb);
void close_pad_state(const std::shared_ptr<PadState>& st, GstElement*& pipeline, GstElement*& sink, int& in_fd);
gboolean gst_offline_autoplug_continue(GstElement*, GstPad*, GstCaps* caps, gpointer ud);
gboolean gst_offline_autoplug_continue_demux(GstElement*, GstPad*, GstCaps* caps, gpointer ud);
void gst_offline_pad_added(GstElement*, GstPad* pad, gpointer ud);
void gst_offline_pad_added_hw_parse(GstElement*, GstPad* pad, gpointer ud);
void gst_offline_no_more_pads(GstElement*, gpointer ud);
bool gst_offline_connect_demux(const std::shared_ptr<PadState>& st, GstElement* decodebin, bool hw_parse);
bool gst_offline_check_pts(GstBuffer* buf, int64_t prev_pts, int64_t& pts_ns, std::string& err);
bool gst_offline_extract_rgb(GstSample* s, uint64_t pidx, int64_t prev_pts, OfflineFrame& out, std::string& err);
bool gst_offline_open_loop(GstElement* pipeline, GstElement* sink, const std::shared_ptr<PadState>& st,
                           const OfflineStopCheck& stop, std::optional<OfflineFrame>& first, int64_t& prev_pts,
                           std::string& err, const GstSampleExtractor& extract = {});
OfflineReadStatus gst_offline_read_loop(GstElement* pipeline, GstElement* sink, const std::shared_ptr<PadState>& st,
                                        int timeout_ms, const OfflineStopCheck& stop, std::optional<OfflineFrame>& first,
                                        uint64_t& next_pidx, int64_t& prev_pts, OfflineFrame& out, std::string& err,
                                        const GstSampleExtractor& extract = {});
class GstOfflineBase : public OfflineSource {
public:
    ~GstOfflineBase() override { close(); }
    bool open(const OfflineStopCheck& stop, std::string& err) override;
    OfflineReadStatus read(OfflineFrame& out, int ms, const OfflineStopCheck& stop, std::string& err) override;
    void close() override;
    const char* pts_source() const override { return "media_pts"; }
protected:
    virtual bool extract_sample(GstSample* s, uint64_t pidx, int64_t prev_pts, OfflineFrame& out, std::string& err) = 0;
    virtual void on_open_reset() {}
    virtual bool check_eos(std::string&) { return true; }
    virtual void on_closed() {}
    int in_fd_ = -1; GstElement *pipeline_ = nullptr, *sink_ = nullptr;
    std::shared_ptr<PadState> pad_state_; std::optional<OfflineFrame> first_frame_;
    uint64_t next_pidx_ = 1; int64_t prev_pts_ns_ = -1;
};
}  // namespace vb
