// GStreamer thin adapter over DemuxBridgeCore (W1-1c M06, VB_WITH_GST=ON only).
// Uses g_signal_connect_data + 2-arg GClosureNotify for closure lifetime safety,
// enforces single-track Idle->Linking->Linked/Failed selection, and cleans up
// parsers according to whether gst_bin_add succeeded.
#pragma once

#include <gst/app/gstappsink.h>
#include <gst/gst.h>
#include <gst/video/video.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <string>

#include "sources/demux_bridge_core.h"
#include "sources/gst_parser_util.h"
#include "vb/backend.h"

namespace vb {

enum class GstAcquireStatus { Ok, Eof, Error };

struct DemuxGstSession : public SessionBase {
    GstElement* pipeline = nullptr;
    GstElement* demux = nullptr;
    GstElement* decoder = nullptr;
    GstElement* sink = nullptr;
    gulong pad_added_id = 0;
    gulong no_more_pads_id = 0;
    bool require_demux_link = false;  // true for qtdemux dynamic pad; false for static/RTSP
    bool started_requested = false;
    bool playing_requested = false;
    double last_frame_end_mono_s = 0.0;
    std::mutex eos_mu;
    std::condition_variable eos_cv;
    bool eos_abort = false;

    // Atomically checks session state & acquires dual refs under read_mu (B1).
    GstAcquireStatus acquire_elements(GstElement*& sink_out, GstElement*& pipeline_out) {
        sink_out = nullptr;
        pipeline_out = nullptr;
        std::lock_guard<std::mutex> lk(read_mu);
        if (!failed.empty()) return GstAcquireStatus::Error;
        if (eos) return GstAcquireStatus::Eof;
        if (!sink || !pipeline) return GstAcquireStatus::Error;
        sink_out = GST_ELEMENT(gst_object_ref(sink));
        pipeline_out = GST_ELEMENT(gst_object_ref(pipeline));
        return GstAcquireStatus::Ok;
    }
};

struct DemuxSignalClosure {
    std::shared_ptr<DemuxBridgeCore> bridge;
    // Optional test hook invoked BEFORE PadEntryGuard::enter() to test
    // already-dispatched unregistered callbacks released after closing=true.
    std::function<void()> before_pad_enter;
    // Optional test hook invoked immediately after gst_element_factory_make
    // (before gst_bin_add) for weak-ref & bin-add failure observation (n2).
    std::function<void(GstElement*)> on_parser_created;
    // Optional destruction counter incremented in GClosureNotify (n2).
    std::shared_ptr<std::atomic<int>> closure_destroyed;
    // Optional factory overrides for failure-path testing.
    std::string h264_parser_factory = "h264parse";
    std::string h265_parser_factory = "h265parse";
    bool force_fail_after_bin_add = false;
};

inline void destroy_demux_signal_closure(gpointer data, GClosure* /*closure*/) {
    auto* cl = static_cast<DemuxSignalClosure*>(data);
    if (cl && cl->closure_destroyed) {
        cl->closure_destroyed->fetch_add(1, std::memory_order_acq_rel);
    }
    delete cl;
}

inline void on_gst_no_more_pads(GstElement* /*demux*/, gpointer user_data) {
    auto* cl = static_cast<DemuxSignalClosure*>(user_data);
    if (!cl || !cl->bridge) return;
    cl->bridge->on_no_more_pads();
}

inline void on_gst_demux_pad_added(GstElement* /*demux*/, GstPad* pad, gpointer user_data) {
    auto* cl = static_cast<DemuxSignalClosure*>(user_data);
    if (!cl || !cl->bridge) return;
    if (cl->before_pad_enter) cl->before_pad_enter();

    DemuxBridgeCore::PadEntryGuard guard(*cl->bridge);
    if (!guard.enter()) return;

    GstCaps* caps = gst_pad_get_current_caps(pad);
    if (!caps) caps = gst_pad_query_caps(pad, nullptr);
    if (!caps || gst_caps_is_empty(caps) || gst_caps_is_any(caps) ||
        gst_caps_get_size(caps) == 0) {
        if (caps) gst_caps_unref(caps);
        return;
    }
    const char* name = gst_structure_get_name(gst_caps_get_structure(caps, 0));
    if (!name || !g_str_has_prefix(name, "video/")) {
        gst_caps_unref(caps);
        return;
    }

    const char* parser_factory = nullptr;
    if (std::strcmp(name, "video/x-h264") == 0) {
        parser_factory = cl->h264_parser_factory.c_str();
    } else if (std::strcmp(name, "video/x-h265") == 0) {
        parser_factory = cl->h265_parser_factory.c_str();
    } else {
        cl->bridge->record_rejected_video_codec(name);
        gst_caps_unref(caps);
        return;
    }

    // Exclusive Idle -> Linking claim + ref acquisition under bridge->mu.
    GstElement* pl = nullptr;
    GstElement* dec = nullptr;
    {
        std::lock_guard<std::mutex> lk(cl->bridge->mu);
        if (cl->bridge->closing || cl->bridge->state != TrackSelectState::Idle ||
            !cl->bridge->pipeline_ptr || !cl->bridge->decoder_ptr) {
            gst_caps_unref(caps);
            return;
        }
        cl->bridge->state = TrackSelectState::Linking;
        pl = GST_ELEMENT(gst_object_ref(GST_OBJECT(cl->bridge->pipeline_ptr)));
        dec = GST_ELEMENT(gst_object_ref(GST_OBJECT(cl->bridge->decoder_ptr)));
    }

    // Outside bridge->mu: build parser, add to bin, link, sync state.
    // Sink the floating ref upfront so our local handle owns exactly one normal
    // ref regardless of whether gst_bin_add() succeeds or fails (n2).
    GstElement* parser = gst_element_factory_make(parser_factory, nullptr);
    if (parser) {
        gst_object_ref_sink(parser);
        resend_parameter_sets_with_idr(parser);
        if (cl->on_parser_created) cl->on_parser_created(parser);
    }
    GstPad* parser_sink = nullptr;
    bool added = false;
    std::string link_err;

    if (!parser) {
        link_err = std::string("GStreamer parser element unavailable: ") + parser_factory;
    } else if (!gst_bin_add(GST_BIN(pl), parser)) {
        link_err = std::string("gst_bin_add failed for ") + parser_factory;
    } else {
        added = true;
        if (cl->force_fail_after_bin_add) {
            link_err = "injected failure after gst_bin_add";
        } else if ((parser_sink = gst_element_get_static_pad(parser, "sink")) == nullptr) {
            link_err = std::string("parser has no sink pad: ") + parser_factory;
        } else if (!gst_element_link(parser, dec)) {
            link_err = std::string("failed to link ") + parser_factory + " -> decoder";
        } else if (gst_pad_link(pad, parser_sink) != GST_PAD_LINK_OK) {
            link_err = std::string("failed to link demux pad -> ") + parser_factory;
        } else if (!gst_element_sync_state_with_parent(parser)) {
            link_err = std::string("failed to sync state for ") + parser_factory;
        }
    }

    if (parser_sink) gst_object_unref(parser_sink);
    gst_caps_unref(caps);

    if (!link_err.empty()) {
        if (parser) {
            if (added) {
                gst_element_set_state(parser, GST_STATE_NULL);
                gst_bin_remove(GST_BIN(pl), parser);
            }
            gst_object_unref(parser);
        }
        gst_object_unref(dec);
        gst_object_unref(pl);
        cl->bridge->finish_link_failed(link_err);
        return;
    }

    if (parser) gst_object_unref(parser);
    gst_object_unref(dec);
    gst_object_unref(pl);
    cl->bridge->finish_link_ok();
}

inline void connect_demux_signals(const std::shared_ptr<DemuxGstSession>& sess,
                                  const DemuxSignalClosure& proto) {
    if (!sess || !sess->demux || !sess->bridge) return;
    {
        std::lock_guard<std::mutex> lk(sess->bridge->mu);
        sess->bridge->pipeline_ptr = sess->pipeline;
        sess->bridge->decoder_ptr = sess->decoder;
    }
    auto* cl1 = new DemuxSignalClosure(proto);
    cl1->bridge = sess->bridge;
    sess->pad_added_id = g_signal_connect_data(
        sess->demux, "pad-added", G_CALLBACK(on_gst_demux_pad_added),
        cl1, destroy_demux_signal_closure, static_cast<GConnectFlags>(0));

    auto* cl2 = new DemuxSignalClosure(proto);
    cl2->bridge = sess->bridge;
    sess->no_more_pads_id = g_signal_connect_data(
        sess->demux, "no-more-pads", G_CALLBACK(on_gst_no_more_pads),
        cl2, destroy_demux_signal_closure, static_cast<GConnectFlags>(0));
}

// Implements W1-1c §3.3 steps 1-6. Returns true iff session was quarantined (wedged).
inline bool teardown_gst_session(const std::shared_ptr<DemuxGstSession>& sess,
                                 std::chrono::milliseconds inflight_wait = std::chrono::seconds(3)) {
    if (!sess) return false;
    if (sess->bridge) sess->bridge->mark_closing();
    {
        std::lock_guard<std::mutex> elk(sess->eos_mu);
        sess->eos_abort = true;
    }
    sess->eos_cv.notify_all();

    if (sess->demux) {
        if (sess->pad_added_id != 0) {
            g_signal_handler_disconnect(sess->demux, sess->pad_added_id);
            sess->pad_added_id = 0;
        }
        if (sess->no_more_pads_id != 0) {
            g_signal_handler_disconnect(sess->demux, sess->no_more_pads_id);
            sess->no_more_pads_id = 0;
        }
    }

    const bool drained = !sess->bridge || sess->bridge->wait_inflight_zero(inflight_wait);
    if (!drained) return true;  // wedged: keep pipeline/bridge/file_fd in QuarantineRegistry

    GstElement* pl_for_null = nullptr;
    {
        std::lock_guard<std::mutex> rlk(sess->read_mu);
        if (sess->pipeline) pl_for_null = GST_ELEMENT(gst_object_ref(sess->pipeline));
    }
    GstStateChangeReturn sr = GST_STATE_CHANGE_SUCCESS;
    if (pl_for_null) {
        sr = gst_element_set_state(pl_for_null, GST_STATE_NULL);
        gst_object_unref(pl_for_null);
    }
    if (sr == GST_STATE_CHANGE_FAILURE) {
        return true;  // wedged: QuarantineRegistry retains pipeline & file_fd
    }

    if (sess->bridge) {
        std::lock_guard<std::mutex> lk(sess->bridge->mu);
        sess->bridge->pipeline_ptr = nullptr;
        sess->bridge->decoder_ptr = nullptr;
    }
    // Detach and null all GstElement pointers under read_mu (B1) before unref
    // outside the lock so concurrent read() never observes a dangling pointer.
    GstElement* d_sink = nullptr;
    GstElement* d_decoder = nullptr;
    GstElement* d_demux = nullptr;
    GstElement* d_pipeline = nullptr;
    {
        std::lock_guard<std::mutex> rlk(sess->read_mu);
        d_sink = sess->sink; sess->sink = nullptr;
        d_decoder = sess->decoder; sess->decoder = nullptr;
        d_demux = sess->demux; sess->demux = nullptr;
        d_pipeline = sess->pipeline; sess->pipeline = nullptr;
    }
    if (d_sink) gst_object_unref(d_sink);
    if (d_decoder) gst_object_unref(d_decoder);
    if (d_demux) gst_object_unref(d_demux);
    if (d_pipeline) gst_object_unref(d_pipeline);
    sess->file_fd.reset();
    return false;
}

// Drain GstBus messages: GST_MESSAGE_ERROR strictly beats GST_MESSAGE_EOS.
inline void poll_gst_bus(GstElement* pipeline, std::string& err_out, bool& saw_eos) {
    err_out.clear();
    saw_eos = false;
    if (!pipeline) return;
    GstBus* bus = gst_element_get_bus(pipeline);
    if (!bus) return;
    GstMessage* msg = nullptr;
    while ((msg = gst_bus_pop(bus)) != nullptr) {
        if (GST_MESSAGE_TYPE(msg) == GST_MESSAGE_ERROR) {
            GError* e = nullptr;
            gchar* dbg = nullptr;
            gst_message_parse_error(msg, &e, &dbg);
            err_out = (e && e->message) ? e->message : "GStreamer pipeline error";
            if (e) g_error_free(e);
            g_free(dbg);
        } else if (GST_MESSAGE_TYPE(msg) == GST_MESSAGE_EOS) {
            saw_eos = true;
        }
        gst_message_unref(msg);
    }
    gst_object_unref(bus);
}

// Standard StartStepFn for DemuxGstSession (both static/RTSP and qtdemux file).
// Prerolls in GST_STATE_PAUSED first so frame 0 parks cleanly at appsink and
// demux pads finish linking before the pipeline clock starts on PAUSED->PLAYING.
// Live sources reporting GST_STATE_CHANGE_NO_PREROLL advance directly to PLAYING.
inline StartStepResult step_gst_session_start(const std::shared_ptr<DemuxGstSession>& sess,
                                              int slice_ms,
                                              std::string& err) {
    if (!sess || !sess->pipeline) {
        err = "pipeline not built";
        return StartStepResult::NonRetryableFail;
    }
    if (!sess->started_requested) {
        const GstStateChangeReturn sr =
            gst_element_set_state(sess->pipeline, GST_STATE_PAUSED);
        sess->started_requested = true;
        if (sr == GST_STATE_CHANGE_FAILURE) {
            std::string berr;
            bool beos = false;
            poll_gst_bus(sess->pipeline, berr, beos);
            err = berr.empty() ? "pipeline failed to preroll" : berr;
            return StartStepResult::RetryableFail;
        }
        if (sr == GST_STATE_CHANGE_NO_PREROLL) {
            sess->playing_requested = true;
            const GstStateChangeReturn pr =
                gst_element_set_state(sess->pipeline, GST_STATE_PLAYING);
            if (pr == GST_STATE_CHANGE_FAILURE) {
                std::string berr;
                bool beos = false;
                poll_gst_bus(sess->pipeline, berr, beos);
                err = berr.empty() ? "pipeline failed to go PLAYING" : berr;
                return StartStepResult::RetryableFail;
            }
        }
    }

    if (sess->require_demux_link && sess->bridge) {
        std::lock_guard<std::mutex> lk(sess->bridge->mu);
        if (sess->bridge->state == TrackSelectState::Failed) {
            err = sess->bridge->error.empty() ? "demux track selection failed"
                                              : sess->bridge->error;
            return StartStepResult::NonRetryableFail;
        }
    }

    GstState st = GST_STATE_VOID_PENDING;
    const GstStateChangeReturn wr = gst_element_get_state(
        sess->pipeline, &st, nullptr, static_cast<GstClockTime>(slice_ms) * GST_MSECOND);
    std::string berr;
    bool beos = false;
    poll_gst_bus(sess->pipeline, berr, beos);
    if (!berr.empty()) {
        err = berr;
        return StartStepResult::RetryableFail;
    }
    if (wr == GST_STATE_CHANGE_FAILURE) {
        err = "pipeline failed to reach PLAYING";
        return StartStepResult::RetryableFail;
    }

    bool demux_ok = true;
    if (sess->require_demux_link && sess->bridge) {
        std::lock_guard<std::mutex> lk(sess->bridge->mu);
        if (sess->bridge->state == TrackSelectState::Failed) {
            err = sess->bridge->error.empty() ? "demux track selection failed"
                                              : sess->bridge->error;
            return StartStepResult::NonRetryableFail;
        }
        demux_ok = (sess->bridge->state == TrackSelectState::Linked);
    }

    if (!sess->playing_requested) {
        if ((st == GST_STATE_PAUSED || wr == GST_STATE_CHANGE_NO_PREROLL) && demux_ok) {
            sess->playing_requested = true;
            const GstStateChangeReturn pr =
                gst_element_set_state(sess->pipeline, GST_STATE_PLAYING);
            if (pr == GST_STATE_CHANGE_FAILURE) {
                poll_gst_bus(sess->pipeline, berr, beos);
                err = berr.empty() ? "pipeline failed to go PLAYING" : berr;
                return StartStepResult::RetryableFail;
            }
            if (pr == GST_STATE_CHANGE_SUCCESS || pr == GST_STATE_CHANGE_NO_PREROLL) {
                return StartStepResult::Ready;
            }
        }
        return StartStepResult::Pending;
    }

    if (st == GST_STATE_PLAYING && demux_ok) return StartStepResult::Ready;
    return StartStepResult::Pending;
}

inline void record_file_frame_end(const std::shared_ptr<DemuxGstSession>& sess,
                                  double frame_mono_s,
                                  GstBuffer* buf,
                                  const GstVideoInfo* info) {
    if (!sess) return;
    double dur_s = 0.0;
    if (buf && GST_BUFFER_DURATION_IS_VALID(buf)) {
        dur_s = static_cast<double>(GST_BUFFER_DURATION(buf)) / 1e9;
    } else if (info && GST_VIDEO_INFO_FPS_N(info) > 0 && GST_VIDEO_INFO_FPS_D(info) > 0) {
        dur_s = static_cast<double>(GST_VIDEO_INFO_FPS_D(info)) /
                static_cast<double>(GST_VIDEO_INFO_FPS_N(info));
    }
    if (dur_s < 0.0) dur_s = 0.0;
    if (dur_s > 2.0) dur_s = 2.0;
    std::lock_guard<std::mutex> elk(sess->eos_mu);
    sess->last_frame_end_mono_s = frame_mono_s + dur_s;
}

// Pace the final frame's display duration before emitting kReadEof on
// controlled file:// clips so loop boundaries hold source FPS cadence while
// waking immediately on close()/shutdown() or timeout_ms.
inline bool wait_file_eos_tail(const std::shared_ptr<DemuxGstSession>& sess, int timeout_ms) {
    if (!sess) return true;
    std::unique_lock<std::mutex> lk(sess->eos_mu);
    if (sess->eos_abort || sess->last_frame_end_mono_s <= 0.0) return true;
    auto now_s = []() {
        return std::chrono::duration<double>(
                   std::chrono::steady_clock::now().time_since_epoch())
            .count();
    };
    const double rem = sess->last_frame_end_mono_s - now_s();
    if (rem <= 0.001) return true;
    const double cap = (timeout_ms == 0)
                           ? 0.0
                           : (timeout_ms > 0 ? static_cast<double>(timeout_ms) / 1000.0 : 1.0);
    const double wait_s = (cap < rem) ? cap : rem;
    if (wait_s <= 0.0) return false;
    const auto dur = std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::duration<double>(wait_s));
    sess->eos_cv.wait_for(lk, dur, [&] { return sess->eos_abort; });
    if (sess->eos_abort) return true;
    return now_s() + 0.002 >= sess->last_frame_end_mono_s;
}

// Shared empty-sample handler for all four GStreamer FrameSource backends:
// enforces GST_MESSAGE_ERROR strictly beating EOS regardless of bus order,
// unrefs caller's local sink/pipeline refs, and paces file:// EOS tail.
inline int handle_gst_empty_sample(const std::shared_ptr<DemuxGstSession>& sess,
                                   GstElement* sink,
                                   GstElement* pipeline,
                                   bool is_file,
                                   int timeout_ms) {
    const bool sink_eos = gst_app_sink_is_eos(GST_APP_SINK(sink));
    std::string berr;
    bool bus_eos = false;
    poll_gst_bus(pipeline, berr, bus_eos);
    gst_object_unref(sink);
    gst_object_unref(pipeline);
    bool need_eos = false;
    {
        std::lock_guard<std::mutex> lk(sess->read_mu);
        if (!berr.empty() || !sess->failed.empty()) {
            if (sess->failed.empty()) sess->failed = berr;
            return FrameSource::kReadError;
        }
        need_eos = sess->eos || sink_eos || bus_eos;
    }
    if (need_eos) {
        if (is_file && !wait_file_eos_tail(sess, timeout_ms)) {
            return FrameSource::kReadTimeout;
        }
        std::lock_guard<std::mutex> lk(sess->read_mu);
        sess->eos = true;
        return FrameSource::kReadEof;
    }
    return FrameSource::kReadTimeout;
}

}  // namespace vb
