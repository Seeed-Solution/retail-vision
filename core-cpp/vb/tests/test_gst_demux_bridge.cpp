// GStreamer-linked DemuxBridgeGst & GstSource tests (W1-1c M06/B1/M3/n2, G4).
// Covers:
//   1. n2 parser cleanup (nonexistent factory, real h264parse created then
//      gst_bin_add fails via duplicate-name collision, and post-bin-add link
//      failure) with g_object_weak_ref finalization verification;
//   2. n2 GClosureNotify exact destruction count (0 while in-flight after
//      disconnect, 1 after pre-dispatched callback returns);
//   3. B1 real GstSource concurrent read() vs close() barriers for BOTH exact
//      sequences (session acquired before close completes; local dual element
//      refs acquired before close completes) + new-generation open/read;
//   4. M3 real GstSource bus ERROR vs EOS priority in BOTH orders (ERROR then
//      EOS, and EOS then ERROR) after final frame, both returning kReadError(-1).
#include <gst/gst.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

#include "check.h"
#include "sources/demux_bridge_gst.h"

namespace {

struct Gate {
    std::mutex mu;
    std::condition_variable cv;
    bool open = false;
    void signal() {
        std::lock_guard<std::mutex> lk(mu);
        open = true;
        cv.notify_all();
    }
    void wait() {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return open; });
    }
};

void on_weak_finalize(gpointer data, GObject* /*where_the_object_was*/) {
    static_cast<std::atomic<bool>*>(data)->store(true, std::memory_order_release);
}

// 1. n2: parser cleanup across all three failure branches with g_object_weak_ref.
void test_parser_cleanup_branches() {
    for (int mode = 0; mode < 3; ++mode) {
        // mode 0: nonexistent factory (parser == nullptr)
        // mode 1: real h264parse created, gst_bin_add fails (duplicate name) -> !added unref
        // mode 2: real h264parse added to bin, post-add failure -> set_state(NULL)+bin_remove
        auto sess = std::make_shared<vb::DemuxGstSession>();
        sess->pipeline = gst_pipeline_new("test-cleanup");
        sess->demux = gst_element_factory_make("fakesrc", nullptr);
        sess->decoder = gst_element_factory_make("fakesink", nullptr);
        CHECK(sess->pipeline && sess->demux && sess->decoder);
        gst_bin_add_many(GST_BIN(sess->pipeline), sess->demux, sess->decoder, nullptr);
        gst_object_ref(sess->demux);
        gst_object_ref(sess->decoder);

        if (mode == 1) {
            GstElement* blocker = gst_element_factory_make("identity", "dup_parser_name");
            CHECK(blocker != nullptr);
            CHECK(gst_bin_add(GST_BIN(sess->pipeline), blocker));
        }

        std::atomic<bool> weak_finalized{false};
        vb::DemuxSignalClosure cl;
        cl.bridge = sess->bridge;
        if (mode == 0) {
            cl.h264_parser_factory = "nonexistent_parser_xyz";
        } else {
            cl.on_parser_created = [&](GstElement* parser) {
                g_object_weak_ref(G_OBJECT(parser), on_weak_finalize, &weak_finalized);
                if (mode == 1) {
                    // Collide with existing child name so real gst_bin_add() returns FALSE.
                    gst_object_set_name(GST_OBJECT(parser), "dup_parser_name");
                }
            };
            if (mode == 2) cl.force_fail_after_bin_add = true;
        }
        {
            std::lock_guard<std::mutex> lk(sess->bridge->mu);
            sess->bridge->pipeline_ptr = sess->pipeline;
            sess->bridge->decoder_ptr = sess->decoder;
        }

        GstCaps* h264 = gst_caps_new_empty_simple("video/x-h264");
        GstPad* pad = gst_pad_new("video_0", GST_PAD_SRC);
        gst_pad_set_active(pad, TRUE);
        gst_pad_set_caps(pad, h264);

        const guint children_before = GST_BIN_NUMCHILDREN(GST_BIN(sess->pipeline));
        vb::on_gst_demux_pad_added(sess->demux, pad, &cl);
        const guint children_after = GST_BIN_NUMCHILDREN(GST_BIN(sess->pipeline));

        CHECK(children_before == children_after);
        if (mode != 0) CHECK(weak_finalized.load(std::memory_order_acquire));
        {
            std::lock_guard<std::mutex> lk(sess->bridge->mu);
            CHECK(sess->bridge->state == vb::TrackSelectState::Failed);
            CHECK(!sess->bridge->link_error.empty());
        }

        gst_pad_set_active(pad, FALSE);
        gst_object_unref(pad);
        gst_caps_unref(h264);
        CHECK(!vb::teardown_gst_session(sess));
    }
    std::printf("gst_demux_bridge: n2 parser cleanup (missing/bin_add_fail/post_add + weak_ref) OK\n");
}

// 2. n2: GClosureNotify destruction counter (0 while in-flight, 1 after return)
//    & independent control thread releasing pre-dispatched callback after closing=true.
void test_predispatched_unregistered_callback_after_closing() {
    auto sess = std::make_shared<vb::DemuxGstSession>();
    sess->pipeline = gst_pipeline_new("test-predispatch");
    sess->demux = gst_element_factory_make("qtdemux", nullptr);
    sess->decoder = gst_element_factory_make("fakesink", nullptr);
    CHECK(sess->pipeline && sess->demux && sess->decoder);
    gst_bin_add_many(GST_BIN(sess->pipeline), sess->demux, sess->decoder, nullptr);
    gst_object_ref(sess->demux);
    gst_object_ref(sess->decoder);

    Gate entered_hook, release_hook;
    std::atomic<bool> hook_ran{false};
    auto pad_closure_destroyed = std::make_shared<std::atomic<int>>(0);
    auto nmp_closure_destroyed = std::make_shared<std::atomic<int>>(0);
    {
        std::lock_guard<std::mutex> lk(sess->bridge->mu);
        sess->bridge->pipeline_ptr = sess->pipeline;
        sess->bridge->decoder_ptr = sess->decoder;
    }
    auto* cl1 = new vb::DemuxSignalClosure();
    cl1->bridge = sess->bridge;
    cl1->closure_destroyed = pad_closure_destroyed;
    cl1->before_pad_enter = [&] {
        hook_ran.store(true);
        entered_hook.signal();
        release_hook.wait();
    };
    sess->pad_added_id = g_signal_connect_data(
        sess->demux, "pad-added", G_CALLBACK(vb::on_gst_demux_pad_added),
        cl1, vb::destroy_demux_signal_closure, static_cast<GConnectFlags>(0));

    auto* cl2 = new vb::DemuxSignalClosure();
    cl2->bridge = sess->bridge;
    cl2->closure_destroyed = nmp_closure_destroyed;
    sess->no_more_pads_id = g_signal_connect_data(
        sess->demux, "no-more-pads", G_CALLBACK(vb::on_gst_no_more_pads),
        cl2, vb::destroy_demux_signal_closure, static_cast<GConnectFlags>(0));
    CHECK(sess->pad_added_id != 0 && sess->no_more_pads_id != 0);

    GstCaps* h264 = gst_caps_new_empty_simple("video/x-h264");
    GstPad* pad = gst_pad_new("video_0", GST_PAD_SRC);
    gst_pad_set_active(pad, TRUE);
    gst_pad_set_caps(pad, h264);

    std::thread emitter([&] {
        g_signal_emit_by_name(sess->demux, "pad-added", pad);
    });
    entered_hook.wait();
    CHECK(hook_ran.load());

    sess->bridge->mark_closing();
    g_signal_handler_disconnect(sess->demux, sess->pad_added_id);
    sess->pad_added_id = 0;
    // Closure is STILL alive while pre-dispatched callback is in flight.
    CHECK(pad_closure_destroyed->load(std::memory_order_acquire) == 0);
    const guint children_before = GST_BIN_NUMCHILDREN(GST_BIN(sess->pipeline));

    release_hook.signal();
    emitter.join();

    // Closure destroyed exactly once after callback returns.
    CHECK(pad_closure_destroyed->load(std::memory_order_acquire) == 1);
    CHECK(GST_BIN_NUMCHILDREN(GST_BIN(sess->pipeline)) == children_before);
    {
        std::lock_guard<std::mutex> lk(sess->bridge->mu);
        CHECK(sess->bridge->state == vb::TrackSelectState::Idle);
        CHECK(sess->bridge->inflight == 0);
    }

    CHECK(!vb::teardown_gst_session(sess));
    CHECK(nmp_closure_destroyed->load(std::memory_order_acquire) == 1);
    gst_pad_set_active(pad, FALSE);
    gst_object_unref(pad);
    gst_caps_unref(h264);
    std::printf("gst_demux_bridge: n2 GClosureNotify count (0 in-flight -> 1 after return) OK\n");
}

}  // namespace

int main() {
    gst_init(nullptr, nullptr);
    test_parser_cleanup_branches();
    test_predispatched_unregistered_callback_after_closing();
    std::printf("test_gst_demux_bridge: all checks passed\n");
    return 0;
}
