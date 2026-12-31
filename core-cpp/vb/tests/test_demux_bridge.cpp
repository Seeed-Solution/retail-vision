// Pure-C++ deterministic unit tests for DemuxBridgeCore & SessionController
// (W1-1c M06: M1 null/concurrent close, n1 final deadline, R5-M2 dual-track
// race, quarantine, generation isolation). Zero GStreamer dependency (G1 + G4).
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

#include "check.h"
#include "sources/demux_bridge_core.h"

namespace {

struct FakeSession : public vb::SessionBase {
    std::atomic<int> teardown_calls{0};
    bool wedge_on_teardown = false;
};

struct Gate {
    std::mutex mu;
    std::condition_variable cv;
    bool open = false;
    void signal() { std::lock_guard<std::mutex> lk(mu); open = true; cv.notify_all(); }
    void wait() { std::unique_lock<std::mutex> lk(mu); cv.wait(lk, [&] { return open; }); }
};

void test_null_and_concurrent_close() {
    auto td = [](const std::shared_ptr<FakeSession>& s) {
        s->teardown_calls.fetch_add(1);
        return s->wedge_on_teardown;
    };
    auto ready_step = [](const std::shared_ptr<FakeSession>&, int, std::string&) {
        return vb::StartStepResult::Ready;
    };
    // (a) close before opening; (b) consecutive close() calls
    {
        vb::SessionController<FakeSession> ctl;
        ctl.close_impl(false, td);
        ctl.close_impl(false, td);
        CHECK(!ctl.is_playing() && ctl.active_session_for_test() == nullptr);
    }
    // (c) open_until failure rollback followed by close()
    {
        vb::SessionController<FakeSession> ctl;
        std::shared_ptr<FakeSession> built;
        std::string err; bool nr = false;
        bool ok = ctl.open_until(
            vb::steady_now_s() + 2.0,
            [&](std::string&, bool*) { built = std::make_shared<FakeSession>(); return built; },
            [](const std::shared_ptr<FakeSession>&, int, std::string& e) {
                e = "boom"; return vb::StartStepResult::RetryableFail;
            },
            td, err, &nr);
        CHECK(!ok && built != nullptr && built->teardown_calls == 1);
        ctl.close_impl(false, td);
        CHECK(built->teardown_calls == 1 && ctl.active_session_for_test() == nullptr);
    }
    // (d) shutdown() followed by close() (~Source())
    {
        vb::SessionController<FakeSession> ctl;
        ctl.close_impl(true, td);
        CHECK(ctl.is_shutdown());
        ctl.close_impl(false, td);
        std::string err; bool nr = false;
        CHECK(!ctl.open_until(vb::steady_now_s() + 1.0,
                              [](std::string&, bool*) { return std::make_shared<FakeSession>(); },
                              ready_step, td, err, &nr) && nr);
    }
    // (e) concurrent close()/shutdown() while open_until() is inside build_fn
    {
        vb::SessionController<FakeSession> ctl;
        Gate in_build, release_build, close_done;
        std::shared_ptr<FakeSession> built;
        std::atomic<bool> open_res{true};
        std::thread t_open([&] {
            std::string err; bool nr = false;
            open_res = ctl.open_until(
                vb::steady_now_s() + 5.0,
                [&](std::string&, bool*) {
                    in_build.signal(); release_build.wait();
                    built = std::make_shared<FakeSession>();
                    return built;
                },
                ready_step, td, err, &nr);
        });
        in_build.wait();
        std::thread t_close([&] { ctl.close_impl(true, td); close_done.signal(); });
        std::this_thread::sleep_for(std::chrono::milliseconds(30));
        CHECK(!close_done.open);
        release_build.signal();
        t_open.join(); t_close.join();
        CHECK(!open_res.load() && !ctl.is_playing() && ctl.active_session_for_test() == nullptr);
        CHECK(built != nullptr && built->teardown_calls == 1);
    }
    std::printf("demux_bridge: M1 null-safe & concurrent close (5 scenarios) OK\n");
}

void test_final_deadline_recheck() {
    std::atomic<double> fake_now{100.0};
    vb::SessionController<FakeSession> ctl(nullptr, [&] { return fake_now.load(); });
    std::shared_ptr<FakeSession> built;
    ctl.set_pre_commit_hook_for_test([&] { fake_now.store(105.0); });
    std::string err; bool nr = false;
    bool ok = ctl.open_until(
        102.0,
        [&](std::string&, bool*) { built = std::make_shared<FakeSession>(); return built; },
        [](const std::shared_ptr<FakeSession>&, int, std::string&) { return vb::StartStepResult::Ready; },
        [](const std::shared_ptr<FakeSession>& s) { s->teardown_calls++; return false; },
        err, &nr);
    CHECK(!ok && !nr && err == "open timeout");
    CHECK(!ctl.is_playing() && ctl.active_session_for_test() == nullptr);
    CHECK(built != nullptr && built->teardown_calls == 1);
    std::printf("demux_bridge: n1 controllable-clock final deadline check OK\n");
}

void test_dual_supported_video_tracks_race() {
    for (bool first_succeeds : {true, false}) {
        vb::DemuxBridgeCore b;
        Gate first_claimed, allow_first_finish;
        std::atomic<int> link_attempts{0};
        auto worker = [&](bool is_first) {
            vb::DemuxBridgeCore::PadEntryGuard guard(b);
            if (!guard.enter() || !b.try_claim_link()) return;
            link_attempts.fetch_add(1);
            if (is_first) {
                first_claimed.signal(); allow_first_finish.wait();
                if (first_succeeds) b.finish_link_ok();
                else b.finish_link_failed("first track link failed");
            } else {
                b.finish_link_ok();
            }
        };
        std::thread t1(worker, true);
        first_claimed.wait();
        std::thread t2(worker, false);
        t2.join();
        allow_first_finish.signal();
        t1.join();
        b.on_no_more_pads();
        CHECK(link_attempts.load() == 1);
        std::lock_guard<std::mutex> lk(b.mu);
        if (first_succeeds) CHECK(b.state == vb::TrackSelectState::Linked);
        else CHECK(b.state == vb::TrackSelectState::Failed && b.error == "first track link failed");
    }
    std::printf("demux_bridge: R5-M2 dual supported video track race OK\n");
}

void test_track_selection_and_quarantine() {
    {
        vb::DemuxBridgeCore b;
        Gate entered, release;
        std::thread t_pad([&] {
            vb::DemuxBridgeCore::PadEntryGuard g(b);
            CHECK(g.enter()); entered.signal(); release.wait();
            CHECK(b.try_claim_link()); b.finish_link_ok();
        });
        entered.wait();
        b.on_no_more_pads();
        { std::lock_guard<std::mutex> lk(b.mu); CHECK(b.state == vb::TrackSelectState::Idle); }
        release.signal(); t_pad.join();
        std::lock_guard<std::mutex> lk(b.mu);
        CHECK(b.state == vb::TrackSelectState::Linked);
    }
    {
        vb::DemuxBridgeCore b_audio;
        b_audio.on_no_more_pads();
        CHECK(b_audio.state == vb::TrackSelectState::Failed &&
              b_audio.error.find("no supported") != std::string::npos);
        vb::DemuxBridgeCore b_mpeg4;
        { vb::DemuxBridgeCore::PadEntryGuard g(b_mpeg4); CHECK(g.enter()); b_mpeg4.record_rejected_video_codec("video/mpeg"); }
        b_mpeg4.on_no_more_pads();
        CHECK(b_mpeg4.state == vb::TrackSelectState::Failed &&
              b_mpeg4.error.find("video/mpeg") != std::string::npos);
    }
    {
        vb::SessionController<FakeSession> ctl;
        std::string err; bool nr = false;
        auto ready = [](const std::shared_ptr<FakeSession>&, int, std::string&) { return vb::StartStepResult::Ready; };
        auto td = [](const std::shared_ptr<FakeSession>& s) { s->teardown_calls++; return false; };
        CHECK(ctl.open_until(vb::steady_now_s() + 2.0,
                             [](std::string&, bool*) { return std::make_shared<FakeSession>(); },
                             ready, td, err, &nr));
        auto gen1 = ctl.acquire_for_read();
        CHECK(gen1 != nullptr);
        CHECK(ctl.open_until(vb::steady_now_s() + 2.0,
                             [](std::string&, bool*) {
                                 auto s = std::make_shared<FakeSession>(); s->wedge_on_teardown = true; return s;
                             },
                             ready, td, err, &nr) && gen1->teardown_calls == 1);
        auto gen2 = ctl.acquire_for_read();
        CHECK(gen2 != nullptr && gen2 != gen1);
        { std::lock_guard<std::mutex> lk(gen1->read_mu); gen1->eos = true; gen1->failed = "late gen1 error"; }
        { std::lock_guard<std::mutex> lk(gen2->read_mu); CHECK(!gen2->eos && gen2->failed.empty()); }

        const size_t q_before = vb::QuarantineRegistry::instance().size();
        ctl.close_impl(false, [](const std::shared_ptr<FakeSession>& s) {
            s->teardown_calls++; return s->wedge_on_teardown;
        });
        CHECK(ctl.is_wedged() && vb::QuarantineRegistry::instance().size() == q_before + 1);
        CHECK(!ctl.open_until(vb::steady_now_s() + 1.0,
                              [](std::string&, bool*) { return std::make_shared<FakeSession>(); },
                              ready, [](const std::shared_ptr<FakeSession>&) { return false; },
                              err, &nr) && nr);
    }
    std::printf("demux_bridge: ordering, isolation & QuarantineRegistry OK\n");
}

}  // namespace

int main() {
    test_null_and_concurrent_close();
    test_final_deadline_recheck();
    test_dual_supported_video_tracks_race();
    test_track_selection_and_quarantine();
    std::printf("test_demux_bridge: all checks passed\n");
    return 0;
}
