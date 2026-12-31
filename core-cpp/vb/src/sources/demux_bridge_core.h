// Pure-C++ demux pad-selection and session lifecycle state machine (W1-1c M06).
// Zero GStreamer header dependencies; compiled and tested in both G1 and G4.
//
// Strict 3-level lock hierarchy:
//   Level 1: lifecycle_mu_  ->  Level 2: state_mu_  ->  Level 3: bridge->mu
// Never acquire a lower-numbered lock while holding a higher-numbered one.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "sources/file_url.h"

namespace vb {

enum class TrackSelectState : uint8_t {
    Idle = 0,
    Linking = 1,
    Linked = 2,
    Failed = 3,
};

struct DemuxBridgeCore {
    std::mutex mu;
    std::condition_variable cv;
    bool closing = false;
    TrackSelectState state = TrackSelectState::Idle;
    bool enumeration_done = false;
    int inflight_candidates = 0;
    int inflight = 0;
    std::string link_error;
    std::string rejected_video_codec;
    std::string error;

    // Optional opaque element pointers owned by the session and cleared under
    // `mu` on teardown once inflight == 0 (used by demux_bridge_gst.h).
    void* pipeline_ptr = nullptr;
    void* decoder_ptr = nullptr;

    void maybe_finalize_locked() {
        if (closing || !enumeration_done || inflight_candidates != 0 ||
            state == TrackSelectState::Linked) {
            return;
        }
        state = TrackSelectState::Failed;
        if (error.empty()) {
            if (!link_error.empty()) error = link_error;
            else if (!rejected_video_codec.empty())
                error = "unsupported video codec: " + rejected_video_codec;
            else
                error = "no supported H.264/H.265 video track found";
        }
        cv.notify_all();
    }

    void on_no_more_pads() {
        std::lock_guard<std::mutex> lk(mu);
        if (closing) return;
        enumeration_done = true;
        maybe_finalize_locked();
    }

    class PadEntryGuard {
    public:
        explicit PadEntryGuard(DemuxBridgeCore& b) : b_(b) {}
        ~PadEntryGuard() {
            if (!entered_) return;
            std::lock_guard<std::mutex> lk(b_.mu);
            --b_.inflight_candidates;
            --b_.inflight;
            b_.maybe_finalize_locked();
            b_.cv.notify_all();
        }
        PadEntryGuard(const PadEntryGuard&) = delete;
        PadEntryGuard& operator=(const PadEntryGuard&) = delete;

        bool enter() {
            std::lock_guard<std::mutex> lk(b_.mu);
            if (b_.closing) return false;
            ++b_.inflight_candidates;
            ++b_.inflight;
            entered_ = true;
            return true;
        }

    private:
        DemuxBridgeCore& b_;
        bool entered_ = false;
    };

    void record_rejected_video_codec(const std::string& codec) {
        std::lock_guard<std::mutex> lk(mu);
        if (rejected_video_codec.empty()) rejected_video_codec = codec;
    }

    bool try_claim_link() {
        std::lock_guard<std::mutex> lk(mu);
        if (closing || state != TrackSelectState::Idle) return false;
        state = TrackSelectState::Linking;
        return true;
    }

    void finish_link_ok() {
        std::lock_guard<std::mutex> lk(mu);
        if (state == TrackSelectState::Linking) {
            state = TrackSelectState::Linked;
            cv.notify_all();
        }
    }

    void finish_link_failed(const std::string& why) {
        std::lock_guard<std::mutex> lk(mu);
        if (state == TrackSelectState::Linking) {
            if (link_error.empty()) link_error = why;
            state = TrackSelectState::Failed;
            if (error.empty()) error = why;
            cv.notify_all();
        }
    }

    void mark_closing() {
        std::lock_guard<std::mutex> lk(mu);
        closing = true;
        cv.notify_all();
    }

    bool wait_inflight_zero(std::chrono::milliseconds timeout) {
        std::unique_lock<std::mutex> lk(mu);
        return cv.wait_for(lk, timeout, [&] { return inflight == 0; });
    }
};

// Process-lifetime quarantine for wedged sessions (teardown inflight timeout
// or GST_STATE_CHANGE_FAILURE): keeps bridge/pipeline/file_fd alive until exit.
class QuarantineRegistry {
public:
    static QuarantineRegistry& instance() {
        static QuarantineRegistry reg;
        return reg;
    }

    void add(std::shared_ptr<void> item) {
        if (!item) return;
        std::lock_guard<std::mutex> lk(mu_);
        items_.push_back(std::move(item));
    }

    size_t size() const {
        std::lock_guard<std::mutex> lk(mu_);
        return items_.size();
    }

private:
    mutable std::mutex mu_;
    std::vector<std::shared_ptr<void>> items_;
};

struct SessionBase {
    virtual ~SessionBase() = default;
    uint64_t session_id = 0;
    std::atomic<bool> teardown_done{false};
    std::shared_ptr<DemuxBridgeCore> bridge = std::make_shared<DemuxBridgeCore>();
    UniqueFd file_fd;

    // Per-generation read state: stale read() writes only to its own session.
    std::mutex read_mu;
    bool eos = false;
    std::string failed;
};

enum class StartStepResult : uint8_t {
    Pending = 0,
    Ready = 1,
    RetryableFail = 2,
    NonRetryableFail = 3,
};

inline double steady_now_s() {
    using namespace std::chrono;
    return duration_cast<duration<double>>(steady_clock::now().time_since_epoch()).count();
}

// Generic 3-level-lock session lifecycle controller (W1-1c §3.2).
template <typename SessionT>
class SessionController {
public:
    using ClockFn = std::function<double()>;
    using BuildFn = std::function<std::shared_ptr<SessionT>(std::string& err, bool* non_retryable)>;
    // Polls or advances startup up to slice_ms. Must NOT acquire state_mu_ or lifecycle_mu_.
    using StartStepFn = std::function<StartStepResult(
        const std::shared_ptr<SessionT>& sess, int slice_ms, std::string& err)>;
    // Called only under lifecycle_mu_, never under state_mu_. Returns true if wedged.
    using TeardownFn = std::function<bool(const std::shared_ptr<SessionT>& sess)>;

    explicit SessionController(std::atomic<bool>* external_shutdown = nullptr,
                               ClockFn clock_fn = steady_now_s)
        : shutdown_flag_(external_shutdown ? external_shutdown : &owned_shutdown_),
          clock_(std::move(clock_fn)) {}

    bool is_shutdown() const {
        return shutdown_flag_->load(std::memory_order_acquire);
    }

    bool is_wedged() const {
        std::lock_guard<std::mutex> lk(state_mu_);
        return wedged_;
    }

    bool is_playing() const {
        std::lock_guard<std::mutex> lk(state_mu_);
        return playing_ && active_session_ != nullptr;
    }

    std::shared_ptr<SessionT> active_session_for_test() const {
        std::lock_guard<std::mutex> lk(state_mu_);
        return active_session_;
    }

    // Read-path acquisition: only acquires state_mu_ (L2), never lifecycle_mu_.
    std::shared_ptr<SessionT> acquire_for_read() const {
        std::lock_guard<std::mutex> lk(state_mu_);
        if (!playing_ || !active_session_) return nullptr;
        return active_session_;
    }

    bool open_until(double deadline_mono_s,
                    const BuildFn& build_fn,
                    const StartStepFn& start_step_fn,
                    const TeardownFn& teardown_fn,
                    std::string& err,
                    bool* non_retryable = nullptr) {
        err.clear();
        if (non_retryable) *non_retryable = false;

        uint64_t my_cancel_gen = 0;
        {
            std::lock_guard<std::mutex> lk(state_mu_);
            if (wedged_ || is_shutdown()) {
                err = wedged_ ? "source wedged after teardown failure" : "source shut down";
                if (non_retryable) *non_retryable = true;
                return false;
            }
            my_cancel_gen = cancel_gen_;
        }

        std::lock_guard<std::mutex> llk(lifecycle_mu_);

        auto check_abort_locked = [&](bool* nr_out) -> bool {
            if (wedged_ || is_shutdown()) {
                err = wedged_ ? "source wedged after teardown failure" : "source shut down";
                if (nr_out) *nr_out = true;
                return true;
            }
            if (cancel_gen_ != my_cancel_gen) {
                err = "source open cancelled";
                return true;
            }
            if (clock_() >= deadline_mono_s) {
                if (err.empty()) err = "open timeout";
                return true;
            }
            return false;
        };

        std::shared_ptr<SessionT> old_sess;
        {
            std::lock_guard<std::mutex> lk(state_mu_);
            if (check_abort_locked(non_retryable)) return false;
            if (active_session_) {
                old_sess = std::move(active_session_);
                playing_ = false;
            }
        }
        if (old_sess) {
            if (teardown_once(old_sess, teardown_fn)) {
                std::lock_guard<std::mutex> lk(state_mu_);
                wedged_ = true;
                if (non_retryable) *non_retryable = true;
                err = "previous session wedged during teardown";
                return false;
            }
            std::lock_guard<std::mutex> lk(state_mu_);
            if (check_abort_locked(non_retryable)) return false;
        }

        bool build_nr = false;
        std::shared_ptr<SessionT> sess = build_fn(err, &build_nr);
        if (!sess) {
            if (build_nr && non_retryable) *non_retryable = true;
            return false;
        }

        {
            std::lock_guard<std::mutex> lk(state_mu_);
            if (check_abort_locked(non_retryable)) {
                // Built but never published: tear down outside state_mu_.
                sess->session_id = ++next_session_id_;
                // release state_mu_ below before teardown
                goto rollback_unpublished;
            }
            sess->session_id = ++next_session_id_;
            active_session_ = sess;
            playing_ = false;
        }

        for (;;) {
            {
                std::lock_guard<std::mutex> lk(state_mu_);
                if (check_abort_locked(non_retryable)) goto rollback_published;
            }
            const double rem_s = deadline_mono_s - clock_();
            if (rem_s <= 0.0) {
                if (err.empty()) err = "open timeout";
                goto rollback_published;
            }
            const int slice_ms = std::max(1, std::min(50, static_cast<int>(rem_s * 1000.0)));
            std::string step_err;
            const StartStepResult sr = start_step_fn(sess, slice_ms, step_err);
            if (sr == StartStepResult::Ready) {
                if (pre_commit_hook_) pre_commit_hook_();
                // Final atomic deadline & state re-check before publishing readable (n1).
                std::lock_guard<std::mutex> lk(state_mu_);
                if (!wedged_ && !is_shutdown() && cancel_gen_ == my_cancel_gen &&
                    active_session_ == sess && clock_() < deadline_mono_s) {
                    playing_ = true;
                    return true;
                }
                if (clock_() >= deadline_mono_s && err.empty()) err = "open timeout";
                else if (err.empty()) err = "source open cancelled";
                goto rollback_published;
            }
            if (sr == StartStepResult::NonRetryableFail || sr == StartStepResult::RetryableFail) {
                if (!step_err.empty()) err = step_err;
                if (sr == StartStepResult::NonRetryableFail && non_retryable)
                    *non_retryable = true;
                goto rollback_published;
            }
        }

    rollback_published:
        {
            std::lock_guard<std::mutex> lk(state_mu_);
            if (active_session_ == sess) {
                active_session_.reset();
                playing_ = false;
            }
        }
    rollback_unpublished:
        if (teardown_once(sess, teardown_fn)) {
            std::lock_guard<std::mutex> lk(state_mu_);
            wedged_ = true;
            if (non_retryable) *non_retryable = true;
        }
        return false;
    }

    // Null-safe close / shutdown (W1-1c §3.2 M1).
    void close_impl(bool permanent_shutdown, const TeardownFn& teardown_fn) {
        std::shared_ptr<SessionT> target;
        uint64_t target_id = 0;
        {
            std::lock_guard<std::mutex> lk(state_mu_);
            ++cancel_gen_;
            if (permanent_shutdown) {
                shutdown_flag_->store(true, std::memory_order_release);
            }
            target = active_session_;
            if (target) target_id = target->session_id;
        }
        if (target && target->bridge) {
            target->bridge->mark_closing();
        }
        // Unconditionally acquire lifecycle_mu_ so any in-flight open_until()
        // that hasn't published active_session_ yet finishes aborting.
        std::lock_guard<std::mutex> llk(lifecycle_mu_);
        if (target) {
            {
                std::lock_guard<std::mutex> lk(state_mu_);
                if (active_session_ && active_session_ == target &&
                    active_session_->session_id == target_id) {
                    active_session_.reset();
                    playing_ = false;
                }
            }
            if (teardown_once(target, teardown_fn)) {
                std::lock_guard<std::mutex> lk(state_mu_);
                wedged_ = true;
            }
        }
    }

    // Direct helper for tests/callers invoking teardown under lifecycle_mu_.
    static bool teardown_once(const std::shared_ptr<SessionT>& sess,
                              const TeardownFn& teardown_fn) {
        if (!sess || sess->teardown_done.exchange(true)) return false;
        const bool wedged = teardown_fn(sess);
        if (wedged) QuarantineRegistry::instance().add(sess);
        return wedged;
    }

    void set_pre_commit_hook_for_test(std::function<void()> hook) {
        pre_commit_hook_ = std::move(hook);
    }

private:
    std::atomic<bool> owned_shutdown_{false};
    std::atomic<bool>* shutdown_flag_;
    ClockFn clock_;
    mutable std::mutex lifecycle_mu_;  // L1
    mutable std::mutex state_mu_;      // L2
    std::shared_ptr<SessionT> active_session_;
    bool playing_ = false;
    bool wedged_ = false;
    uint64_t cancel_gen_ = 0;
    uint64_t next_session_id_ = 0;
    std::function<void()> pre_commit_hook_;
};

}  // namespace vb
