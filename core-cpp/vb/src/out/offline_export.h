// Local single-owner offline batch exporter (--offline-export, M0-PR2).
#pragma once
#include <chrono>
#include <csignal>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <poll.h>
#include <string>
#include <sys/types.h>
#include "sources/offline_source.h"
#include "vb/backend.h"
namespace vb {
enum class StopReason { None = 0, SignalInt, SignalTerm, Timeout, OpenTimeout, IoError, RunError };
int stop_reason_exit_code(StopReason r);
struct OfflineExportOpts { std::string config_path, out_path; double max_seconds = 0.0, open_timeout_s = 0.0; };
struct OfflineOps {
    using TimePoint = std::chrono::steady_clock::time_point;
    std::function<TimePoint()> now;
    std::function<int(int, const sigset_t*, sigset_t*)> sigmask_fn;
    std::function<int()> poll_signal;
    std::function<int(struct pollfd*, int)> poll_fd;
    std::function<ssize_t(int, const void*, size_t)> write_fd;
    std::function<int(int)> fsync_fd, close_fd;
    std::function<std::unique_ptr<Backend>(const std::string&, const std::string&, std::string&)> backend_factory;
    std::function<std::unique_ptr<OfflineSource>(const OfflineSourceSpec&, std::string&)> source_factory;
    std::function<void(int, TimePoint)> on_cancel_tail_poll;
    bool skip_sigmask = false; int stdout_fd_override = -1;
};
class OfflineStopLatch {
public:
    using TimePoint = std::chrono::steady_clock::time_point;
    OfflineStopLatch(std::function<TimePoint()> now_fn, std::function<int()> sig_fn, std::optional<TimePoint> global_dl);
    bool poll_stop(std::optional<TimePoint> open_dl = std::nullopt);
    void latch(StopReason r, const std::string& msg);
    StopReason reason() const { return reason_; }
    const std::string& error() const { return error_; }
    bool has_global_deadline() const { return global_deadline_.has_value(); }
    int64_t remaining_global_ms() const;
private:
    std::function<TimePoint()> now_; std::function<int()> poll_sig_;
    std::optional<TimePoint> global_deadline_; StopReason reason_ = StopReason::None; std::string error_;
};
bool format_offline_frame_line(const std::string& source_url, const std::string& stream_id, int64_t stream_epoch,
                               uint64_t pidx, int64_t pts_ns, int32_t src_w, int32_t src_h, int mh, int mw,
                               const DetectionResult& res, std::string& out_line, uint64_t& degen, std::string& err);
int run_offline_export(const OfflineExportOpts& opts, const OfflineOps* custom_ops = nullptr);
}  // namespace vb
