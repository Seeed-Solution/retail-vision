// Local single-owner offline batch exporter (--offline-export, M0-PR2).
// Zero unlink(out_path), zero watchdog threads, zero async signal handlers.
#include "out/offline_export.h"
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <set>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>
#include "out/inv_geom.h"
#include "vb/json.h"
namespace vb {
namespace {
using TimePoint = OfflineOps::TimePoint;
constexpr double kMaxTimeoutS = 31536000.0;
struct FileId { dev_t dev = 0; ino_t ino = 0; bool operator<(const FileId& o) const { return dev < o.dev || (dev == o.dev && ino < o.ino); } };
struct ScopedFd {
    int fd = -1; ScopedFd() = default; explicit ScopedFd(int f) : fd(f) {}
    ~ScopedFd() { if (fd >= 0) ::close(fd); }
    ScopedFd(ScopedFd&& o) noexcept : fd(o.fd) { o.fd = -1; }
    ScopedFd& operator=(ScopedFd&& o) noexcept { if (this != &o) { if (fd >= 0) ::close(fd); fd = o.fd; o.fd = -1; } return *this; }
    int release() { int f = fd; fd = -1; return f; }
    ScopedFd(const ScopedFd&) = delete; ScopedFd& operator=(const ScopedFd&) = delete;
};
struct PreparedStream { std::string stream_id, url; int64_t stream_epoch = 0; float score_th = 0.35f, nms_th = 0.45f; ScopedFd in_fd; };
struct PreparedConfig { std::string backend_name, backend_json; double open_timeout_s = 5.0; std::vector<PreparedStream> streams; };
struct OutputHandle {
    bool is_stdout = false, is_reg = false, use_poll = false; int fd = -1, saved_flags = -1; std::function<int(int)> close_fn;
    void cleanup_checked(OfflineStopLatch* l) {
        if (is_stdout && saved_flags >= 0) { const int rc = ::fcntl(fd, F_SETFL, saved_flags), e = errno; saved_flags = -1; if (rc < 0) { std::fprintf(stderr, "offline-export: fcntl(F_SETFL restore): %s\n", std::strerror(e)); if (l) l->latch(StopReason::IoError, std::string("fcntl: ") + std::strerror(e)); } }
        if (!is_stdout && fd >= 0) { const int rc = close_fn ? close_fn(fd) : ::close(fd), e = errno; fd = -1; if (rc != 0) { std::fprintf(stderr, "offline-export: close: %s\n", std::strerror(e)); if (l) l->latch(StopReason::IoError, std::string("close: ") + std::strerror(e)); } }
    }
    ~OutputHandle() { cleanup_checked(nullptr); }
};
double clamp01(double v) { return v < 0.0 ? 0.0 : (v > 1.0 ? 1.0 : v); }
double round6(double v) { char b[352]; std::snprintf(b, sizeof b, "%.6f", v); double r = std::strtod(b, nullptr); return r == 0.0 ? 0.0 : r; }
sigset_t stop_sigset() { sigset_t s; sigemptyset(&s); sigaddset(&s, SIGINT); sigaddset(&s, SIGTERM); return s; }
int default_poll_signal() { sigset_t s = stop_sigset(); siginfo_t info{}; timespec z{0, 0}; for (;;) { int rc = ::sigtimedwait(&s, &info, &z); if (rc > 0) return rc; if (errno != EINTR) return 0; } }
OfflineOps resolve_ops(const OfflineOps* c) {
    OfflineOps o = c ? *c : OfflineOps{};
    if (!o.now) o.now = [] { return std::chrono::steady_clock::now(); };
    if (!o.sigmask_fn) o.sigmask_fn = ::pthread_sigmask; if (!o.poll_signal) o.poll_signal = &default_poll_signal;
    if (!o.poll_fd) o.poll_fd = [](struct pollfd* p, int ms) { return ::poll(p, 1, ms); };
    if (!o.write_fd) o.write_fd = ::write; if (!o.fsync_fd) o.fsync_fd = ::fsync; if (!o.close_fd) o.close_fd = ::close;
    if (!o.backend_factory) o.backend_factory = &create_backend; if (!o.source_factory) o.source_factory = &create_offline_source;
    return o;
}
int classify_open_fail(const std::string& path, int e, std::string& err) {
    struct stat st{};
    if ((e == ENXIO || e == EOPNOTSUPP || e == EISDIR) && ::stat(path.c_str(), &st) == 0 && !S_ISREG(st.st_mode)) { err = "input is not a regular file: " + path; return 2; }
    err = "cannot open '" + path + "': " + std::strerror(e); return 1;
}
int open_verified_reg(const std::string& path, bool need_seek, ScopedFd& out_fd, std::set<FileId>& inodes, std::string& err) {
    int fd = ::open(path.c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC); if (fd < 0) return classify_open_fail(path, errno, err);
    ScopedFd g(fd); struct stat st{}; if (::fstat(fd, &st) != 0) { err = "fstat failed: " + path; return 1; }
    if (!S_ISREG(st.st_mode)) { err = "input is not a regular file: " + path; return 2; }
    if (need_seek && ::lseek(fd, 0, SEEK_SET) < 0) { err = "input not seekable: " + path; return 2; }
    if (int fl = ::fcntl(fd, F_GETFL); fl >= 0 && (fl & O_NONBLOCK)) ::fcntl(fd, F_SETFL, fl & ~O_NONBLOCK);
    inodes.insert(FileId{st.st_dev, st.st_ino}); out_fd = std::move(g); return 0;
}
bool read_all_fd(int fd, std::string& out, std::string& err) {
    out.clear(); char buf[8192];
    for (;;) { ssize_t n = ::read(fd, buf, sizeof(buf)); if (n > 0) { out.append(buf, static_cast<size_t>(n)); if (out.size() > 16u * 1024u * 1024u) { err = "config > 16 MiB"; return false; } } else if (n == 0) return true; else if (errno != EINTR) { err = std::string("config read error: ") + std::strerror(errno); return false; } }
}
bool opt_prob(const Json& o, const char* k, float dflt, float& out, std::string& err) {
    auto it = o.find(k); if (it == o.end() || it->is_null()) { out = dflt; return true; }
    if (!it->is_number() || !std::isfinite(it->get<double>()) || it->get<double>() < 0.0 || it->get<double>() > 1.0) { err = std::string(k) + " out of [0,1]"; return false; }
    out = static_cast<float>(it->get<double>()); return true;
}
bool reject_stream_opts(const Json& o, std::string& err) {
    if (o.contains("roi_crop") && !o.at("roi_crop").is_null()) { err = "roi_crop unsupported"; return false; }
    if (auto it = o.find("max_fps"); it != o.end() && !it->is_null() && (!it->is_number() || !std::isfinite(it->get<double>()) || it->get<double>() != 0.0)) { err = "max_fps > 0 unsupported"; return false; }
    if (auto it = o.find("loop"); it != o.end() && !it->is_null() && (!it->is_boolean() || it->get<bool>())) { err = "loop=true unsupported"; return false; }
    return true;
}
int parse_stream_entry(const Json& item, float ds, float dn, std::set<std::string>& seen, std::set<FileId>& inodes, PreparedStream& ps, std::string& err) {
    if (!item.is_object() || !item.contains("stream_id") || !item.at("stream_id").is_string() || item.at("stream_id").get<std::string>().empty()) { err = "invalid stream_id"; return 2; }
    ps.stream_id = item.at("stream_id").get<std::string>();
    if (!seen.insert(ps.stream_id).second) { err = "duplicate stream_id: " + ps.stream_id; return 2; }
    if (auto ep = item.find("stream_epoch"); ep != item.end() && !ep->is_null()) {
        if (!ep->is_number_integer() || ep->get<int64_t>() < 0) { err = "invalid stream_epoch"; return 2; }
        ps.stream_epoch = ep->get<int64_t>();
    }
    if (!reject_stream_opts(item, err)) return 2;
    if (item.contains("options") && (!item.at("options").is_object() || !reject_stream_opts(item.at("options"), err))) { if (err.empty()) err = "bad options"; return 2; }
    if (!opt_prob(item, "score_threshold", ds, ps.score_th, err) || !opt_prob(item, "nms_threshold", dn, ps.nms_th, err)) return 2;
    if (!item.contains("url") || !item.at("url").is_string() || item.at("url").get<std::string>().empty()) { err = "missing url"; return 2; }
    ps.url = item.at("url").get<std::string>();
    for (char c : ps.url) if (c < 0x20 || c == 0x7f) { err = "url has control chars"; return 2; }
    if (ps.url.rfind("synthetic://", 0) == 0) return synthetic_offline_url_ok(ps.url, err) ? 0 : 2;
    if (ps.url.rfind("file:///", 0) == 0 && ps.url.size() > 7) return open_verified_reg(ps.url.substr(7), true, ps.in_fd, inodes, err);
    err = "offline-export only accepts file:/// or synthetic://"; return 2;
}
int parse_and_preopen(const OfflineExportOpts& opts, PreparedConfig& out, std::set<FileId>& inodes, std::string& err) {
    ScopedFd cfg_fd; if (int rc = open_verified_reg(opts.config_path, false, cfg_fd, inodes, err); rc != 0) return rc;
    std::string txt; if (!read_all_fd(cfg_fd.fd, txt, err)) return 1;
    Json cfg; try { cfg = json_parse(txt); } catch (const std::exception& e) { err = e.what(); return 2; }
    if (!cfg.is_object()) { err = "config must be object"; return 2; }
    if (cfg.contains("dev") && !cfg.at("dev").is_null()) { err = "dev config unsupported in offline-export"; return 2; }
    auto bj = cfg.find("backend");
    if (bj == cfg.end() || !bj->is_object() || !bj->contains("name") || !bj->at("name").is_string() || bj->at("name").get<std::string>().empty()) { err = "missing backend.name"; return 2; }
    out.backend_name = bj->at("name").get<std::string>(); out.backend_json = json_dump(*bj);
    float ds = 0.35f, dn = 0.45f;
    if (!opt_prob(*bj, "score_threshold", 0.35f, ds, err) || !opt_prob(*bj, "nms_threshold", 0.45f, dn, err)) return 2;
    auto get_ot = [&](const Json& o) {
        auto it = o.find("open_timeout_s"); if (it == o.end() || it->is_null()) return true;
        if (!it->is_number()) { err = "invalid open_timeout_s"; return false; }
        out.open_timeout_s = it->get<double>(); return true;
    };
    if (auto rt = cfg.find("runtime"); rt != cfg.end() && !rt->is_null() && (!rt->is_object() || !get_ot(*rt))) { if (err.empty()) err = "invalid runtime"; return 2; }
    if (!get_ot(cfg)) return 2;
    if (opts.open_timeout_s > 0.0) out.open_timeout_s = opts.open_timeout_s;
    if (!std::isfinite(out.open_timeout_s) || out.open_timeout_s <= 0.0 || out.open_timeout_s > kMaxTimeoutS) { err = "invalid open_timeout_s"; return 2; }
    auto sj = cfg.find("streams"); if (sj == cfg.end() || !sj->is_array() || sj->empty()) { err = "missing streams"; return 2; }
    std::set<std::string> seen;
    for (const auto& it : *sj) { PreparedStream ps; if (int rc = parse_stream_entry(it, ds, dn, seen, inodes, ps, err); rc != 0) return rc; out.streams.push_back(std::move(ps)); }
    if (auto mp = bj->find("model_path"); mp != bj->end() && !mp->is_null()) {
        if (!mp->is_string() || mp->get<std::string>().empty()) { err = "invalid model_path"; return 2; }
        ScopedFd mfd; if (int rc = open_verified_reg(mp->get<std::string>(), false, mfd, inodes, err); rc != 0) return rc;
        const std::string sc = mp->get<std::string>() + ".data";
        if (int sfd = ::open(sc.c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC); sfd >= 0) {
            struct stat st{}; bool reg = ::fstat(sfd, &st) == 0 && S_ISREG(st.st_mode); ::close(sfd);
            if (!reg) { err = "model sidecar not regular"; return 2; }
            inodes.insert(FileId{st.st_dev, st.st_ino});
        } else if (errno != ENOENT) return classify_open_fail(sc, errno, err);
    }
    return 0;
}
class CancelableFdWriter {
public:
    CancelableFdWriter(int fd, bool use_poll, const OfflineOps& ops, OfflineStopLatch& latch)
        : fd_(fd), use_poll_(use_poll), ops_(ops), latch_(latch) {}
    bool corrupted() const { return corrupted_; }
    bool write_line(const std::string& json_line, bool tail_mode) {
        if (corrupted_) return false;
        const std::string data = json_line + "\n";
        const TimePoint tail_dl = tail_mode ? (ops_.now() + std::chrono::milliseconds(100)) : TimePoint{};
        size_t off = 0;
        while (off < data.size()) {
            if (!tail_mode && latch_.poll_stop()) { if (off > 0) corrupted_ = true; return false; }
            if (use_poll_) {
                int tms = 50;
                if (tail_mode) {
                    const TimePoint now = ops_.now(); if (now >= tail_dl) { if (off > 0) corrupted_ = true; return false; }
                    int64_t rem = std::chrono::duration_cast<std::chrono::milliseconds>(tail_dl - now).count();
                    tms = static_cast<int>(std::min<int64_t>(50, std::max<int64_t>(1, rem)));
                    if (ops_.on_cancel_tail_poll) ops_.on_cancel_tail_poll(tms, tail_dl);
                } else if (latch_.has_global_deadline()) {
                    tms = static_cast<int>(std::min<int64_t>(50, std::max<int64_t>(0, latch_.remaining_global_ms())));
                }
                struct pollfd pfd{fd_, POLLOUT, 0}; const int prc = ops_.poll_fd(&pfd, tms);
                if (prc < 0) { if (errno == EINTR) continue; fail_io(tail_mode, std::strerror(errno)); return false; }
                if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) { fail_io(tail_mode, "pipe/socket closed or errored"); return false; }
                if (prc == 0 || !(pfd.revents & POLLOUT)) continue;
            }
            const ssize_t n = ops_.write_fd(fd_, data.data() + off, data.size() - off);
            if (n > 0) { off += static_cast<size_t>(n); continue; }
            if (n < 0 && (errno == EINTR || (use_poll_ && (errno == EAGAIN || errno == EWOULDBLOCK)))) continue;
            fail_io(tail_mode, std::strerror(errno)); return false;
        }
        return true;
    }
private:
    void fail_io(bool tm, const std::string& m) { corrupted_ = true; if (!tm) latch_.latch(StopReason::IoError, m); else std::fprintf(stderr, "offline-export: cancel-tail: %s\n", m.c_str()); }
    int fd_ = -1; bool use_poll_ = false, corrupted_ = false; const OfflineOps& ops_; OfflineStopLatch& latch_;
};
std::string build_eof_line(const PreparedStream& s, const Backend& b, const OfflineSource& src, const EffectivePreprocess& eff,
                           int mh, int mw, uint64_t frames, uint64_t degen, const char* reason, const std::string& err_msg) {
    Json prep = {{"color_order", eff.color_order}, {"align", eff.align}, {"pad_value", eff.pad_value},
                 {"model_input_hw", Json::array({mh, mw})}, {"score_threshold", static_cast<double>(s.score_th)},
                 {"nms_threshold", static_cast<double>(s.nms_th)}, {"decoder_type", eff.decoder_type}, {"pts_source", src.pts_source()},
                 {"divide", eff.divide_tag.empty() ? Json(eff.divide) : Json(eff.divide_tag)}};
    Json j = {{"schema", "vb.offline-eof/1"}, {"source", s.url}, {"stream_id", s.stream_id}, {"stream_epoch", s.stream_epoch},
              {"total_frames", frames}, {"degenerate_boxes_dropped", degen}, {"eof_reason", reason}, {"error", err_msg},
              {"frame_completeness", !std::strcmp(reason, "eof") ? "decoded_complete" : "incomplete"},
              {"backend", b.name()}, {"decode_path", src.decode_path()}, {"preprocess", std::move(prep)},
              {"model_sha256", eff.model_sha256_null ? Json(nullptr) : Json(b.model_sha256())}};
    if (!eff.model_id.empty()) j["model_id"] = eff.model_id;
    return json_dump(j);
}
int open_output(const OfflineExportOpts& opts, const OfflineOps& ops, const std::set<FileId>& inodes, OutputHandle& h) {
    h.is_stdout = (opts.out_path == "-");
    if (h.is_stdout) {
        h.fd = (ops.stdout_fd_override >= 0) ? ops.stdout_fd_override : STDOUT_FILENO;
        struct stat st{}; if (::fstat(h.fd, &st) != 0) { std::fprintf(stderr, "offline-export: fstat(stdout) failed\n"); return 1; }
        if (inodes.count(FileId{st.st_dev, st.st_ino})) { std::fprintf(stderr, "offline-export: stdout hits input\n"); return 2; }
        h.is_reg = S_ISREG(st.st_mode); h.use_poll = S_ISFIFO(st.st_mode) || S_ISSOCK(st.st_mode);
        if (h.use_poll) {
            const int fl = ::fcntl(h.fd, F_GETFL);
            if (fl < 0) { std::fprintf(stderr, "offline-export: fcntl(F_GETFL): %s\n", std::strerror(errno)); return 1; }
            if (!(fl & O_NONBLOCK)) {
                if (::fcntl(h.fd, F_SETFL, fl | O_NONBLOCK) < 0) { std::fprintf(stderr, "offline-export: fcntl(F_SETFL): %s\n", std::strerror(errno)); return 1; }
                h.saved_flags = fl;
            }
        }
        return 0;
    }
    h.fd = ::open(opts.out_path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NONBLOCK | O_CLOEXEC, 0644);
    if (h.fd < 0) { int e = errno; std::fprintf(stderr, "offline-export: cannot create '%s': %s\n", opts.out_path.c_str(), std::strerror(e)); return (e == EEXIST || e == EISDIR) ? 2 : 1; }
    h.is_reg = true; return 0;
}
void run_one_stream(PreparedStream& s, const PreparedConfig& pcfg, Backend& backend, InferenceContext& ctx, const EffectivePreprocess& eff,
                    int mh, int mw, const OfflineOps& ops, OfflineStopLatch& latch, CancelableFdWriter& writer) {
    OfflineSourceSpec spec{s.url, pcfg.backend_name, s.in_fd.release(), mw, mh}; std::string err;
    auto src = ops.source_factory(spec, err);
    if (!src) { if (spec.in_fd >= 0) ::close(spec.in_fd); latch.latch(StopReason::RunError, err); return; }
    const TimePoint open_dl = ops.now() + std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double>(pcfg.open_timeout_s));
    if (!src->open([&] { return latch.poll_stop(open_dl); }, err) || latch.poll_stop(open_dl)) {
        src->close(); if (latch.reason() == StopReason::None) latch.latch(StopReason::RunError, err.empty() ? "open failed" : err); return;
    }
    uint64_t total_frames = 0, degen = 0; bool stream_eof = false, tail_written = false;
    for (;;) {
        if (latch.poll_stop()) break;
        OfflineFrame frame; const auto st = src->read(frame, 200, [&] { return latch.poll_stop(); }, err);
        if (st == OfflineReadStatus::Timeout) continue;
        if (st == OfflineReadStatus::Cancelled) break;
        if (st == OfflineReadStatus::Eof) { stream_eof = true; break; }
        if (st == OfflineReadStatus::Error) { latch.latch(StopReason::RunError, err.empty() ? "read error" : err); break; }
        DetectionResult res; const FrameBuf* fp = &frame.buf;
        const int irc = ctx.infer(&fp, 1, s.score_th, s.nms_th, &res, err);
        const int32_t ow = frame.orig_w > 0 ? frame.orig_w : frame.buf.w, oh = frame.orig_h > 0 ? frame.orig_h : frame.buf.h;
        const int64_t pts = frame.media_pts_ns; const uint64_t pidx = frame.presentation_index;
        frame = OfflineFrame{};  // release hold before disk write
        if (irc != 0) { latch.latch(StopReason::RunError, err.empty() ? "infer failed" : err); break; }
        std::string line;
        if (!format_offline_frame_line(s.url, s.stream_id, s.stream_epoch, pidx, pts, ow, oh, mh, mw, res, line, degen, err)) { latch.latch(StopReason::RunError, err); break; }
        if (!writer.write_line(line, false)) break;
        ++total_frames;
    }
    if (stream_eof && total_frames == 0) latch.latch(StopReason::RunError, "stream produced 0 frames");
    if (stream_eof && latch.reason() == StopReason::None && !latch.poll_stop())
        tail_written = writer.write_line(build_eof_line(s, backend, *src, eff, mh, mw, total_frames, degen, "eof", ""), false);
    if (!tail_written && !writer.corrupted()) {
        const StopReason r = latch.reason();
        if (r == StopReason::RunError || r == StopReason::Timeout || r == StopReason::SignalInt || r == StopReason::SignalTerm) {
            const char* rs = r == StopReason::RunError ? "error" : (r == StopReason::Timeout ? "timeout" : "cancelled");
            writer.write_line(build_eof_line(s, backend, *src, eff, mh, mw, total_frames, degen, rs, latch.error()), true);
        }
    }
    src->close();
}
void commit_output(OutputHandle& h, const OfflineOps& ops, OfflineStopLatch& latch) {
    latch.poll_stop();
    if (!h.is_stdout) {
        if (ops.fsync_fd(h.fd) != 0) { int e = errno; std::fprintf(stderr, "offline-export: fsync: %s\n", std::strerror(e)); latch.latch(StopReason::IoError, std::string("fsync: ") + std::strerror(e)); }
        const int crc = ops.close_fd(h.fd), ce = errno; h.fd = -1;
        if (crc != 0) { std::fprintf(stderr, "offline-export: close: %s\n", std::strerror(ce)); latch.latch(StopReason::IoError, std::string("close: ") + std::strerror(ce)); }
    } else if (h.is_reg && ops.fsync_fd(h.fd) != 0) {
        int e = errno; std::fprintf(stderr, "offline-export: fsync: %s\n", std::strerror(e)); latch.latch(StopReason::IoError, std::string("fsync: ") + std::strerror(e));
    }
    latch.poll_stop();
}
}  // namespace
int stop_reason_exit_code(StopReason r) {
    return r == StopReason::None ? 0 : (r == StopReason::SignalInt ? 130 : (r == StopReason::SignalTerm ? 143 : (r == StopReason::Timeout ? 3 : 1)));
}
OfflineStopLatch::OfflineStopLatch(std::function<TimePoint()> now_fn, std::function<int()> sig_fn, std::optional<TimePoint> global_dl)
    : now_(std::move(now_fn)), poll_sig_(std::move(sig_fn)), global_deadline_(global_dl) {}
bool OfflineStopLatch::poll_stop(std::optional<TimePoint> open_dl) {
    if (reason_ != StopReason::None) return true;
    if (int sig = poll_sig_ ? poll_sig_() : 0; sig == SIGINT || sig == SIGTERM) { latch(sig == SIGINT ? StopReason::SignalInt : StopReason::SignalTerm, sig == SIGINT ? "SIGINT" : "SIGTERM"); return true; }
    const TimePoint now = now_(); const bool gh = global_deadline_ && now >= *global_deadline_, oh = open_dl && now >= *open_dl;
    if (gh && oh) { latch(*open_dl < *global_deadline_ ? StopReason::OpenTimeout : StopReason::Timeout, "timeout"); return true; }
    if (gh) { latch(StopReason::Timeout, "global timeout"); return true; }
    if (oh) { latch(StopReason::OpenTimeout, "open timeout"); return true; }
    return false;
}
void OfflineStopLatch::latch(StopReason r, const std::string& msg) { if (reason_ == StopReason::None && r != StopReason::None) { reason_ = r; error_ = msg; } }
int64_t OfflineStopLatch::remaining_global_ms() const { return global_deadline_ ? std::chrono::duration_cast<std::chrono::milliseconds>(*global_deadline_ - now_()).count() : 50; }
bool format_offline_frame_line(const std::string& source_url, const std::string& stream_id, int64_t stream_epoch, uint64_t pidx,
                               int64_t pts_ns, int32_t src_w, int32_t src_h, int mh, int mw, const DetectionResult& res,
                               std::string& out_line, uint64_t& degen, std::string& err) {
    if (!std::isfinite(res.inference_ms) || res.inference_ms < 0.0f || src_w <= 0 || src_h <= 0 || mh <= 0 || mw <= 0 ||
        !std::isfinite(res.geom.scale) || !(res.geom.scale > 0.0f) ||
        !std::isfinite(res.geom.pad_x) || res.geom.pad_x < 0.0f || !std::isfinite(res.geom.pad_y) || res.geom.pad_y < 0.0f) { err = "invalid frame/geometry metadata"; return false; }
    const InvGeom ig(res.geom); Json dets = Json::array();
    for (const Detection& d : res.dets) {
        if (!std::isfinite(d.cx) || !std::isfinite(d.cy) || !std::isfinite(d.w) || !std::isfinite(d.h) ||
            !std::isfinite(d.score) || d.class_id < 0 || d.score < 0.0f || d.score > 1.0f) { err = "invalid detection"; return false; }
        const double scx = ig.x(d.cx), scy = ig.y(d.cy), sw = ig.w(d.w), sh = ig.h(d.h);
        if (!std::isfinite(scx) || !std::isfinite(scy) || !std::isfinite(sw) || !std::isfinite(sh)) { err = "non-finite box"; return false; }
        const double x1 = round6(clamp01(scx - sw / 2.0)), y1 = round6(clamp01(scy - sh / 2.0));
        const double x2 = round6(clamp01(scx + sw / 2.0)), y2 = round6(clamp01(scy + sh / 2.0));
        if (!(x2 > x1 && y2 > y1)) { ++degen; continue; }
        Json dj = {{"class_id", d.class_id}, {"score", round6(d.score)}, {"box", Json::array({x1, y1, x2, y2})}};
        if (d.kpt_count > 0) {
            if (static_cast<size_t>(d.kpt_offset) + d.kpt_count > res.kpts.size()) { err = "kpt out of bounds"; return false; }
            Json kps = Json::array();
            for (uint32_t k = 0; k < d.kpt_count; ++k) {
                const Keypoint& kp = res.kpts[d.kpt_offset + k];
                if (!std::isfinite(kp.x) || !std::isfinite(kp.y) || !std::isfinite(kp.conf)) { err = "non-finite kpt"; return false; }
                kps.push_back(Json::array({round6(clamp01(ig.x(kp.x))), round6(clamp01(ig.y(kp.y))), round6(kp.conf)}));
            }
            dj["keypoints"] = std::move(kps);
        }
        dets.push_back(std::move(dj));
    }
    Json lb = {{"scale", round6(res.geom.scale)}, {"pad_x", round6(res.geom.pad_x)}, {"pad_y", round6(res.geom.pad_y)},
               {"align", res.geom.align == Align::TopLeft ? "top_left" : "center"}};
    Json j = {{"schema", "vb.offline-frame/1"}, {"source", source_url}, {"stream_id", stream_id}, {"stream_epoch", stream_epoch},
              {"presentation_index", pidx}, {"media_pts_ns", pts_ns}, {"src_w", src_w}, {"src_h", src_h},
              {"model_input_hw", Json::array({mh, mw})}, {"letterbox", std::move(lb)}, {"coord_space", "source_norm_xyxy"},
              {"inference_ms", round6(res.inference_ms)}, {"detections", std::move(dets)}};
    out_line = json_dump(j); return true;
}
int run_offline_export(const OfflineExportOpts& opts, const OfflineOps* custom_ops) {
    const OfflineOps ops = resolve_ops(custom_ops);
    if (!ops.skip_sigmask) {
        const sigset_t s = stop_sigset();
        if (int rc = ops.sigmask_fn(SIG_BLOCK, &s, nullptr); rc != 0) { std::fprintf(stderr, "offline-export: pthread_sigmask: %s\n", std::strerror(rc)); return 1; }
    }
    std::optional<TimePoint> global_dl;
    if (opts.max_seconds != 0.0) {
        if (!std::isfinite(opts.max_seconds) || opts.max_seconds < 0.0 || opts.max_seconds > kMaxTimeoutS) { std::fprintf(stderr, "offline-export: invalid max_seconds\n"); return 2; }
        global_dl = ops.now() + std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double>(opts.max_seconds));
    }
    OfflineStopLatch latch(ops.now, ops.poll_signal, global_dl);
    PreparedConfig pcfg; std::set<FileId> inodes; std::string err;
    if (int rc = parse_and_preopen(opts, pcfg, inodes, err); rc != 0) { std::fprintf(stderr, "offline-export: %s\n", err.c_str()); return rc; }
    EffectivePreprocess eff;
    if (!inspect_effective_preprocess(pcfg.backend_name, pcfg.backend_json, eff, err)) { std::fprintf(stderr, "offline-export: %s\n", err.c_str()); return 2; }
    OutputHandle out; out.close_fn = ops.close_fd;
    if (int rc = open_output(opts, ops, inodes, out); rc != 0) return rc;
    auto bail = [&]() -> int {
        out.cleanup_checked(&latch);
        if (!latch.error().empty()) std::fprintf(stderr, "offline-export: %s\n", latch.error().c_str());
        std::fprintf(stderr, out.is_stdout ? "uncommitted partial output on stdout; non-zero exit\n"
                                           : "uncommitted partial output left at %s; non-zero exit\n", opts.out_path.c_str());
        return stop_reason_exit_code(latch.reason());
    };
    if (latch.poll_stop()) return bail();
    try {
        auto backend = ops.backend_factory(pcfg.backend_name, pcfg.backend_json, err);
        if (!backend) { latch.latch(StopReason::RunError, err); return bail(); }
        auto ctx = backend->create_context(0, err);
        if (!ctx) { latch.latch(StopReason::RunError, err); return bail(); }
        const auto [mw, mh] = backend->model_hw(); CancelableFdWriter writer(out.fd, out.use_poll, ops, latch);
        for (auto& s : pcfg.streams) { if (latch.poll_stop()) break; run_one_stream(s, pcfg, *backend, *ctx, eff, mh, mw, ops, latch, writer); if (latch.reason() != StopReason::None) break; }
    } catch (const std::exception& e) { latch.latch(StopReason::RunError, e.what()); }
    if (latch.reason() != StopReason::None) return bail();
    commit_output(out, ops, latch); out.cleanup_checked(&latch);
    if (latch.reason() != StopReason::None) return bail();
    return 0;
}
}  // namespace vb
