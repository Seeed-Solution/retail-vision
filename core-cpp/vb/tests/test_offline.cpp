// M0-PR2 offline export & GStreamer PadState Release/ASan/TSan tests.
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <fstream>
#include <limits>
#include <string>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>
#include "check.h"
#include "out/event_json.h"
#include "out/offline_export.h"
#include "sources/offline_source.h"
#include "vb/json.h"
#include "vb/letterbox.h"
#if defined(VB_WITH_GST)
#include <gst/gst.h>
#include "sources/gst_offline_util.h"
#endif
using vb::Json;
namespace {
std::string g_bin, g_onnx, g_tmp;
void write_text(const std::string& p, const std::string& s) { std::ofstream f(p, std::ios::binary | std::ios::trunc); CHECK(static_cast<bool>(f)); f.write(s.data(), static_cast<std::streamsize>(s.size())); CHECK(static_cast<bool>(f)); }
bool exists(const std::string& p) { struct stat st{}; return ::lstat(p.c_str(), &st) == 0; }
std::vector<Json> read_jsonl(const std::string& p) { std::ifstream f(p); CHECK(static_cast<bool>(f)); std::vector<Json> out; for (std::string l; std::getline(f, l);) if (!l.empty()) out.push_back(vb::json_parse(l)); return out; }
int run_subproc(const std::vector<std::string>& args, int stdout_fd = -1) {
    pid_t pid = ::fork(); CHECK(pid >= 0);
    if (pid == 0) { if (stdout_fd >= 0) { ::dup2(stdout_fd, STDOUT_FILENO); ::close(stdout_fd); } std::vector<char*> av; for (const auto& a : args) av.push_back(const_cast<char*>(a.c_str())); av.push_back(nullptr); ::execv(av[0], av.data()); _exit(127); }
    int st = 0; while (::waitpid(pid, &st, 0) < 0 && errno == EINTR) {} return WIFEXITED(st) ? WEXITSTATUS(st) : 128 + WTERMSIG(st);
}
std::string syn_cfg(const std::string& name, int frames) {
    const std::string p = g_tmp + "/" + name;
    write_text(p, R"({"backend":{"name":"synthetic"},"streams":[{"stream_id":"cam0","url":"synthetic://?frames=)" + std::to_string(frames) + R"(&w=64&h=64&fps=10"}]})"); return p;
}
void check_proc_sigblk(pid_t pid) {
    std::string dir = "/proc/" + std::to_string(pid) + "/task"; DIR* d = ::opendir(dir.c_str()); CHECK(d != nullptr); int checked = 0;
    for (dirent* e = ::readdir(d); e; e = ::readdir(d)) {
        if (e->d_name[0] < '0' || e->d_name[0] > '9') continue;
        std::ifstream f(dir + "/" + e->d_name + "/status");
        for (std::string l; std::getline(f, l);) if (l.rfind("SigBlk:", 0) == 0) { CHECK((std::strtoull(l.c_str() + 7, nullptr, 16) & 0x4002ULL) == 0x4002ULL); ++checked; }
    }
    ::closedir(d); CHECK(checked >= 2);
}
bool is_native_jsonl_valid(const std::vector<Json>& recs, const std::string& pts_src, bool sha_null) {
    auto nn_i = [](const Json& v, int64_t& o) { if (!v.is_number_integer() || (v.is_number_unsigned() && v.get<uint64_t>() > static_cast<uint64_t>(INT64_MAX))) return false; o = v.get<int64_t>(); return o >= 0; };
    auto pos_i = [&](const Json& v) { int64_t o = 0; return nn_i(v, o) && o > 0; };
    auto hw_ok = [&](const Json& a) { return a.is_array() && a.size() == 2 && pos_i(a[0]) && pos_i(a[1]); };
    if (recs.size() < 2) return false; int64_t nf = 0, prev_pts = -1;
    for (size_t i = 0; i + 1 < recs.size(); ++i) {
        const Json& j = recs[i]; int64_t ep = 0, pi = 0, pts = 0;
        if (j.at("schema").get<std::string>() != "vb.offline-frame/1" || j.at("source").get<std::string>().empty() || j.at("stream_id").get<std::string>().empty()) return false;
        if (!nn_i(j.at("stream_epoch"), ep) || !nn_i(j.at("presentation_index"), pi) || pi != nf || !nn_i(j.at("media_pts_ns"), pts) || (prev_pts >= 0 && pts < prev_pts)) return false;
        prev_pts = pts; if (!pos_i(j.at("src_w")) || !pos_i(j.at("src_h")) || !hw_ok(j.at("model_input_hw"))) return false;
        const Json& lb = j.at("letterbox");
        if (!(lb.at("scale").get<double>() > 0.0) || lb.at("pad_x").get<double>() < 0.0 || lb.at("pad_y").get<double>() < 0.0) return false;
        if (lb.at("align").get<std::string>() != "center" && lb.at("align").get<std::string>() != "top_left") return false;
        if (j.at("coord_space").get<std::string>() != "source_norm_xyxy" || !std::isfinite(j.at("inference_ms").get<double>()) || j.at("inference_ms").get<double>() < 0.0) return false;
        for (const auto& d : j.at("detections")) {
            int64_t cid = 0; double sc = d.at("score").get<double>(); const auto& b = d.at("box");
            if (!d.contains("box") || d.contains("bbox") || !nn_i(d.at("class_id"), cid) || !std::isfinite(sc) || sc < 0.0 || sc > 1.0) return false;
            if (!b.is_array() || b.size() != 4 || b[0].get<double>() < 0.0 || b[1].get<double>() < 0.0 || b[2].get<double>() > 1.0 || b[3].get<double>() > 1.0 || !(b[2].get<double>() > b[0].get<double>() && b[3].get<double>() > b[1].get<double>())) return false;
        }
        ++nf;
    }
    const Json& e = recs.back(); int64_t tf = 0, dg = 0;
    if (e.at("schema").get<std::string>() != "vb.offline-eof/1" || !nn_i(e.at("total_frames"), tf) || tf != nf || !nn_i(e.at("degenerate_boxes_dropped"), dg)) return false;
    if (e.at("eof_reason").get<std::string>() != "eof" || !e.at("error").get<std::string>().empty() || e.at("frame_completeness").get<std::string>() != "decoded_complete") return false;
    if (e.at("backend").get<std::string>().empty() || e.at("decode_path").get<std::string>().empty()) return false;
    if (sha_null) { if (!e.at("model_sha256").is_null() || e.at("model_id").get<std::string>() != "synthetic") return false; }
    else { if (!e.at("model_sha256").is_string()) return false; const auto sh = e.at("model_sha256").get<std::string>(); if (sh.size() != 64) return false; for (unsigned char c : sh) if (!std::isxdigit(c)) return false; }
    const Json& pr = e.at("preprocess");
    for (const char* k : {"color_order", "divide", "align", "pad_value", "model_input_hw", "score_threshold", "nms_threshold", "decoder_type"}) if (!pr.contains(k)) return false;
    const auto& dv = pr.at("divide");
    const bool dv_ok = (dv.is_number() && dv.get<double>() > 0.0) || (dv.is_string() && (dv.get<std::string>() == "in_rknn_model_unknown" || dv.get<std::string>() == "in_hef_model_unknown"));
    return hw_ok(pr.at("model_input_hw")) && dv_ok && pr.at("pts_source").get<std::string>() == pts_src;
}
void validate_native_jsonl(const std::vector<Json>& recs, const std::string& pts_src, bool sha_null) { CHECK(is_native_jsonl_valid(recs, pts_src, sha_null)); }

void test_inv_geom_and_format() {
    vb::WireFrameRec wr; wr.seq = 12; wr.wall_ms = 1000.5; wr.src_w = 1280; wr.src_h = 720; wr.model_w = wr.model_h = 640;
    auto g = vb::LetterboxGeom::fit(1280, 720, 640, 640, vb::Align::Center);
    wr.scale = g.scale; wr.pad_x = g.pad_x; wr.pad_y = g.pad_y; wr.inference_ms = 5.25f;
    wr.dets.push_back({0.5f, 0.5f, 0.5f, 0.5f, 0.8f, 1, 7});
    CHECK_STREQ(vb::json_dump(vb::frame_json("dev", "cam0", wr)),
                R"({"detections":[{"box":[0.25,0.055556,0.75,0.944444],"class_id":1,"score":0.8,"track_id":7}],"device_id":"dev","inference_ms":5.25,"schema":"vb.frame/1","seq":12,"stream_id":"cam0","ts_ms":1000})");
    vb::DetectionResult res; res.geom = g; res.inference_ms = 2.5f;
    res.dets = {{0.5f, 0.5f, 1e-8f, 0.2f, 0.9f, 0, 0, 0, 2}, {0.5f, 0.5f, 0.25f, 0.25f, 0.75f, 2, 0, 2, 2}};
    res.kpts = {{0.1f, 0.1f, 0.1f}, {0.2f, 0.2f, 0.2f}, {0.5f, 0.5f, 0.99f}, {0.75f, 0.5f, 0.88f}};
    std::string line, err; uint64_t degen = 0;
    CHECK(vb::format_offline_frame_line("file:///x.mp4", "cam0", 0, 0, 0, 1280, 720, 640, 640, res, line, degen, err) && degen == 1);
    Json p = vb::json_parse(line);
    CHECK(p.at("detections").size() == 1 && p.at("detections")[0].at("class_id").get<int>() == 2 && p.at("detections")[0].contains("box") && !p.at("detections")[0].contains("bbox"));
    CHECK_NEAR(p.at("detections")[0].at("keypoints")[0][2].get<double>(), 0.99, 1e-6);
    CHECK_NEAR(p.at("detections")[0].at("keypoints")[1][2].get<double>(), 0.88, 1e-6);
    res.dets[0].cx = std::numeric_limits<float>::quiet_NaN();
    CHECK(!vb::format_offline_frame_line("file:///x.mp4", "cam0", 0, 0, 0, 1280, 720, 640, 640, res, line, degen, err));
    res.dets[0].cx = std::numeric_limits<float>::infinity();
    CHECK(!vb::format_offline_frame_line("file:///x.mp4", "cam0", 0, 0, 0, 1280, 720, 640, 640, res, line, degen, err));
    std::printf("offline[1]: InvGeom exact regression + degenerate kpt non-shift + NaN/Inf OK\n");
}

void test_oexcl_and_cli_safety() {
    const std::string cfg = syn_cfg("syn.json", 3), ex = g_tmp + "/exists.jsonl", hl = g_tmp + "/hl.jsonl", sl = g_tmp + "/sl.jsonl", dsl = g_tmp + "/dsl.jsonl", fifo = g_tmp + "/f.fifo", dp = g_tmp + "/d", sock = g_tmp + "/in.sock";
    write_text(ex, "KEEP\n"); CHECK(::link(ex.c_str(), hl.c_str()) == 0 && ::symlink(ex.c_str(), sl.c_str()) == 0 && ::symlink((g_tmp + "/nope").c_str(), dsl.c_str()) == 0 && ::mkfifo(fifo.c_str(), 0644) == 0 && ::mkdir(dp.c_str(), 0755) == 0);
    int sfd = ::socket(AF_UNIX, SOCK_STREAM, 0); CHECK(sfd >= 0); sockaddr_un su{}; su.sun_family = AF_UNIX; std::strncpy(su.sun_path, sock.c_str(), sizeof(su.sun_path) - 1); CHECK(::bind(sfd, reinterpret_cast<sockaddr*>(&su), sizeof(su)) == 0);
    vb::OfflineOps ops; ops.skip_sigmask = true;
    for (const std::string& t : {ex, hl, sl, dsl, fifo, dp, std::string("/dev/null")}) CHECK(vb::run_offline_export({cfg, t, 0, 0}, &ops) == 2);
    CHECK_STREQ(read_file(ex), "KEEP\n"); CHECK(vb::run_offline_export({cfg, g_tmp + "/no_dir/out.jsonl", 0, 0}, &ops) == 1);
    int cfd = ::open(cfg.c_str(), O_RDWR); CHECK(cfd >= 0); ops.stdout_fd_override = cfd; CHECK(vb::run_offline_export({cfg, "-", 0, 0}, &ops) == 2); ::close(cfd); ops.stdout_fd_override = -1;
    CHECK(vb::run_offline_export({fifo, g_tmp + "/never.jsonl", 0, 0}, &ops) == 2 && !exists(g_tmp + "/never.jsonl"));
    const std::string scfg = g_tmp + "/sock_in.json"; write_text(scfg, R"({"backend":{"name":"cpu"},"streams":[{"stream_id":"a","url":"file://)" + sock + R"("}]})");
    CHECK(vb::run_offline_export({scfg, g_tmp + "/sock_out.jsonl", 0, 0}, &ops) == 2); ::close(sfd);
    const std::string b0 = R"("backend":{"name":"synthetic"},)", s1 = R"("streams":[{"stream_id":"a","url":"synthetic://?frames=1"}]})";
    const std::string bads[] = {
        "{" + b0 + R"("streams":[{"stream_id":"a","url":"synthetic://?frames=1"},{"stream_id":"a","url":"synthetic://?frames=1"}]})",
        "{" + b0 + R"("streams":[{"stream_id":"a","url":"synthetic://?frames=1","options":{"roi_crop":[0,0,1,1]}}]})",
        "{" + b0 + R"("streams":[{"stream_id":"a","url":"synthetic://?frames=1","options":{"max_fps":5}}]})",
        "{" + b0 + R"("streams":[{"stream_id":"a","url":"synthetic://?frames=1","loop":true}]})",
        R"({"dev":true,)" + b0 + s1, R"({"dev":{"other":1},)" + b0 + s1, R"({"dev":{"raw_tensors":false},)" + b0 + s1, R"({"dev":{"raw_tensors":"false"},)" + b0 + s1,
        "{" + b0 + R"("streams":[{"stream_id":"a","url":"synthetic://?w=64&h=64"}]})", "{" + b0 + R"("streams":[{"stream_id":"a","url":"rtsp://127.0.0.1/s"}]})",
        R"({"open_timeout_s":"bad",)" + b0 + s1, R"({"runtime":{"open_timeout_s":"bad"},)" + b0 + s1,
    };
    for (int i = 0; i < 12; ++i) { std::string bc = g_tmp + "/b" + std::to_string(i) + ".json", bo = g_tmp + "/bo" + std::to_string(i) + ".jsonl"; write_text(bc, bads[i]); CHECK(vb::run_offline_export({bc, bo, 0, 0}, &ops) == 2 && !exists(bo)); }
    for (auto& av : std::vector<std::vector<std::string>>{
             {g_bin, "--offline-export", g_tmp + "/c1.jsonl", "--standalone", "--config", cfg}, {g_bin, "--offline-export", g_tmp + "/c2.jsonl", "--dev", "--config", cfg},
             {g_bin, "--offline-export", g_tmp + "/c3.jsonl", "--frames", "1", "--config", cfg}, {g_bin, "--offline-export", g_tmp + "/c4.jsonl", "--version", "--config", cfg},
             {g_bin, "--offline-export", g_tmp + "/c5.jsonl", "--frame-every", "1", "--config", cfg}, {g_bin, "--offline-export", g_tmp + "/c6.jsonl", "--status-every", "1", "--config", cfg},
             {g_bin, "--offline-export", g_tmp + "/c7.jsonl", "--max-seconds", "1e30", "--config", cfg}, {g_bin, "--offline-export", g_tmp + "/c8.jsonl", "--open-timeout-s", "1e30", "--config", cfg},
             {g_bin, "--offline-export", g_tmp + "/c9.jsonl", "--ipc-fd", "-1", "--config", cfg}, {g_bin, "--max-seconds", "1", "--config", cfg}}) CHECK(run_subproc(av) == 2);
    CHECK(!exists(g_tmp + "/c9.jsonl"));
    const std::string dm = g_tmp + "/m.onnx"; write_text(dm, "x");
    const std::string cp = R"({"backend":{"name":"cpu","model_path":")" + dm + R"(",)", sy = R"({"backend":{"name":"synthetic",)";
    const std::string m2_cfgs[] = {
        cp + R"("input":{"divide":"bad"}},)" + s1, cp + R"("intra_threads":"bad"},)" + s1, cp + R"("intra_threads":null},)" + s1,
        cp + R"("model_sha256":1},)" + s1, R"({"backend":{"name":"cpu","model_path":null},)" + s1, sy + R"("boxes":"bad"},)" + s1,
        sy + R"("model_w":0},)" + s1, sy + R"("model_h":-1},)" + s1, sy + R"("infer_ms":-1},)" + s1,
        cp + R"("intra_threads":18446744073709551615},)" + s1, sy + R"("boxes":18446744073709551615},)" + s1,
        sy + R"("model_w":18446744073709551615},)" + s1, sy + R"("max_batch":18446744073709551615},)" + s1,
        sy + R"("infer_ms":1e80},)" + s1, sy + R"("infer_ms":1e25},)" + s1, cp + R"("input":{"divide":1e-40}},)" + s1,
    };
    for (size_t i = 0; i < sizeof(m2_cfgs) / sizeof(m2_cfgs[0]); ++i) {
        const std::string mc = g_tmp + "/m2_" + std::to_string(i) + ".json", mo = g_tmp + "/m2o_" + std::to_string(i) + ".jsonl"; write_text(mc, m2_cfgs[i]);
        int pp[2]; char z = 0; CHECK(::pipe(pp) == 0 && run_subproc({g_bin, "--offline-export", "-", "--config", mc}, pp[1]) == 2 && (::fcntl(pp[1], F_GETFL) & O_NONBLOCK) == 0);
        ::close(pp[1]); CHECK(::read(pp[0], &z, 1) == 0); ::close(pp[0]); CHECK(run_subproc({g_bin, "--offline-export", mo, "--config", mc}) == 2 && !exists(mo));
    }
    { int pp[2]; CHECK(::pipe(pp) == 0); vb::OfflineOps to; to.skip_sigmask = true; to.stdout_fd_override = pp[1];
      to.backend_factory = [](const std::string&, const std::string&, std::string&) -> std::unique_ptr<vb::Backend> { throw std::runtime_error("boom"); };
      CHECK(vb::run_offline_export({cfg, "-", 0, 0}, &to) == 1 && (::fcntl(pp[1], F_GETFL) & O_NONBLOCK) == 0); ::close(pp[0]); ::close(pp[1]); }
    // R3-M01: baseline max_batch=0 succeeds in both --parity and --offline-export
    { const std::string sb0 = g_tmp + "/sb0.json", pd = g_tmp + "/p_syn", so = g_tmp + "/sb0.jsonl";
      write_text(sb0, R"({"backend":{"name":"synthetic","max_batch":0},"streams":[{"stream_id":"a","url":"synthetic://?frames=2&w=64&h=64"}]})");
      CHECK(::mkdir(pd.c_str(), 0755) == 0 && run_subproc({g_bin, "--parity", pd, "--config", sb0, "--frames", "2"}) == 0 && run_subproc({g_bin, "--offline-export", so, "--config", sb0}) == 0);
      auto sr = read_jsonl(so); validate_native_jsonl(sr, "synthetic_generated", true);
      auto m1 = sr; m1[0]["model_input_hw"] = Json::array({1.5, 64}); auto m2 = sr; m2.back()["preprocess"]["model_input_hw"] = Json::array({1.5, 64});
      auto m3 = sr; m3.back()["degenerate_boxes_dropped"] = -1; auto m4 = sr; m4.back()["total_frames"] = -1;
      for (const auto* m : {&m1, &m2, &m3, &m4}) CHECK(!is_native_jsonl_valid(*m, "synthetic_generated", true)); }
    std::printf("offline[2]: O_EXCL, M01 dev, M02 full-backend+throw, R3-M01/m01, m01 CLI+ot & m02 socket OK\n");
}

void test_pipe_pollerr_and_cancel_tail() {
    const std::string cfg = syn_cfg("pipe.json", 5); int pfd[2]; std::vector<char> fill(4096, 'x');
    CHECK(::pipe2(pfd, O_NONBLOCK | O_CLOEXEC) == 0);
    while (::write(pfd[1], fill.data(), fill.size()) > 0) {} ::close(pfd[0]);
    vb::OfflineOps ops; ops.skip_sigmask = true; ops.stdout_fd_override = pfd[1];
    auto t0 = std::chrono::steady_clock::now();
    CHECK(vb::run_offline_export({cfg, "-", 0.0, 0.0}, &ops) == 1);
    CHECK(std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count() < 500);
    ::close(pfd[1]);
    for (int sig : {SIGINT, SIGTERM}) {
        CHECK(::pipe2(pfd, O_NONBLOCK | O_CLOEXEC) == 0); int w = 0;
        vb::OfflineOps cops; cops.skip_sigmask = true; cops.stdout_fd_override = pfd[1];
        cops.poll_signal = [&] { return w >= 1 ? sig : 0; };
        cops.write_fd = [&](int fd, const void* b, size_t n) { ssize_t r = ::write(fd, b, n); if (++w == 1) { while (::write(pfd[1], fill.data(), fill.size()) > 0) {} ::close(pfd[0]); } return r; };
        CHECK(vb::run_offline_export({cfg, "-", 0.0, 0.0}, &cops) == (sig == SIGINT ? 130 : 143)); ::close(pfd[1]);
    }
    CHECK(::pipe2(pfd, O_NONBLOCK | O_CLOEXEC) == 0); auto fake_now = std::chrono::steady_clock::now(); int w = 0;
    std::vector<int> tms; std::vector<vb::OfflineOps::TimePoint> dls;
    vb::OfflineOps tops; tops.skip_sigmask = true; tops.stdout_fd_override = pfd[1]; tops.now = [&] { return fake_now; };
    tops.poll_fd = [&](struct pollfd* p, int ms) { if (w >= 1) { fake_now += std::chrono::milliseconds(ms); return 0; } p->revents = POLLOUT; return 1; };
    tops.write_fd = [&](int fd, const void* b, size_t n) { if (++w == 1) fake_now += std::chrono::seconds(5); return ::write(fd, b, n); };
    tops.on_cancel_tail_poll = [&](int ms, vb::OfflineOps::TimePoint dl) { tms.push_back(ms); dls.push_back(dl); };
    CHECK(vb::run_offline_export({cfg, "-", 1.0, 0.0}, &tops) == 3 && tms.size() == 2 && tms[0] == 50 && tms[1] == 50 && dls[0] == dls[1]);
    ::close(pfd[0]); ::close(pfd[1]);
    const std::string half = g_tmp + "/half.jsonl"; int calls = 0; vb::OfflineOps hops; hops.skip_sigmask = true;
    hops.write_fd = [&](int fd, const void* b, size_t n) -> ssize_t { if (++calls == 1) return ::write(fd, b, std::min<size_t>(10, n)); errno = EIO; return -1; };
    CHECK(vb::run_offline_export({cfg, half, 0, 0}, &hops) == 1 && exists(half) && read_file(half).size() == 10);
    std::printf("offline[3]: real pipe2 POLLERR, cancel-tail 100ms budget & mid-line no-tail OK\n");
}

struct ClockJumpOpenSrc : vb::OfflineSource {
    std::function<void()> on_open; explicit ClockJumpOpenSrc(std::function<void()> fn) : on_open(std::move(fn)) {}
    bool open(const vb::OfflineStopCheck&, std::string&) override { on_open(); return true; }
    vb::OfflineReadStatus read(vb::OfflineFrame&, int, const vb::OfflineStopCheck&, std::string&) override { return vb::OfflineReadStatus::Eof; }
    void close() override {} const char* decode_path() const override { return "synthetic"; } const char* pts_source() const override { return "synthetic_generated"; }
};

void test_latch_and_commit_barriers() {
    auto t0 = std::chrono::steady_clock::now(), cur = t0 + std::chrono::seconds(6); int psig = 0;
    { vb::OfflineStopLatch l([&] { return cur; }, [&] { return psig; }, t0 + std::chrono::seconds(5)); CHECK(l.poll_stop(t0 + std::chrono::seconds(2)) && l.reason() == vb::StopReason::OpenTimeout); }
    { vb::OfflineStopLatch l([&] { return cur; }, [&] { return psig; }, t0 + std::chrono::seconds(5)); CHECK(l.poll_stop(t0 + std::chrono::seconds(5)) && l.reason() == vb::StopReason::Timeout); }
    { psig = SIGINT; vb::OfflineStopLatch l([&] { return cur; }, [&] { return psig; }, t0 + std::chrono::seconds(1)); CHECK(l.poll_stop(t0 + std::chrono::seconds(1)) && l.reason() == vb::StopReason::SignalInt); psig = 0; }

    const std::string cfg = syn_cfg("commit.json", 2);
    // M03: open() returning true after crossing open_dl -> exit 1 (or 3 on tie, 130 on signal) with 0 lines (NO tail)!
    for (int mode = 0; mode < 3; ++mode) {
        auto now = t0; int sig = 0; const std::string o = g_tmp + "/m03_" + std::to_string(mode) + ".jsonl";
        vb::OfflineOps op; op.skip_sigmask = true; op.now = [&] { return now; }; op.poll_signal = [&] { return sig; };
        op.source_factory = [&](const vb::OfflineSourceSpec&, std::string&) {
            return std::make_unique<ClockJumpOpenSrc>([&] { now += std::chrono::seconds(3); if (mode == 2) sig = SIGINT; });
        };
        double max_s = (mode == 1) ? 1.0 : 10.0;
        CHECK(vb::run_offline_export({cfg, o, max_s, 1.0}, &op) == (mode == 0 ? 1 : (mode == 1 ? 3 : 130)) && read_jsonl(o).empty());
    }
    { auto now = t0; const std::string o = g_tmp + "/fs_dl.jsonl"; vb::OfflineOps op; op.skip_sigmask = true; op.now = [&] { return now; };
      op.fsync_fd = [&](int) { now += std::chrono::seconds(10); return 0; }; CHECK(vb::run_offline_export({cfg, o, 2.0, 0}, &op) == 3 && read_jsonl(o).size() == 3); }
    { auto now = t0; const std::string o = g_tmp + "/cl_dl.jsonl"; vb::OfflineOps op; op.skip_sigmask = true; op.now = [&] { return now; };
      op.close_fd = [&](int fd) { now += std::chrono::seconds(10); return ::close(fd); }; CHECK(vb::run_offline_export({cfg, o, 2.0, 0}, &op) == 3); }
    { auto now = t0; const std::string o = g_tmp + "/st_dl.jsonl"; int fd = ::open(o.c_str(), O_RDWR | O_CREAT | O_EXCL, 0644); CHECK(fd >= 0);
      int w = 0; vb::OfflineOps op; op.skip_sigmask = true; op.stdout_fd_override = fd; op.now = [&] { return now; };
      op.write_fd = [&](int f, const void* b, size_t n) { if (++w == 3) now += std::chrono::seconds(10); return ::write(f, b, n); };
      CHECK(vb::run_offline_export({cfg, "-", 2.0, 0}, &op) == 3); ::close(fd); CHECK(read_jsonl(o).size() == 3); }
    { const std::string o = g_tmp + "/sig_eio.jsonl"; int w = 0; vb::OfflineOps op; op.skip_sigmask = true;
      op.write_fd = [&](int f, const void* b, size_t n) { ++w; return ::write(f, b, n); };
      op.poll_signal = [&] { return w >= 3 ? SIGINT : 0; }; op.fsync_fd = [](int) { errno = EIO; return -1; };
      CHECK(vb::run_offline_export({cfg, o, 0, 0}, &op) == 130 && read_jsonl(o).size() == 3); }
    { const std::string o1 = g_tmp + "/u1.jsonl", o2 = g_tmp + "/u2.jsonl", o3 = g_tmp + "/u3.jsonl", c2 = g_tmp + "/s2.json";
      vb::OfflineOps op1; op1.skip_sigmask = true; op1.fsync_fd = [](int) { errno = EIO; return -1; };
      CHECK(vb::run_offline_export({cfg, o1, 0, 0}, &op1) == 1 && exists(o1) && read_jsonl(o1).size() == 3);
      int w = 0; vb::OfflineOps op2; op2.skip_sigmask = true; op2.write_fd = [&](int f, const void* b, size_t n) { ++w; return ::write(f, b, n); };
      op2.poll_signal = [&] { return w >= 3 ? SIGTERM : 0; }; CHECK(vb::run_offline_export({cfg, o2, 0, 0}, &op2) == 143 && exists(o2) && read_jsonl(o2).size() == 3);
      write_text(c2, R"({"backend":{"name":"synthetic"},"streams":[{"stream_id":"cam0","url":"synthetic://?frames=2&w=64&h=64&fps=10"},{"stream_id":"cam1","url":"synthetic://?frames=0&w=64&h=64&fps=10"}]})");
      vb::OfflineOps op3; op3.skip_sigmask = true; CHECK(vb::run_offline_export({c2, o3, 0, 0}, &op3) == 1);
      auto r3 = read_jsonl(o3); CHECK(r3.size() == 3 && r3.back().at("stream_id").get<std::string>() == "cam0"); }
    std::printf("offline[4]: StopLatch, M03 post-open deadline, commit barriers & 3 uncommitted modes OK\n");
}

struct FailCtx : vb::InferenceContext { int infer(const vb::FrameBuf* const*, size_t, float, float, vb::DetectionResult*, std::string& e) override { e = "fail0"; return -1; } };
struct FailBackend : vb::Backend {
    const char* name() const override { return "synthetic"; } vb::Caps caps() const override { return {}; }
    std::pair<int, int> model_hw() const override { return {64, 64}; } std::string model_sha256() const override { return ""; }
    std::unique_ptr<vb::FrameSource> create_source(const vb::StreamSpec&, std::string&) override { return nullptr; }
    std::unique_ptr<vb::InferenceContext> create_context(int, std::string&) override { return std::make_unique<FailCtx>(); }
};

void test_signals_and_zero_frame_vs_first_infer() {
    const std::string cfg = syn_cfg("sig.json", 2), cfg0 = syn_cfg("zero.json", 0);
    vb::OfflineOps bs; bs.sigmask_fn = [](int, const sigset_t*, sigset_t*) { return EINVAL; };
    CHECK(vb::run_offline_export({cfg, g_tmp + "/se.jsonl", 0, 0}, &bs) == 1);
    pid_t pid = ::fork(); CHECK(pid >= 0);
    if (pid == 0) {
        std::atomic<bool> ok{false}; vb::OfflineOps ro;
        ro.backend_factory = [&](const std::string& n, const std::string& j, std::string& e) { std::thread([&] { check_proc_sigblk(::getpid()); ok.store(true); }).join(); return vb::create_backend(n, j, e); };
        int rc = vb::run_offline_export({cfg, g_tmp + "/late.jsonl", 0, 0}, &ro); ::kill(::getpid(), SIGTERM); _exit((rc == 0 && ok.load()) ? 0 : 99);
    }
    int st = 0; while (::waitpid(pid, &st, 0) < 0 && errno == EINTR) {} CHECK(WIFEXITED(st) && WEXITSTATUS(st) == 0);
    { const std::string o0 = g_tmp + "/z0.jsonl", o1 = g_tmp + "/f0.jsonl"; vb::OfflineOps ops; ops.skip_sigmask = true;
      int ceio = 0; ops.close_fd = [&](int fd) { ::close(fd); ++ceio; errno = EIO; return -1; };
      CHECK(vb::run_offline_export({cfg0, o0, 0, 0}, &ops) == 1 && ceio == 1 && read_jsonl(o0).empty());
      int pp[2]; CHECK(::pipe(pp) == 0); int w = 0; vb::OfflineOps rfo; rfo.skip_sigmask = true; rfo.stdout_fd_override = pp[1];
      rfo.write_fd = [&](int fd, const void* b, size_t n) { ssize_t r = ::write(fd, b, n); if (++w == 3) ::close(fd); return r; };
      CHECK(vb::run_offline_export({cfg, "-", 0, 0}, &rfo) == 1); ::close(pp[0]);
      ops.close_fd = nullptr; ops.backend_factory = [](const std::string&, const std::string&, std::string&) { return std::make_unique<FailBackend>(); };
      CHECK(vb::run_offline_export({cfg, o1, 0, 0}, &ops) == 1);
      auto r1 = read_jsonl(o1);
      CHECK(r1.size() == 1 && r1[0].at("total_frames").get<uint64_t>() == 0 && r1[0].at("eof_reason").get<std::string>() == "error" && r1[0].at("frame_completeness").get<std::string>() == "incomplete"); }
    std::printf("offline[5]: sigmask /proc inheritance, late signal exit 0 & 0-frame vs first-infer OK\n");
}
#if defined(VB_WITH_GST)
void test_gst_real_media() {
    auto gen = [](const std::string& cmd) { CHECK(std::system(cmd.c_str()) == 0); };
    const std::string m_aac = g_tmp + "/aac.mp4", m_vfr = g_tmp + "/vfr.mp4", m_aud = g_tmp + "/aud.mp4", m_dual = g_tmp + "/dual.mp4", m_tr = g_tmp + "/tr.mp4";
    gen("ffmpeg -y -f lavfi -i testsrc2=duration=0.6:size=160x120:rate=15 -f lavfi -i sine=frequency=440:duration=0.6 -c:v libx264 -bf 2 -pix_fmt yuv420p -c:a aac " + m_aac + " -loglevel error");
    gen("ffmpeg -y -f lavfi -i testsrc=duration=0.5:size=128x96:rate=20 -vf \"setpts=PTS+gt(N\\,3)*0.1/TB\" -vsync vfr -video_track_timescale 1000 -c:v libx264 -bf 0 -pix_fmt yuv420p " + m_vfr + " -loglevel error");
    gen("ffmpeg -y -f lavfi -i sine=frequency=440:duration=0.4 -c:a aac " + m_aud + " -loglevel error");
    gen("ffmpeg -y -f lavfi -i testsrc=duration=1.0:size=128x96:rate=10 -f lavfi -i smptebars=duration=1.0:size=128x96:rate=10 -map 0:v -map 1:v -c:v libx264 -bf 0 -pix_fmt yuv420p " + m_dual + " -loglevel error");
    gen("ffmpeg -y -f lavfi -i testsrc2=duration=1.5:size=160x120:rate=15 -c:v libx264 -pix_fmt yuv420p -movflags +faststart " + m_tr + " -loglevel error");
    struct stat st{}; CHECK(::stat(m_tr.c_str(), &st) == 0 && ::truncate(m_tr.c_str(), st.st_size * 6 / 10) == 0);
    // M04: build() failure leaves in_fd open for single caller close (zero double-close EBADF)
    { pid_t p = ::fork(); CHECK(p >= 0);
      if (p == 0) {
          ::setenv("GST_PLUGIN_SYSTEM_PATH_1_0", "/nonexistent", 1); ::setenv("GST_REGISTRY_1_0", (g_tmp + "/empty.reg").c_str(), 1);
          int fd = ::open(m_aac.c_str(), O_RDONLY | O_CLOEXEC); CHECK(fd >= 0); std::string err;
          CHECK(vb::create_offline_source({"file://" + m_aac, "cpu", fd, 64, 64}, err) == nullptr);
          CHECK(::fcntl(fd, F_GETFD) != -1 && ::close(fd) == 0); _exit(0);
      }
      int ws = 0; while (::waitpid(p, &ws, 0) < 0 && errno == EINTR) {} CHECK(WIFEXITED(ws) && WEXITSTATUS(ws) == 0); }
    // Renamed fdsrc + AAC decoders disabled via GST_PLUGIN_FEATURE_RANK + exact 9 B-frame count
    { pid_t pid = ::fork(); CHECK(pid >= 0);
      if (pid == 0) {
          ::setenv("GST_PLUGIN_FEATURE_RANK", "avdec_aac:NONE,avdec_aac_fixed:NONE,avdec_aac_latm:NONE,faad:NONE,fdkaacdec:NONE", 1);
          gst_init(nullptr, nullptr);
          for (const char* f : {"avdec_aac", "avdec_aac_fixed", "avdec_aac_latm", "faad", "fdkaacdec"})
              if (auto* ft = gst_registry_lookup_feature(gst_registry_get(), f)) { CHECK(gst_plugin_feature_get_rank(ft) == GST_RANK_NONE); gst_object_unref(ft); }
          const std::string ren = g_tmp + "/ren.mp4"; gen("cp " + m_aac + " " + ren);
          int fd = ::open(ren.c_str(), O_RDONLY | O_CLOEXEC); CHECK(fd >= 0 && ::rename(ren.c_str(), (g_tmp + "/ren2.mp4").c_str()) == 0);
          std::string err; auto src = vb::create_offline_source({"file://" + ren, "cpu", fd, 64, 64}, err);
          CHECK(src && std::string(src->pts_source()) == "media_pts" && src->open([] { return false; }, err));
          int n = 0; int64_t prev = -1;
          for (;;) { vb::OfflineFrame fr; auto s = src->read(fr, 2000, [] { return false; }, err); if (s == vb::OfflineReadStatus::Eof) break; CHECK(s == vb::OfflineReadStatus::Frame && fr.orig_w == 160 && fr.orig_h == 120 && fr.media_pts_ns >= prev); prev = fr.media_pts_ns; ++n; }
          src->close(); CHECK(n == 9); _exit(0);
      }
      int ws = 0; while (::waitpid(pid, &ws, 0) < 0 && errno == EINTR) {} CHECK(WIFEXITED(ws) && WEXITSTATUS(ws) == 0); }
    // m04: direct missing & backward PTS rejection test via gst_offline_extract_rgb
    { gst_init(nullptr, nullptr);
      GstCaps* caps = gst_caps_new_simple("video/x-raw", "format", G_TYPE_STRING, "RGB", "width", G_TYPE_INT, 4, "height", G_TYPE_INT, 4, nullptr);
      GstBuffer* buf = gst_buffer_new_allocate(nullptr, 4 * 4 * 3, nullptr);
      GST_BUFFER_PTS(buf) = GST_CLOCK_TIME_NONE;
      GstSample* s1 = gst_sample_new(buf, caps, nullptr, nullptr);
      vb::OfflineFrame fr; std::string err; CHECK(!vb::gst_offline_extract_rgb(s1, 0, -1, fr, err)); gst_sample_unref(s1);
      GST_BUFFER_PTS(buf) = 50; GstSample* s2 = gst_sample_new(buf, caps, nullptr, nullptr);
      CHECK(!vb::gst_offline_extract_rgb(s2, 1, 100, fr, err)); gst_sample_unref(s2); gst_buffer_unref(buf); gst_caps_unref(caps); }
    auto dec = [](const std::string& p, int& nf, std::vector<int64_t>& pts) -> int {
        int fd = ::open(p.c_str(), O_RDONLY | O_CLOEXEC); CHECK(fd >= 0); std::string err;
        auto src = vb::create_offline_source({"file://" + p, "cpu", fd, 64, 64}, err); CHECK(src != nullptr);
        if (!src->open([] { return false; }, err)) { src->close(); return -1; }
        nf = 0; pts.clear();
        for (;;) { vb::OfflineFrame fr; auto s = src->read(fr, 2000, [] { return false; }, err); if (s == vb::OfflineReadStatus::Eof) { src->close(); return 0; } if (s == vb::OfflineReadStatus::Error) { src->close(); return -2; } CHECK(s == vb::OfflineReadStatus::Frame); pts.push_back(fr.media_pts_ns); ++nf; }
    };
    int nf = 0; std::vector<int64_t> pts;
    CHECK(dec(m_vfr, nf, pts) == 0 && nf >= 8 && pts[4] - pts[3] > pts[1] - pts[0]);
    CHECK(dec(m_dual, nf, pts) == 0 && nf >= 8 && dec(m_aud, nf, pts) == -1);
    int tr = dec(m_tr, nf, pts); CHECK(tr < 0 || nf < 22);
    const std::string cfg = syn_cfg("e2e.json", 4), out = g_tmp + "/e2e.jsonl";
    CHECK(run_subproc({g_bin, "--offline-export", out, "--config", cfg}) == 0);
    validate_native_jsonl(read_jsonl(out), "synthetic_generated", true);
#if defined(VB_HAVE_CPU_BACKEND)
    CHECK(!g_onnx.empty() && exists(g_onnx));  // never silently skip CPU e2e!
    const std::string ccfg = g_tmp + "/cpu_e2e.json", cout = g_tmp + "/cpu_e2e.jsonl", cp0 = g_tmp + "/cp0.json", pdc = g_tmp + "/p_cpu";
    write_text(ccfg, R"({"backend":{"name":"cpu","model_path":")" + g_onnx + R"(","intra_threads":0},"streams":[{"stream_id":"cam0","url":"file://)" + m_aac + R"("}]})");
    write_text(cp0, R"({"backend":{"name":"cpu","model_path":")" + g_onnx + R"(","intra_threads":0},"streams":[{"stream_id":"a","url":"synthetic://?frames=2&w=64&h=64"}]})");
    CHECK(::mkdir(pdc.c_str(), 0755) == 0 && run_subproc({g_bin, "--parity", pdc, "--config", cp0, "--frames", "2"}) == 0 && run_subproc({g_bin, "--offline-export", cout, "--config", ccfg}) == 0);
    auto crecs = read_jsonl(cout); validate_native_jsonl(crecs, "media_pts", false); CHECK(crecs.size() == 10);
    // M05 + R2-m05: divide=1e80 -> exit 2; divide/score/nms=1e-8 -> exit 0 faithful float round-trip
    const std::string d80 = g_tmp + "/d80.json", d8 = g_tmp + "/d8.json", d8o = g_tmp + "/d8.jsonl", ms = g_tmp + "/ms.json";
    write_text(d80, R"({"backend":{"name":"cpu","model_path":")" + g_onnx + R"(","input":{"divide":1e80}},"streams":[{"stream_id":"cam0","url":"file://)" + m_aac + R"("}]})");
    CHECK(run_subproc({g_bin, "--offline-export", g_tmp + "/d80.jsonl", "--config", d80}) == 2 && !exists(g_tmp + "/d80.jsonl"));
    write_text(d8, R"({"backend":{"name":"cpu","model_path":")" + g_onnx + R"(","score_threshold":1e-8,"nms_threshold":1e-8,"input":{"divide":1e-8}},"streams":[{"stream_id":"cam0","url":"file://)" + m_aac + R"("}]})");
    CHECK(run_subproc({g_bin, "--offline-export", d8o, "--config", d8}) == 0);
    auto d8r = read_jsonl(d8o); validate_native_jsonl(d8r, "media_pts", false);
    const double f8 = static_cast<double>(static_cast<float>(1e-8)); const Json& d8p = d8r.back().at("preprocess");
    CHECK_NEAR(d8p.at("divide").get<double>(), f8, 1e-14); CHECK_NEAR(d8p.at("score_threshold").get<double>(), f8, 1e-14); CHECK_NEAR(d8p.at("nms_threshold").get<double>(), f8, 1e-14);
    // m04: live real CPU subprocess /proc/<pid>/task/*/status SigBlk across >=2 threads
    write_text(ms, R"({"backend":{"name":"cpu","model_path":")" + g_onnx + R"("},"streams":[{"stream_id":"s0","url":"file://)" + m_aac + R"("},{"stream_id":"s1","url":"file://)" + m_aac + R"("},{"stream_id":"s2","url":"file://)" + m_aac + R"("},{"stream_id":"s3","url":"file://)" + m_aac + R"("}]})");
    int sp[2]; CHECK(::pipe(sp) == 0); pid_t cpid = ::fork(); CHECK(cpid >= 0);
    if (cpid == 0) { ::close(sp[0]); ::dup2(sp[1], STDOUT_FILENO); ::close(sp[1]); ::execl(g_bin.c_str(), g_bin.c_str(), "--offline-export", "-", "--config", ms.c_str(), nullptr); _exit(127); }
    ::close(sp[1]); std::string fline; char ch = 0; while (::read(sp[0], &ch, 1) == 1 && ch != '\n') fline.push_back(ch);
    CHECK(!fline.empty()); check_proc_sigblk(cpid); ::kill(cpid, SIGTERM); while (::read(sp[0], &ch, 1) > 0) {} ::close(sp[0]);
    int wst = 0; while (::waitpid(cpid, &wst, 0) < 0 && errno == EINTR) {} CHECK(WIFEXITED(wst) && WEXITSTATUS(wst) == 143);
#endif
    std::printf("offline[6]: GStreamer B-frame(9)+AAC, M04 fd, M05 divide, PTS reject, VFR, dual, audio, trunc OK\n");
}
void test_pad_state_concurrency() {
    gst_init(nullptr, nullptr); GstElement *p = nullptr, *s = nullptr; int fd = -1;
    { auto st = std::make_shared<vb::PadState>(); std::atomic<bool> at{false}, go{false};
      st->hook_before_enter = [&] { at.store(true); while (!go.load()) std::this_thread::yield(); };
      auto* box = new std::shared_ptr<vb::PadState>(st);
      std::thread cb([&] { CHECK(vb::gst_offline_autoplug_continue(nullptr, nullptr, nullptr, box) == FALSE); vb::destroy_pad_state_closure(box, nullptr); });
      while (!at.load()) std::this_thread::yield(); vb::close_pad_state(st, p, s, fd); go.store(true); cb.join(); }
    { GstElement* el = gst_element_factory_make("fakesink", nullptr); CHECK(el != nullptr);
      GstPad* pad = gst_element_get_static_pad(el, "sink"); CHECK(pad != nullptr);
      auto st = std::make_shared<vb::PadState>(); std::atomic<bool> at{false}, go{false};
      st->hook_after_dynamic_register = [&] { at.store(true); while (!go.load()) std::this_thread::yield(); };
      auto pcb = [](GstPad*, GstPadProbeInfo*, gpointer) -> GstPadProbeReturn { return GST_PAD_PROBE_OK; };
      std::thread reg([&] { CHECK(!vb::add_pad_probe_tracked(st, pad, GST_PAD_PROBE_TYPE_BUFFER, +pcb)); });
      while (!at.load()) std::this_thread::yield(); vb::close_pad_state(st, p, s, fd); go.store(true); reg.join(); gst_object_unref(pad); gst_object_unref(el); }
    { auto st = std::make_shared<vb::PadState>(); st->video_claimed = st->video_linking = true;
      std::atomic<bool> w{false}; st->hook_before_no_more_pads_wait = [&] { w.store(true); };
      auto* box = new std::shared_ptr<vb::PadState>(st);
      std::thread nmp([&] { vb::gst_offline_no_more_pads(nullptr, box); vb::destroy_pad_state_closure(box, nullptr); });
      while (!w.load()) std::this_thread::yield(); std::this_thread::sleep_for(std::chrono::milliseconds(10));
      vb::close_pad_state(st, p, s, fd); nmp.join(); }
    std::printf("offline[7]: PadState TSan concurrency barriers OK\n");
}
void run_hw_demux_probe(const std::string& path, bool& linked, std::string& fatal) {
    gst_init(nullptr, nullptr); int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC); CHECK(fd >= 0); std::string ferr;
    GstElement *pipe = gst_pipeline_new("t-hw-demux"), *src = vb::gst_offline_make_file_src(fd, ferr), *dec = gst_element_factory_make("decodebin", nullptr), *sink = gst_element_factory_make("fakesink", nullptr);
    CHECK(pipe && src && dec && sink); g_object_set(sink, "sync", FALSE, "async", FALSE, nullptr);
    gst_bin_add_many(GST_BIN(pipe), src, dec, sink, nullptr); CHECK(gst_element_link(src, dec));
    auto st = std::make_shared<vb::PadState>(); st->pipeline = pipe; st->video_target = sink;
    CHECK(vb::gst_offline_connect_demux(st, dec, true));
    CHECK(gst_element_set_state(pipe, GST_STATE_PLAYING) != GST_STATE_CHANGE_FAILURE);
    GstBus* bus = gst_element_get_bus(pipe); auto dl = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (std::chrono::steady_clock::now() < dl) {
        { std::lock_guard<std::mutex> lk(st->pad_mu); if (!st->fatal_err.empty()) break; }
        if (GstMessage* m = gst_bus_timed_pop(bus, 50 * GST_MSECOND)) {
            auto tp = GST_MESSAGE_TYPE(m); gst_message_unref(m);
            if (tp == GST_MESSAGE_EOS || tp == GST_MESSAGE_ERROR) break;
        }
    }
    gst_object_unref(bus);
    { std::lock_guard<std::mutex> lk(st->pad_mu); linked = st->video_linked; fatal = st->fatal_err; }
    GstElement* dummy = nullptr; vb::close_pad_state(st, pipe, dummy, fd);
}
bool gst_has_elem(const char* name) {
    gst_init(nullptr, nullptr);
    GstElementFactory* f = gst_element_factory_find(name);
    if (!f) return false;
    gst_object_unref(f);
    return true;
}
void test_hw_demux_no_aac_fork() {
    const std::string m_h264 = g_tmp + "/hw_h264.mp4";
    CHECK(std::system(("ffmpeg -y -f lavfi -i testsrc2=duration=0.4:size=160x120:rate=15 -f lavfi -i sine=frequency=440:duration=0.4 -c:v libx264 -bf 2 -pix_fmt yuv420p -c:a aac " + m_h264 + " -loglevel error").c_str()) == 0);
    pid_t p = ::fork(); CHECK(p >= 0);
    if (p == 0) {
        ::setenv("GST_PLUGIN_FEATURE_RANK", "avdec_aac:NONE,avdec_aac_fixed:NONE,avdec_aac_latm:NONE,faad:NONE,fdkaacdec:NONE", 1);
        bool ln = false; std::string fe; run_hw_demux_probe(m_h264, ln, fe);
        if (gst_has_elem("h264parse")) CHECK(ln && fe.empty());
        else CHECK(!ln && fe == "GStreamer element unavailable: h264parse");
        _exit(0);
    }
    int ws = 0; while (::waitpid(p, &ws, 0) < 0 && errno == EINTR) {} CHECK(WIFEXITED(ws) && WEXITSTATUS(ws) == 0);
}
int count_offline_frames(const std::string& backend, const std::string& path, int mw, int mh) {
    int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC); CHECK(fd >= 0); std::string err;
    auto src = vb::create_offline_source({"file://" + path, backend, fd, mw, mh}, err); CHECK(src != nullptr);
    CHECK(src->open([] { return false; }, err));
    int n = 0; int64_t prev = -1;
    for (;;) { vb::OfflineFrame fr; auto s = src->read(fr, 2000, [] { return false; }, err); if (s == vb::OfflineReadStatus::Eof) break; CHECK(s == vb::OfflineReadStatus::Frame && fr.media_pts_ns >= prev); prev = fr.media_pts_ns; ++n; }
    src->close(); src->close(); return n;
}
#if defined(VB_TEST_HAS_HAILO)
void test_hailo_letterbox_and_e2e(const std::string& m_aud) {
    auto gen = [](const std::string& cmd) { CHECK(std::system(cmd.c_str()) == 0); };
    auto py_r = [](float v) { float f = std::floor(v), r = v - f; return r > 0.5f ? int(f) + 1 : (r < 0.5f ? int(f) : (int(f) % 2 == 0 ? int(f) : int(f) + 1)); };
    for (auto [w, h] : std::vector<std::pair<int, int>>{{100, 72}, {100, 82}, {100, 92}, {160, 90}, {162, 100}, {72, 100}}) {
        const std::string mp = g_tmp + "/hlb_" + std::to_string(w) + "x" + std::to_string(h) + ".mp4";
        gen("ffmpeg -y -f lavfi -i color=c=white:s=" + std::to_string(w) + "x" + std::to_string(h) + ":d=0.2:r=10 -c:v libx264 -bf 0 -pix_fmt yuv420p " + mp + " -loglevel error");
        int fd = ::open(mp.c_str(), O_RDONLY | O_CLOEXEC); CHECK(fd >= 0); std::string err;
        auto src = vb::create_offline_source({"file://" + mp, "hailo", fd, 640, 640}, err); CHECK(src && src->open([] { return false; }, err));
        vb::OfflineFrame fr; CHECK(src->read(fr, 2000, [] { return false; }, err) == vb::OfflineReadStatus::Frame);
        const auto g = vb::LetterboxGeom::fit(w, h, 640, 640, vb::Align::Center);
        const int iw0 = int(g.pad_x), ih0 = int(g.pad_y), iw = py_r(w * g.scale), ih = py_r(h * g.scale);
        CHECK(fr.orig_w == w && fr.orig_h == h && fr.buf.w == 640 && fr.buf.h == 640 && fr.buf.letterboxed);
        CHECK_NEAR(fr.buf.geom.pad_x, g.pad_x, 1e-6); CHECK_NEAR(fr.buf.geom.pad_y, g.pad_y, 1e-6);
        auto at = [&](int x, int y) { return fr.buf.host[(y * 640 + x) * 3]; };
        const int cx = iw0 + iw / 2, cy = ih0 + ih / 2;
        if (ih0 > 0) { CHECK(at(cx, ih0 - 1) == 114 && at(cx, ih0) > 200); }
        if (ih0 + ih < 640) { CHECK(at(cx, ih0 + ih - 1) > 200 && at(cx, ih0 + ih) == 114); }
        if (iw0 > 0) { CHECK(at(iw0 - 1, cy) == 114 && at(iw0, cy) > 200); }
        if (iw0 + iw < 640) { CHECK(at(iw0 + iw - 1, cy) > 200 && at(iw0 + iw, cy) == 114); }
        float sx0 = 0, sy0 = 0, sx1 = 0, sy1 = 0;
        fr.buf.geom.to_source_norm(float(iw0) / 640.0f, float(ih0) / 640.0f, sx0, sy0);
        fr.buf.geom.to_source_norm(float(iw0 + iw) / 640.0f, float(ih0 + ih) / 640.0f, sx1, sy1);
        CHECK_NEAR(sx0, 0.0f, 1e-5f); CHECK_NEAR(sy0, 0.0f, 1e-5f); CHECK_NEAR(sx1, 1.0f, 1.0f / w); CHECK_NEAR(sy1, 1.0f, 1.0f / h);
        src->close(); src->close();
    }
    { int fd = ::open(m_aud.c_str(), O_RDONLY | O_CLOEXEC); CHECK(fd >= 0); std::string err;
      auto src = vb::create_offline_source({"file://" + m_aud, "hailo", fd, 640, 640}, err); CHECK(src && !src->open([] { return false; }, err)); src->close(); src->close(); }
    const int cols[3][3] = {{4096, 2, 0}, {2, 4096, 0}, {1280, 2, 1}};
    for (const auto& c : cols) {
        const std::string mp = g_tmp + "/hcol_" + std::to_string(c[0]) + "x" + std::to_string(c[1]) + ".mp4";
        gen("ffmpeg -y -f lavfi -i color=c=white:s=" + std::to_string(c[0]) + "x" + std::to_string(c[1]) + ":d=0.1:r=10 -c:v libx264 -bf 0 -pix_fmt yuv420p " + mp + " -loglevel error");
        int fd = ::open(mp.c_str(), O_RDONLY | O_CLOEXEC); CHECK(fd >= 0); std::string err;
        auto src = vb::create_offline_source({"file://" + mp, "hailo", fd, 640, 640}, err); CHECK(src != nullptr);
        if (!c[2]) CHECK(!src->open([] { return false; }, err) && err.find("collapsed to 0") != std::string::npos);
        else { vb::OfflineFrame fr; CHECK(src->open([] { return false; }, err) && src->read(fr, 2000, [] { return false; }, err) == vb::OfflineReadStatus::Frame && fr.orig_w == c[0] && fr.orig_h == c[1] && fr.buf.host[(318 * 640 + 320) * 3] == 114 && fr.buf.host[(319 * 640 + 320) * 3] > 200 && fr.buf.host[(320 * 640 + 320) * 3] == 114); }
        src->close(); src->close();
    }
#if defined(VB_TEST_HAILO_STUB)
    const std::string hhef = g_tmp + "/stub.hef", m_par = g_tmp + "/hw_par.mp4"; write_text(hhef, "HEF-STUB");
    gen("ffmpeg -y -f lavfi -i testsrc2=duration=0.4:size=160x120:rate=10 -vf setsar=4/3 -c:v libx264 -bf 0 -pix_fmt yuv420p " + m_par + " -loglevel error");
    auto hcfg = [&](const std::string& p, const std::string& b, const std::string& u) { write_text(p, R"({"backend":{)" + b + R"(},"streams":[{"stream_id":"h0","url":"file://)" + u + R"("}]})"); };
    const std::string hb = R"("name":"hailo","model_path":")" + hhef + R"(")";
    hcfg(g_tmp + "/h169.json", hb, g_tmp + "/b1_bf3.mp4"); CHECK(run_subproc({g_bin, "--offline-export", g_tmp + "/h169.jsonl", "--config", g_tmp + "/h169.json"}) == 0);
    auto hr = read_jsonl(g_tmp + "/h169.jsonl"); validate_native_jsonl(hr, "media_pts", false);
    CHECK(hr.size() == 6 && hr[0].at("src_w").get<int>() == 160 && hr[0].at("src_h").get<int>() == 90 && std::fabs(hr[0].at("letterbox").at("pad_y").get<double>() - 140.0) < 1e-6 && hr.back().at("preprocess").at("pad_value").get<int>() == 114 && hr.back().at("preprocess").at("divide").get<std::string>() == "in_hef_model_unknown");
    hcfg(g_tmp + "/hbad.json", hb + R"(,"batch":{"streams":"bad"})", g_tmp + "/b1_bf3.mp4"); CHECK(run_subproc({g_bin, "--offline-export", g_tmp + "/hbad.jsonl", "--config", g_tmp + "/hbad.json"}) == 2 && !exists(g_tmp + "/hbad.jsonl"));
    hcfg(g_tmp + "/hpar.json", hb, m_par); CHECK(run_subproc({g_bin, "--offline-export", g_tmp + "/hpar.jsonl", "--config", g_tmp + "/hpar.json"}) == 1);
    hcfg(g_tmp + "/hcol.json", hb, g_tmp + "/hcol_4096x2.mp4");
    CHECK(run_subproc({g_bin, "--offline-export", g_tmp + "/hcol.jsonl", "--config", g_tmp + "/hcol.json"}) == 1 && (!exists(g_tmp + "/hcol.jsonl") || read_file(g_tmp + "/hcol.jsonl").find("decoded_complete") == std::string::npos));
#else
    std::printf("offline[8]: hailo fake-HEF CLI E2E omitted (real HailoRT build; VB_TEST_HAILO_STUB not set)\n");
#endif
}
#endif
void test_hw_demux_and_backends() {
    auto gen = [](const std::string& cmd) { CHECK(std::system(cmd.c_str()) == 0); };
    const std::string m_h265 = g_tmp + "/hw_h265.mp4", m_vp9 = g_tmp + "/hw_vp9.webm", m_aud = g_tmp + "/hw_aud.mp4";
    gen("ffmpeg -y -f lavfi -i testsrc2=duration=0.4:size=160x120:rate=15 -c:v libx265 -x265-params log-level=error -pix_fmt yuv420p " + m_h265 + " -loglevel error");
    gen("ffmpeg -y -f lavfi -i testsrc2=duration=0.3:size=128x96:rate=10 -c:v libvpx-vp9 -pix_fmt yuv420p " + m_vp9 + " -loglevel error");
    gen("ffmpeg -y -f lavfi -i sine=frequency=440:duration=0.3 -c:a aac " + m_aud + " -loglevel error");
    bool ln = false; std::string fe;
    run_hw_demux_probe(m_h265, ln, fe);
    if (gst_has_elem("h265parse")) CHECK(ln && fe.empty());
    else CHECK(!ln && fe == "GStreamer element unavailable: h265parse");
    run_hw_demux_probe(m_aud, ln, fe); CHECK(!ln && !fe.empty());
    run_hw_demux_probe(m_vp9, ln, fe); CHECK(!ln && fe.find("unsupported video codec") != std::string::npos);
    const std::pair<const char*, const char*> b1_cases[5] = {{"def", ""}, {"bf0", "-bf 0"}, {"bf2", "-bf 2"}, {"bf3", "-bf 3"}, {"bf3_fs", "-bf 3 -movflags +faststart"}};
    for (auto [tag, flags] : b1_cases) {
        const std::string mp = g_tmp + "/b1_" + tag + ".mp4";
        gen("ffmpeg -y -f lavfi -i testsrc2=duration=0.2:size=160x90:rate=25 -c:v libx264 " + std::string(flags) + " -pix_fmt yuv420p " + mp + " -loglevel error");
        CHECK(count_offline_frames("cpu", mp, 640, 640) == 5);
#if defined(VB_TEST_HAS_HAILO)
        CHECK(count_offline_frames("hailo", mp, 640, 640) == 5);
#endif
    }
#if defined(VB_TEST_HAS_HAILO)
    test_hailo_letterbox_and_e2e(m_aud);
    std::printf("offline[8]: HW demux/parse, B1 5/5 short B-frame, Hailo 6-dim pixel letterbox & E2E OK\n");
#else
    std::printf("offline[8]: HW demux/parse & B1 5/5 short B-frame OK (hailo E2E omitted: VB_TEST_HAS_HAILO not enabled)\n");
#endif
}
#else
void test_no_gst_guards() {
    std::string err;
    CHECK(vb::create_offline_source({"file:///tmp/x.mp4", "cpu", 0, 64, 64}, err) == nullptr && err.find("VB_WITH_GST") != std::string::npos);
#if defined(VB_TEST_HAS_HAILO)
    err.clear(); CHECK(vb::create_offline_source({"file:///tmp/x.mp4", "hailo", 0, 64, 64}, err) == nullptr && err == "hailo offline file:// requires VB_WITH_GST=ON");
#endif
#if !defined(VB_TEST_HAS_HAILO) || defined(VB_TEST_HAILO_STUB)
    const std::string f = g_tmp + "/dummy.mp4", c = g_tmp + "/nogst.json"; write_text(f, "x");
    write_text(c, R"({"backend":{"name":"hailo","model_path":")" + f + R"("},"streams":[{"stream_id":"h0","url":"file://)" + f + R"("}]})");
    int ep[2]; CHECK(::pipe(ep) == 0); pid_t pid = ::fork(); CHECK(pid >= 0);
    if (pid == 0) { ::close(ep[0]); ::dup2(ep[1], STDERR_FILENO); ::close(ep[1]); ::execl(g_bin.c_str(), g_bin.c_str(), "--offline-export", (g_tmp + "/nogst.jsonl").c_str(), "--config", c.c_str(), nullptr); _exit(127); }
    ::close(ep[1]); std::string serr; char b[256]; for (ssize_t n; (n = ::read(ep[0], b, sizeof b)) > 0;) serr.append(b, size_t(n)); ::close(ep[0]);
    int st = 0; while (::waitpid(pid, &st, 0) < 0 && errno == EINTR) {} const int rc = WIFEXITED(st) ? WEXITSTATUS(st) : -1;
#if defined(VB_TEST_HAS_HAILO)
    bool line_ok = false;
    for (size_t pos = 0, nl; pos < serr.size(); pos = nl == std::string::npos ? serr.size() : nl + 1) {
        nl = serr.find('\n', pos); std::string ln = serr.substr(pos, nl == std::string::npos ? std::string::npos : nl - pos);
        if (!ln.empty() && ln.back() == '\r') ln.pop_back();
        if (ln == "offline-export: hailo offline file:// requires VB_WITH_GST=ON") line_ok = true;
    }
    CHECK(rc == 1 && line_ok); std::printf("offline[8]: VB_WITH_GST=OFF guard checks (with VB_TEST_HAS_HAILO + STUB) OK\n");
#else
    CHECK(rc == 2); std::printf("offline[8]: VB_WITH_GST=OFF guard checks (hailo absent -> rc=2) OK\n");
#endif
#else
    std::printf("offline[8]: VB_WITH_GST=OFF direct hailo factory OK (fake-HEF CLI omitted on real HailoRT)\n");
#endif
}
#endif
}  // namespace
int main(int argc, char** argv) {
    CHECK(argc >= 2); bool unit_only = false;
    for (int i = 1; i < argc; ++i) { if (std::string(argv[i]) == "--unit-only") unit_only = true; else if (g_bin.empty()) g_bin = argv[i]; else if (g_onnx.empty()) g_onnx = argv[i]; }
    CHECK(!g_bin.empty()); g_tmp = "/tmp/vb_test_offline_" + std::to_string(::getpid()); CHECK(::mkdir(g_tmp.c_str(), 0755) == 0);
    test_inv_geom_and_format(); test_oexcl_and_cli_safety(); test_pipe_pollerr_and_cancel_tail();
    test_latch_and_commit_barriers(); test_signals_and_zero_frame_vs_first_infer();
#if defined(VB_WITH_GST)
    if (!unit_only) { test_hw_demux_no_aac_fork(); test_gst_real_media(); test_hw_demux_and_backends(); }
    test_pad_state_concurrency();
#else
    test_no_gst_guards();
#endif
    (void)std::system(("rm -rf " + g_tmp).c_str()); std::printf("test_offline: ALL PASSED\n"); return 0;
}
