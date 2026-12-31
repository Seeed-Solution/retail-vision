// M0-PR2 offline export & GStreamer PadState Release/ASan/TSan tests.
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <limits>
#include <string>
#include <sys/stat.h>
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
void write_text(const std::string& p, const std::string& s) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc); CHECK(static_cast<bool>(f));
    f.write(s.data(), static_cast<std::streamsize>(s.size())); CHECK(static_cast<bool>(f));
}
bool exists(const std::string& p) { struct stat st{}; return ::lstat(p.c_str(), &st) == 0; }
std::vector<Json> read_jsonl(const std::string& p) {
    std::ifstream f(p); CHECK(static_cast<bool>(f)); std::vector<Json> out; std::string l;
    while (std::getline(f, l)) if (!l.empty()) out.push_back(vb::json_parse(l));
    return out;
}
int run_subproc(const std::vector<std::string>& args) {
    pid_t pid = ::fork(); CHECK(pid >= 0);
    if (pid == 0) {
        std::vector<char*> av; for (const auto& a : args) av.push_back(const_cast<char*>(a.c_str())); av.push_back(nullptr);
        ::execv(av[0], av.data()); _exit(127);
    }
    int st = 0; while (::waitpid(pid, &st, 0) < 0 && errno == EINTR) {}
    return WIFEXITED(st) ? WEXITSTATUS(st) : 128 + WTERMSIG(st);
}
std::string syn_cfg(const std::string& name, int frames) {
    const std::string p = g_tmp + "/" + name;
    write_text(p, R"({"backend":{"name":"synthetic"},"streams":[{"stream_id":"cam0","url":"synthetic://?frames=)" + std::to_string(frames) + R"(&w=64&h=64&fps=10"}]})");
    return p;
}
void validate_native_jsonl(const std::vector<Json>& recs, const std::string& pts_src, bool sha_null) {
    CHECK(recs.size() >= 2); uint64_t nf = 0; int64_t prev_pts = -1;
    for (size_t i = 0; i + 1 < recs.size(); ++i) {
        const Json& j = recs[i]; CHECK_STREQ(j.at("schema").get<std::string>(), "vb.offline-frame/1");
        CHECK(!j.at("source").get<std::string>().empty() && !j.at("stream_id").get<std::string>().empty());
        CHECK(j.at("stream_epoch").get<int64_t>() >= 0 && j.at("presentation_index").get<uint64_t>() == nf);
        int64_t pts = j.at("media_pts_ns").get<int64_t>(); CHECK(pts >= 0 && (prev_pts < 0 || pts >= prev_pts)); prev_pts = pts;
        CHECK(j.at("src_w").get<int>() > 0 && j.at("src_h").get<int>() > 0 && j.at("model_input_hw").size() == 2);
        const Json& lb = j.at("letterbox");
        CHECK(lb.at("scale").get<double>() > 0.0 && lb.at("pad_x").get<double>() >= 0.0 && lb.at("pad_y").get<double>() >= 0.0);
        CHECK(lb.at("align").get<std::string>() == "center" || lb.at("align").get<std::string>() == "top_left");
        CHECK_STREQ(j.at("coord_space").get<std::string>(), "source_norm_xyxy");
        CHECK(std::isfinite(j.at("inference_ms").get<double>()) && j.at("inference_ms").get<double>() >= 0.0);
        for (const auto& d : j.at("detections")) {
            CHECK(d.contains("box") && !d.contains("bbox") && d.at("class_id").get<int>() >= 0);
            const auto& b = d.at("box");
            CHECK(b.size() == 4 && b[0].get<double>() >= 0.0 && b[2].get<double>() <= 1.0 && b[2].get<double>() > b[0].get<double>() && b[3].get<double>() > b[1].get<double>());
        }
        ++nf;
    }
    const Json& e = recs.back(); CHECK_STREQ(e.at("schema").get<std::string>(), "vb.offline-eof/1");
    CHECK(e.at("total_frames").get<uint64_t>() == nf && e.at("degenerate_boxes_dropped").get<uint64_t>() >= 0);
    CHECK_STREQ(e.at("eof_reason").get<std::string>(), "eof"); CHECK_STREQ(e.at("error").get<std::string>(), "");
    CHECK_STREQ(e.at("frame_completeness").get<std::string>(), "decoded_complete");
    CHECK(!e.at("backend").get<std::string>().empty() && !e.at("decode_path").get<std::string>().empty());
    if (sha_null) { CHECK(e.at("model_sha256").is_null()); CHECK_STREQ(e.at("model_id").get<std::string>(), "synthetic"); }
    else CHECK(e.at("model_sha256").is_string() && e.at("model_sha256").get<std::string>().size() == 64);
    const Json& pr = e.at("preprocess");
    for (const char* k : {"color_order", "divide", "align", "pad_value", "model_input_hw", "score_threshold", "nms_threshold", "decoder_type"}) CHECK(pr.contains(k));
    CHECK_STREQ(pr.at("pts_source").get<std::string>(), pts_src);
}

void test_inv_geom_and_format() {
    vb::WireFrameRec wr; wr.seq = 12; wr.wall_ms = 1000.5; wr.src_w = 1280; wr.src_h = 720; wr.model_w = wr.model_h = 640;
    auto g = vb::LetterboxGeom::fit(1280, 720, 640, 640, vb::Align::Center);
    wr.scale = g.scale; wr.pad_x = g.pad_x; wr.pad_y = g.pad_y; wr.inference_ms = 5.25f;
    wr.dets.push_back({0.5f, 0.5f, 0.5f, 0.5f, 0.8f, 1, 7});
    const std::string fj = vb::json_dump(vb::frame_json("dev", "cam0", wr));
    CHECK(fj.find("\"box\":[0.25,0.055556,0.75,0.944444]") != std::string::npos && fj.find("\"ts_ms\":1000") != std::string::npos);

    vb::DetectionResult res; res.geom = g; res.inference_ms = 2.5f;
    res.dets = {{0.5f, 0.5f, 1e-8f, 0.2f, 0.9f, 0, 0, 0, 2}, {0.5f, 0.5f, 0.25f, 0.25f, 0.75f, 2, 0, 2, 2}};
    res.kpts = {{0.1f, 0.1f, 0.1f}, {0.2f, 0.2f, 0.2f}, {0.5f, 0.5f, 0.99f}, {0.75f, 0.5f, 0.88f}};
    std::string line, err; uint64_t degen = 0;
    CHECK(vb::format_offline_frame_line("file:///x.mp4", "cam0", 0, 0, 0, 1280, 720, 640, 640, res, line, degen, err) && degen == 1);
    Json p = vb::json_parse(line);
    CHECK(p.at("detections").size() == 1 && p.at("detections")[0].at("class_id").get<int>() == 2);
    CHECK(p.at("detections")[0].contains("box") && !p.at("detections")[0].contains("bbox"));
    CHECK_NEAR(p.at("detections")[0].at("keypoints")[0][2].get<double>(), 0.99, 1e-6);
    CHECK_NEAR(p.at("detections")[0].at("keypoints")[1][2].get<double>(), 0.88, 1e-6);
    res.dets[0].cx = std::numeric_limits<float>::quiet_NaN();
    CHECK(!vb::format_offline_frame_line("file:///x.mp4", "cam0", 0, 0, 0, 1280, 720, 640, 640, res, line, degen, err));
    res.dets[0].cx = std::numeric_limits<float>::infinity();
    CHECK(!vb::format_offline_frame_line("file:///x.mp4", "cam0", 0, 0, 0, 1280, 720, 640, 640, res, line, degen, err));
    std::printf("offline[1]: InvGeom + degenerate kpt non-shift + NaN/Inf OK\n");
}

void test_oexcl_and_cli_safety() {
    const std::string cfg = syn_cfg("syn.json", 3), ex = g_tmp + "/exists.jsonl", hl = g_tmp + "/hl.jsonl",
                      sl = g_tmp + "/sl.jsonl", dsl = g_tmp + "/dsl.jsonl", fifo = g_tmp + "/f.fifo", dp = g_tmp + "/d";
    write_text(ex, "KEEP\n"); CHECK(::link(ex.c_str(), hl.c_str()) == 0 && ::symlink(ex.c_str(), sl.c_str()) == 0);
    CHECK(::symlink((g_tmp + "/nope").c_str(), dsl.c_str()) == 0 && ::mkfifo(fifo.c_str(), 0644) == 0 && ::mkdir(dp.c_str(), 0755) == 0);
    vb::OfflineOps ops; ops.skip_sigmask = true;
    for (const std::string& t : {ex, hl, sl, dsl, fifo, dp, std::string("/dev/null")}) CHECK(vb::run_offline_export({cfg, t, 0, 0}, &ops) == 2);
    CHECK_STREQ(read_file(ex), "KEEP\n");
    CHECK(vb::run_offline_export({cfg, g_tmp + "/no_dir/out.jsonl", 0, 0}, &ops) == 1);
    int cfd = ::open(cfg.c_str(), O_RDWR); CHECK(cfd >= 0); ops.stdout_fd_override = cfd;
    CHECK(vb::run_offline_export({cfg, "-", 0, 0}, &ops) == 2); ::close(cfd); ops.stdout_fd_override = -1;
    CHECK(vb::run_offline_export({fifo, g_tmp + "/never.jsonl", 0, 0}, &ops) == 2 && !exists(g_tmp + "/never.jsonl"));
    const char* bads[] = {
        R"({"backend":{"name":"synthetic"},"streams":[{"stream_id":"a","url":"synthetic://?frames=1"},{"stream_id":"a","url":"synthetic://?frames=1"}]})",
        R"({"backend":{"name":"synthetic"},"streams":[{"stream_id":"a","url":"synthetic://?frames=1","options":{"roi_crop":[0,0,1,1]}}]})",
        R"({"backend":{"name":"synthetic"},"streams":[{"stream_id":"a","url":"synthetic://?frames=1","options":{"max_fps":5}}]})",
        R"({"backend":{"name":"synthetic"},"streams":[{"stream_id":"a","url":"synthetic://?frames=1","loop":true}]})",
        R"({"dev":{"raw_tensors":true},"backend":{"name":"synthetic"},"streams":[{"stream_id":"a","url":"synthetic://?frames=1"}]})",
        R"({"backend":{"name":"synthetic"},"streams":[{"stream_id":"a","url":"synthetic://?w=64&h=64"}]})",
        R"({"backend":{"name":"synthetic"},"streams":[{"stream_id":"a","url":"rtsp://127.0.0.1/s"}]})",
    };
    for (int i = 0; i < 7; ++i) {
        std::string bc = g_tmp + "/b" + std::to_string(i) + ".json"; write_text(bc, bads[i]);
        CHECK(vb::run_offline_export({bc, g_tmp + "/bo" + std::to_string(i) + ".jsonl", 0, 0}, &ops) == 2);
    }
    CHECK(run_subproc({g_bin, "--offline-export", g_tmp + "/c1.jsonl", "--standalone", "--config", cfg}) == 2);
    CHECK(run_subproc({g_bin, "--offline-export", g_tmp + "/c2.jsonl", "--dev", "--config", cfg}) == 2);
    CHECK(run_subproc({g_bin, "--max-seconds", "1", "--config", cfg}) == 2);
    std::printf("offline[2]: O_EXCL, zero-unlink, input-inode & CLI/config rejections OK\n");
}

void test_pipe_pollerr_and_cancel_tail() {
    const std::string cfg = syn_cfg("pipe.json", 5);
    int pfd[2]; std::vector<char> fill(4096, 'x');
    // Real full pipe2(O_NONBLOCK) closed reader, NO --max-seconds -> immediate exit 1
    CHECK(::pipe2(pfd, O_NONBLOCK | O_CLOEXEC) == 0);
    while (::write(pfd[1], fill.data(), fill.size()) > 0) {}
    ::close(pfd[0]);
    vb::OfflineOps ops; ops.skip_sigmask = true; ops.stdout_fd_override = pfd[1];
    auto t0 = std::chrono::steady_clock::now();
    CHECK(vb::run_offline_export({cfg, "-", 0.0, 0.0}, &ops) == 1);
    CHECK(std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count() < 500);
    ::close(pfd[1]);
    // Cancel-tail POLLERR preserves 130/143
    for (int sig : {SIGINT, SIGTERM}) {
        CHECK(::pipe2(pfd, O_NONBLOCK | O_CLOEXEC) == 0);
        int w = 0; vb::OfflineOps cops; cops.skip_sigmask = true; cops.stdout_fd_override = pfd[1];
        cops.poll_signal = [&] { return w >= 1 ? sig : 0; };
        cops.write_fd = [&](int fd, const void* b, size_t n) {
            ssize_t r = ::write(fd, b, n);
            if (++w == 1) { while (::write(pfd[1], fill.data(), fill.size()) > 0) {} ::close(pfd[0]); }
            return r;
        };
        CHECK(vb::run_offline_export({cfg, "-", 0.0, 0.0}, &cops) == (sig == SIGINT ? 130 : 143));
        ::close(pfd[1]);
    }
    // Cancel-tail independent 100ms budget when global_deadline already elapsed
    CHECK(::pipe2(pfd, O_NONBLOCK | O_CLOEXEC) == 0);
    auto fake_now = std::chrono::steady_clock::now(); int w = 0;
    std::vector<int> tms; std::vector<vb::OfflineOps::TimePoint> dls;
    vb::OfflineOps tops; tops.skip_sigmask = true; tops.stdout_fd_override = pfd[1];
    tops.now = [&] { return fake_now; };
    tops.poll_fd = [&](struct pollfd* p, int ms) { if (w >= 1) { fake_now += std::chrono::milliseconds(ms); return 0; } p->revents = POLLOUT; return 1; };
    tops.write_fd = [&](int fd, const void* b, size_t n) { if (++w == 1) fake_now += std::chrono::seconds(5); return ::write(fd, b, n); };
    tops.on_cancel_tail_poll = [&](int ms, vb::OfflineOps::TimePoint dl) { tms.push_back(ms); dls.push_back(dl); };
    CHECK(vb::run_offline_export({cfg, "-", 1.0, 0.0}, &tops) == 3 && tms.size() == 2 && tms[0] == 50 && tms[1] == 50 && dls[0] == dls[1]);
    ::close(pfd[0]); ::close(pfd[1]);
    // Mid-line write error -> corrupted_, no tail, file preserved (zero unlink)
    const std::string half = g_tmp + "/half.jsonl"; int calls = 0; vb::OfflineOps hops; hops.skip_sigmask = true;
    hops.write_fd = [&](int fd, const void* b, size_t n) -> ssize_t { if (++calls == 1) return ::write(fd, b, std::min<size_t>(10, n)); errno = EIO; return -1; };
    CHECK(vb::run_offline_export({cfg, half, 0, 0}, &hops) == 1 && exists(half) && read_file(half).size() == 10);
    std::printf("offline[3]: real pipe2 POLLERR, cancel-tail 100ms budget & mid-line no-tail OK\n");
}

void test_latch_and_commit_barriers() {
    auto t0 = std::chrono::steady_clock::now(), cur = t0 + std::chrono::seconds(6); int psig = 0;
    { vb::OfflineStopLatch l([&] { return cur; }, [&] { return psig; }, t0 + std::chrono::seconds(5));
      CHECK(l.poll_stop(t0 + std::chrono::seconds(2)) && l.reason() == vb::StopReason::OpenTimeout); }
    { vb::OfflineStopLatch l([&] { return cur; }, [&] { return psig; }, t0 + std::chrono::seconds(5));
      CHECK(l.poll_stop(t0 + std::chrono::seconds(5)) && l.reason() == vb::StopReason::Timeout); }
    { psig = SIGINT; vb::OfflineStopLatch l([&] { return cur; }, [&] { return psig; }, t0 + std::chrono::seconds(1));
      CHECK(l.poll_stop(t0 + std::chrono::seconds(1)) && l.reason() == vb::StopReason::SignalInt); psig = 0; }

    const std::string cfg = syn_cfg("commit.json", 2);
    // fsync, close, stdout write crossing deadline -> exit 3; signal before fsync EIO -> 130
    { auto now = t0; const std::string o = g_tmp + "/fs_dl.jsonl"; vb::OfflineOps op; op.skip_sigmask = true; op.now = [&] { return now; };
      op.fsync_fd = [&](int) { now += std::chrono::seconds(10); return 0; };
      CHECK(vb::run_offline_export({cfg, o, 2.0, 0}, &op) == 3 && read_jsonl(o).size() == 3); }
    { auto now = t0; const std::string o = g_tmp + "/cl_dl.jsonl"; vb::OfflineOps op; op.skip_sigmask = true; op.now = [&] { return now; };
      op.close_fd = [&](int fd) { now += std::chrono::seconds(10); return ::close(fd); };
      CHECK(vb::run_offline_export({cfg, o, 2.0, 0}, &op) == 3); }
    { auto now = t0; const std::string o = g_tmp + "/st_dl.jsonl"; int fd = ::open(o.c_str(), O_RDWR | O_CREAT | O_EXCL, 0644); CHECK(fd >= 0);
      int w = 0; vb::OfflineOps op; op.skip_sigmask = true; op.stdout_fd_override = fd; op.now = [&] { return now; };
      op.write_fd = [&](int f, const void* b, size_t n) { if (++w == 3) now += std::chrono::seconds(10); return ::write(f, b, n); };
      CHECK(vb::run_offline_export({cfg, "-", 2.0, 0}, &op) == 3); ::close(fd); CHECK(read_jsonl(o).size() == 3); }
    { const std::string o = g_tmp + "/sig_eio.jsonl"; int w = 0; vb::OfflineOps op; op.skip_sigmask = true;
      op.write_fd = [&](int f, const void* b, size_t n) { ++w; return ::write(f, b, n); };
      op.poll_signal = [&] { return w >= 3 ? SIGINT : 0; }; op.fsync_fd = [](int) { errno = EIO; return -1; };
      CHECK(vb::run_offline_export({cfg, o, 0, 0}, &op) == 130 && read_jsonl(o).size() == 3); }
    // 3 uncommitted failure modes: post-EOF fsync EIO, post-EOF signal, stream-2 open fail
    { const std::string o1 = g_tmp + "/u1.jsonl", o2 = g_tmp + "/u2.jsonl", o3 = g_tmp + "/u3.jsonl", c2 = g_tmp + "/s2.json";
      vb::OfflineOps op1; op1.skip_sigmask = true; op1.fsync_fd = [](int) { errno = EIO; return -1; };
      CHECK(vb::run_offline_export({cfg, o1, 0, 0}, &op1) == 1 && exists(o1) && read_jsonl(o1).size() == 3);
      int w = 0; vb::OfflineOps op2; op2.skip_sigmask = true; op2.write_fd = [&](int f, const void* b, size_t n) { ++w; return ::write(f, b, n); };
      op2.poll_signal = [&] { return w >= 3 ? SIGTERM : 0; };
      CHECK(vb::run_offline_export({cfg, o2, 0, 0}, &op2) == 143 && exists(o2) && read_jsonl(o2).size() == 3);
      write_text(c2, R"({"backend":{"name":"synthetic"},"streams":[{"stream_id":"cam0","url":"synthetic://?frames=2&w=64&h=64&fps=10"},{"stream_id":"cam1","url":"synthetic://?frames=0&w=64&h=64&fps=10"}]})");
      vb::OfflineOps op3; op3.skip_sigmask = true;
      CHECK(vb::run_offline_export({c2, o3, 0, 0}, &op3) == 1);
      auto r3 = read_jsonl(o3); CHECK(r3.size() == 3 && r3.back().at("stream_id").get<std::string>() == "cam0"); }
    std::printf("offline[4]: StopLatch priority, commit barriers & 3 uncommitted modes OK\n");
}

struct FailCtx : vb::InferenceContext {
    int infer(const vb::FrameBuf* const*, size_t, float, float, vb::DetectionResult*, std::string& e) override { e = "fail0"; return -1; }
};
struct FailBackend : vb::Backend {
    const char* name() const override { return "synthetic"; }
    vb::Caps caps() const override { return {}; }
    std::pair<int, int> model_hw() const override { return {64, 64}; }
    std::string model_sha256() const override { return ""; }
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
        ro.backend_factory = [&](const std::string& n, const std::string& j, std::string& e) {
            std::thread([&] { sigset_t s; ::pthread_sigmask(SIG_SETMASK, nullptr, &s); ok.store(sigismember(&s, SIGINT) == 1 && sigismember(&s, SIGTERM) == 1); }).join();
            return vb::create_backend(n, j, e);
        };
        int rc = vb::run_offline_export({cfg, g_tmp + "/late.jsonl", 0, 0}, &ro);
        ::kill(::getpid(), SIGTERM);
        _exit((rc == 0 && ok.load()) ? 0 : 99);
    }
    int st = 0; while (::waitpid(pid, &st, 0) < 0 && errno == EINTR) {}
    CHECK(WIFEXITED(st) && WEXITSTATUS(st) == 0);
    const std::string o0 = g_tmp + "/z0.jsonl", o1 = g_tmp + "/f0.jsonl"; vb::OfflineOps ops; ops.skip_sigmask = true;
    CHECK(vb::run_offline_export({cfg0, o0, 0, 0}, &ops) == 1 && read_jsonl(o0).empty());
    ops.backend_factory = [](const std::string&, const std::string&, std::string&) { return std::make_unique<FailBackend>(); };
    CHECK(vb::run_offline_export({cfg, o1, 0, 0}, &ops) == 1);
    auto r1 = read_jsonl(o1);
    CHECK(r1.size() == 1 && r1[0].at("total_frames").get<uint64_t>() == 0 && r1[0].at("eof_reason").get<std::string>() == "error" && r1[0].at("frame_completeness").get<std::string>() == "incomplete");
    std::printf("offline[5]: sigmask inheritance, late signal exit 0 & 0-frame vs first-infer OK\n");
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
    // Zero unlink() guarantee verified statically on offline_export.cpp and dynamically on failures above.
    pid_t pid = ::fork(); CHECK(pid >= 0);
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
        for (;;) {
            vb::OfflineFrame fr; auto s = src->read(fr, 2000, [] { return false; }, err);
            if (s == vb::OfflineReadStatus::Eof) break;
            CHECK(s == vb::OfflineReadStatus::Frame && fr.orig_w == 160 && fr.orig_h == 120 && fr.media_pts_ns >= prev);
            prev = fr.media_pts_ns; ++n;
        }
        src->close(); CHECK(n >= 7); _exit(0);
    }
    int ws = 0; while (::waitpid(pid, &ws, 0) < 0 && errno == EINTR) {}
    CHECK(WIFEXITED(ws) && WEXITSTATUS(ws) == 0);
    auto dec = [](const std::string& p, int& nf, std::vector<int64_t>& pts) -> int {
        int fd = ::open(p.c_str(), O_RDONLY | O_CLOEXEC); CHECK(fd >= 0); std::string err;
        auto src = vb::create_offline_source({"file://" + p, "cpu", fd, 64, 64}, err); CHECK(src != nullptr);
        if (!src->open([] { return false; }, err)) { src->close(); return -1; }
        nf = 0; pts.clear();
        for (;;) {
            vb::OfflineFrame fr; auto s = src->read(fr, 2000, [] { return false; }, err);
            if (s == vb::OfflineReadStatus::Eof) { src->close(); return 0; }
            if (s == vb::OfflineReadStatus::Error) { src->close(); return -2; }
            CHECK(s == vb::OfflineReadStatus::Frame); pts.push_back(fr.media_pts_ns); ++nf;
        }
    };
    int nf = 0; std::vector<int64_t> pts;
    CHECK(dec(m_vfr, nf, pts) == 0 && nf >= 8 && pts[4] - pts[3] > pts[1] - pts[0]);
    CHECK(dec(m_dual, nf, pts) == 0 && nf >= 8 && dec(m_aud, nf, pts) == -1);
    int tr = dec(m_tr, nf, pts); CHECK(tr < 0 || nf < 22);
    const std::string cfg = syn_cfg("e2e.json", 4), out = g_tmp + "/e2e.jsonl";
    CHECK(run_subproc({g_bin, "--offline-export", out, "--config", cfg}) == 0);
    validate_native_jsonl(read_jsonl(out), "synthetic_generated", true);
    if (!g_onnx.empty() && exists(g_onnx)) {
        const std::string ccfg = g_tmp + "/cpu_e2e.json", cout = g_tmp + "/cpu_e2e.jsonl";
        write_text(ccfg, R"({"backend":{"name":"cpu","model_path":")" + g_onnx + R"("},"streams":[{"stream_id":"cam0","url":"file://)" + m_aac + R"("}]})");
        CHECK(run_subproc({g_bin, "--offline-export", cout, "--config", ccfg}) == 0);
        validate_native_jsonl(read_jsonl(cout), "media_pts", false);
    }
    std::printf("offline[6]: GStreamer B-frame+AAC (AAC disabled), renamed fdsrc, VFR, dual-video, audio-only, truncated OK\n");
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
#endif
}  // namespace
int main(int argc, char** argv) {
    CHECK(argc >= 2); g_bin = argv[1]; if (argc >= 3) g_onnx = argv[2];
    g_tmp = "/tmp/vb_test_offline_" + std::to_string(::getpid()); CHECK(::mkdir(g_tmp.c_str(), 0755) == 0);
    test_inv_geom_and_format(); test_oexcl_and_cli_safety(); test_pipe_pollerr_and_cancel_tail();
    test_latch_and_commit_barriers(); test_signals_and_zero_frame_vs_first_infer();
#if defined(VB_WITH_GST)
    test_gst_real_media(); test_pad_state_concurrency();
#endif
    (void)std::system(("rm -rf " + g_tmp).c_str()); std::printf("test_offline: ALL PASSED\n"); return 0;
}
