// End-to-end controlled file:// MP4 loop tests (W1-1c M05/M10/n1/n2, G4 only).
// Exercises real GStreamer filesrc(/proc/self/fd/N) ! decodebin with ffmpeg
// barcode-encoded H.264(+AAC) MP4 fixtures:
//   1. Pre-open read_fd symlink-swap TOCTOU barrier + zero FD leak;
//   2. 2 FPS (audio-first, trailing moov) & 30 FPS barcode cadence & 3-loop zero-drop;
//   3. Slow-inference (120 ms) target-loop EOF pause with holder_mu + LatestFrame::empty();
//   4. Corrupt & audio-only MP4 fail add cleanly without stream_state=error;
//   5. 1.0 s x 100-loop H.264+AAC soak with same-phase VmRSS & /proc/self/fd checks.
#include <dirent.h>
#include <gst/gst.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "check.h"
#include "sources/file_url.h"
#include "sources/gst_source.h"
#include "vb/backend.h"
#include "vb/json.h"
#include "vb/runtime.h"

namespace fs = std::filesystem;

namespace {

double steady_now_s() {
    return std::chrono::duration<double>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

int count_open_fds() {
    int count = 0;
    DIR* d = ::opendir("/proc/self/fd");
    if (!d) return -1;
    while (struct dirent* e = ::readdir(d)) {
        if (e->d_name[0] != '.') ++count;
    }
    ::closedir(d);
    return count;
}

double read_vm_rss_kib() {
    std::ifstream f("/proc/self/status");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("VmRSS:", 0) == 0) {
            double val = 0.0;
            if (std::sscanf(line.c_str() + 6, "%lf", &val) == 1) return val;
        }
    }
    return -1.0;
}

double median(std::vector<double> v) {
    CHECK(!v.empty());
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n % 2 == 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

constexpr int kW = 160;
constexpr int kH = 64;

int decode_barcode(const vb::FrameBuf& f) {
    CHECK(f.host != nullptr && f.w == kW && f.h == kH && f.fmt == vb::PixFmt::RGB888);
    int val = 0;
    for (int b = 0; b < 8; ++b) {
        const int x = b * 16 + 8;
        const int y = 8;
        const uint8_t* p = f.host + static_cast<size_t>(y) * f.stride + static_cast<size_t>(x) * 3;
        const int lum = (static_cast<int>(p[0]) + p[1] + p[2]) / 3;
        if (lum > 128) val |= (1 << b);
    }
    return val;
}

void make_barcode_mp4(const fs::path& out_mp4, int fps, int n_frames, bool audio_first) {
    const fs::path raw = out_mp4.string() + ".rgb";
    {
        std::ofstream rf(raw, std::ios::binary);
        std::vector<uint8_t> buf(static_cast<size_t>(kW) * kH * 3);
        for (int k = 0; k < n_frames; ++k) {
            std::fill(buf.begin(), buf.end(), 64);
            for (int b = 0; b < 8; ++b) {
                const uint8_t c = ((k >> b) & 1) ? 255 : 0;
                for (int y = 0; y < 16; ++y) {
                    for (int x = b * 16; x < (b + 1) * 16; ++x) {
                        uint8_t* p = buf.data() + (static_cast<size_t>(y) * kW + x) * 3;
                        p[0] = p[1] = p[2] = c;
                    }
                }
            }
            rf.write(reinterpret_cast<const char*>(buf.data()),
                     static_cast<std::streamsize>(buf.size()));
        }
        CHECK(rf.good());
    }
    const double dur = static_cast<double>(n_frames) / static_cast<double>(fps);
    char dur_buf[32];
    std::snprintf(dur_buf, sizeof(dur_buf), "%.3f", dur);
    std::string cmd;
    if (audio_first) {
        // Audio track placed before video track; default trailing moov atom.
        cmd = "ffmpeg -y -hide_banner -loglevel error "
              "-f rawvideo -pix_fmt rgb24 -s 160x64 -r " + std::to_string(fps) +
              " -i \"" + raw.string() + "\" "
              "-f lavfi -t " + std::string(dur_buf) + " -i anullsrc=r=44100:cl=mono "
              "-map 1:a -map 0:v -c:a aac -b:a 32k "
              "-c:v libx264 -preset ultrafast -pix_fmt yuv420p -g 10 -crf 18 -shortest \"" +
              out_mp4.string() + "\"";
    } else {
        cmd = "ffmpeg -y -hide_banner -loglevel error "
              "-f rawvideo -pix_fmt rgb24 -s 160x64 -r " + std::to_string(fps) +
              " -i \"" + raw.string() + "\" "
              "-c:v libx264 -preset ultrafast -pix_fmt yuv420p -g 10 -crf 18 \"" +
              out_mp4.string() + "\"";
    }
    const int rc = std::system(cmd.c_str());
    fs::remove(raw);
    CHECK(rc == 0 && fs::is_regular_file(out_mp4));
}

void make_audio_only_mp4(const fs::path& out_mp4) {
    const std::string cmd =
        "ffmpeg -y -hide_banner -loglevel error -f lavfi -t 0.5 "
        "-i anullsrc=r=44100:cl=mono -c:a aac -b:a 32k \"" + out_mp4.string() + "\"";
    CHECK(std::system(cmd.c_str()) == 0 && fs::is_regular_file(out_mp4));
}

// 1. Pre-open swap barrier: replace path with escaping symlink AFTER
//    open_controlled_file() obtains read_fd and BEFORE filesrc starts.
void test_read_fd_pre_open_swap_barrier(const fs::path& allow_dir, const fs::path& outside_dir) {
    const fs::path clip = allow_dir / "swap_clip.mp4";
    const fs::path outside = outside_dir / "evil.mp4";
    make_barcode_mp4(clip, /*fps=*/20, /*n_frames=*/10, /*audio_first=*/false);
    make_barcode_mp4(outside, /*fps=*/20, /*n_frames=*/5, /*audio_first=*/false);

    const int fd_base = count_open_fds();
    std::atomic<bool> swapped{false};
    vb::set_gst_file_open_hook_for_test([&](const vb::ValidatedFileSource&) {
        if (!swapped.exchange(true)) {
            fs::remove(clip);
            fs::create_symlink(outside, clip);
        }
    });

    vb::StreamSpec sp;
    sp.url = "file://" + clip.string();
    std::string err;
    auto src = vb::make_gst_source(sp, err);
    CHECK(src != nullptr);
    bool nr = false;
    CHECK(src->open_until(steady_now_s() + 5.0, err, &nr));
    CHECK(swapped.load());

    // Loop 1 must decode all 10 frames of the original verified inode.
    vb::FrameBuf f;
    int got = 0;
    bool eof = false;
    for (int i = 0; i < 200; ++i) {
        int rc = src->read(f, 500);
        if (rc == vb::FrameSource::kReadFrame) {
            CHECK(f.seq == static_cast<uint64_t>(got));
            CHECK(decode_barcode(f) == got);
            if (got == 3) {
                // Mid-play path swap again does not affect active verified fd.
                fs::remove(clip);
                fs::create_symlink(outside, clip);
            }
            ++got;
        } else if (rc == vb::FrameSource::kReadEof) {
            eof = true;
            break;
        } else if (rc < 0) {
            CHECK(false);
        }
    }
    CHECK(got == 10 && eof);

    // Loop 2 reopen must reject the escaping symlink with non_retryable=true.
    src->close();
    nr = false;
    err.clear();
    CHECK(!src->open_until(steady_now_s() + 5.0, err, &nr));
    CHECK(nr);
    src->shutdown();
    vb::set_gst_file_open_hook_for_test(nullptr);
    fs::remove(clip);
    CHECK(count_open_fds() == fd_base);
    std::printf("file_source: read_fd pre-open swap barrier & zero FD leak OK\n");
}

// 2. Direct 3-loop cadence & zero-drop barcode test for 2 FPS (audio-first,
//    trailing moov) and 30 FPS.
void test_cadence_and_zero_drop(const fs::path& allow_dir) {
    struct Case {
        const char* name;
        int fps;
        int n_frames;
        bool audio_first;
        double dt_lo, dt_hi;
        double loop_lo, loop_hi;
    };
    const Case cases[] = {
        {"2fps_audio_first", 2, 10, true, 0.425, 0.575, 4.7, 5.8},
        {"30fps_h264", 30, 60, false, 0.0266, 0.0400, 1.85, 2.5},
    };
    for (const auto& c : cases) {
        const fs::path clip = allow_dir / (std::string(c.name) + ".mp4");
        make_barcode_mp4(clip, c.fps, c.n_frames, c.audio_first);

        vb::StreamSpec sp;
        sp.url = "file://" + clip.string();
        std::string err;
        auto src = vb::make_gst_source(sp, err);
        CHECK(src != nullptr);

        uint64_t expect_seq = 0;
        std::vector<double> loop_t0;
        std::vector<double> deltas;
        for (int loop = 0; loop < 3; ++loop) {
            CHECK(src->open_until(steady_now_s() + 5.0, err));
            double prev_t = -1.0;
            int got = 0;
            bool eof = false;
            vb::FrameBuf f;
            for (int tries = 0; tries < c.n_frames * 20; ++tries) {
                int rc = src->read(f, 500);
                if (rc == vb::FrameSource::kReadFrame) {
                    CHECK(f.seq == expect_seq++);
                    CHECK(decode_barcode(f) == got);
                    if (got == 0) loop_t0.push_back(f.t_mono_s);
                    if (prev_t > 0.0) deltas.push_back(f.t_mono_s - prev_t);
                    prev_t = f.t_mono_s;
                    ++got;
                } else if (rc == vb::FrameSource::kReadEof) {
                    eof = true;
                    break;
                } else if (rc < 0) {
                    CHECK(false);
                }
            }
            CHECK(got == c.n_frames && eof);
            src->close();
        }
        src->shutdown();
        CHECK(expect_seq == static_cast<uint64_t>(3 * c.n_frames));
        const double med_dt = median(deltas);
        const double t_loop1 = loop_t0[1] - loop_t0[0];
        const double t_loop2 = loop_t0[2] - loop_t0[1];
        std::printf("file_source %s: med_dt=%.4fs T_loop=(%.3fs, %.3fs)\n",
                    c.name, med_dt, t_loop1, t_loop2);
        CHECK(med_dt >= c.dt_lo && med_dt <= c.dt_hi);
        CHECK(t_loop1 >= c.loop_lo && t_loop1 <= c.loop_hi);
        CHECK(t_loop2 >= c.loop_lo && t_loop2 <= c.loop_hi);
    }
}

// 3. Slow inference (120 ms) on 30 FPS clip + target-loop EOF pause sampling (n2)
//    + corrupt/audio-only add failure without stream_state=error.
void test_slow_infer_drop_and_bad_files(const fs::path& allow_dir) {
    struct SlowState {
        std::mutex mu;
        std::vector<uint64_t> seqs;
        std::vector<int> codes;
    };
    struct SlowCtx : public vb::InferenceContext {
        std::shared_ptr<SlowState> st;
        int infer_ms;
        SlowCtx(std::shared_ptr<SlowState> s, int ms) : st(std::move(s)), infer_ms(ms) {}
        int infer(const vb::FrameBuf* const* frames, size_t n, float, float,
                  vb::DetectionResult* out, std::string&) override {
            std::this_thread::sleep_for(std::chrono::milliseconds(infer_ms));
            for (size_t i = 0; i < n; ++i) {
                out[i].dets.clear();
                out[i].kpts.clear();
                out[i].inference_ms = static_cast<float>(infer_ms);
                std::lock_guard<std::mutex> lk(st->mu);
                st->seqs.push_back(frames[i]->seq);
                st->codes.push_back(decode_barcode(*frames[i]));
            }
            return 0;
        }
    };
    struct GstFileBackend : public vb::Backend {
        std::shared_ptr<SlowState> st;
        int infer_ms;
        GstFileBackend(std::shared_ptr<SlowState> s, int ms) : st(std::move(s)), infer_ms(ms) {}
        const char* name() const override { return "test_gst_file"; }
        vb::Caps caps() const override { vb::Caps c; c.file_source = true; return c; }
        std::pair<int, int> model_hw() const override { return {160, 64}; }
        std::string model_sha256() const override { return "test_gst_file"; }
        std::unique_ptr<vb::FrameSource> create_source(const vb::StreamSpec& s,
                                                       std::string& e) override {
            return vb::make_gst_source(s, e);
        }
        std::unique_ptr<vb::InferenceContext> create_context(int, std::string&) override {
            return std::make_unique<SlowCtx>(st, infer_ms);
        }
    };

    const fs::path clip = allow_dir / "30fps_h264.mp4";
    const fs::path corrupt = allow_dir / "corrupt_add.mp4";
    const fs::path audio_only = allow_dir / "audio_only.mp4";
    {
        std::ofstream cf(corrupt, std::ios::binary);
        cf << "garbage-not-mp4";
    }
    make_audio_only_mp4(audio_only);

    auto slow = std::make_shared<SlowState>();
    vb::Writer w;
    std::mutex rmu;
    std::vector<vb::Json> replies, states, stats_recs;
    w.start([](const uint8_t*, size_t) {});
    vb::RuntimeConfig cfg;
    cfg.backend_name = "test_gst_file";
    cfg.open_timeout_s = 3.0;
    cfg.status_interval_s = 60.0;
    vb::Runtime rt(std::make_unique<GstFileBackend>(slow, 120), cfg, w);
    rt.on_reply_record = [&](const vb::Json& j) {
        std::lock_guard<std::mutex> lk(rmu);
        const std::string op = j.value("op", std::string());
        if (op == "reply") replies.push_back(j);
        else if (op == "stream_state") states.push_back(j);
        else if (op == "stats") stats_recs.push_back(j);
    };
    std::string err;
    CHECK(rt.start(err));

    auto wait_reply = [&](const std::string& req, int ms) -> vb::Json {
        const auto dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(ms);
        while (std::chrono::steady_clock::now() < dl) {
            {
                std::lock_guard<std::mutex> lk(rmu);
                for (const auto& j : replies)
                    if (j.value("req", std::string()) == req) return j;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        return vb::Json();
    };

    // Corrupt & audio-only files fail add with ok:false and emit ZERO stream_state=error.
    const int fd_before_bad = count_open_fds();
    rt.handle_line(vb::Json{{"op", "add"}, {"req", "bad-corrupt"},
                            {"stream", {{"index", 1}, {"id", "bad1"},
                                        {"url", "file://" + corrupt.string()}}}});
    rt.handle_line(vb::Json{{"op", "add"}, {"req", "bad-audio"},
                            {"stream", {{"index", 2}, {"id", "bad2"},
                                        {"url", "file://" + audio_only.string()}}}});
    auto r1 = wait_reply("bad-corrupt", 6000);
    auto r2 = wait_reply("bad-audio", 6000);
    CHECK(!r1.is_null() && !r1.value("ok", true));
    CHECK(!r2.is_null() && !r2.value("ok", true));
    {
        std::lock_guard<std::mutex> lk(rmu);
        for (const auto& st : states)
            CHECK(st.value("state", std::string()) != "error");
    }
    CHECK(count_open_fds() == fd_before_bad);

    // Slow-infer n2 sampling: pause at target loop 2 EOF before reopen.
    std::mutex pmu;
    std::condition_variable pcv;
    bool paused_loop2 = false, release_loop2 = false;
    double t_start = steady_now_s();
    double t_loop1_eof = 0.0;
    rt.on_file_eof_before_reopen_hook = [&](uint32_t, uint64_t loop_num) {
        if (loop_num == 1) {
            t_loop1_eof = steady_now_s();
        } else if (loop_num == 2) {
            std::unique_lock<std::mutex> lk(pmu);
            paused_loop2 = true;
            pcv.notify_all();
            pcv.wait(lk, [&] { return release_loop2; });
        }
    };
    rt.handle_line(vb::Json{{"op", "add"}, {"req", "slow-add"},
                            {"stream", {{"index", 0}, {"id", "s0"},
                                        {"url", "file://" + clip.string()}}}});
    auto r_ok = wait_reply("slow-add", 5000);
    CHECK(!r_ok.is_null() && r_ok.value("ok", false));

    {
        std::unique_lock<std::mutex> lk(pmu);
        CHECK(pcv.wait_for(lk, std::chrono::seconds(15), [&] { return paused_loop2; }));
    }
    // Stream stays registered; wait until holder_mu shows !busy AND LatestFrame::empty().
    auto st = rt.stream(0);
    CHECK(st != nullptr);
    const auto drain_dl = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    bool drained = false;
    while (std::chrono::steady_clock::now() < drain_dl) {
        {
            std::lock_guard<std::mutex> hlk(st->holder_mu);
            if (!st->busy && st->latest.empty()) {
                drained = true;
                break;
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    CHECK(drained);

    const uint64_t d_before = st->latest.dropped();
    CHECK(d_before > 0);
    rt.emit_stats();
    uint64_t reported_dropped = 0;
    {
        std::lock_guard<std::mutex> lk(rmu);
        CHECK(!stats_recs.empty());
        const auto& last_st = stats_recs.back().at("streams");
        CHECK(last_st.size() == 1);
        reported_dropped = last_st[0].at("dropped_frames").get<uint64_t>();
    }
    const uint64_t d_after = st->latest.dropped();
    CHECK(reported_dropped == d_before);
    CHECK(d_before == d_after);

    // Check loop 1 duration stayed near source clock (not slowed to 60*0.12=7.2s),
    // seq strictly increasing, and barcode skipped frames.
    CHECK(t_loop1_eof - t_start < 3.5);
    {
        std::lock_guard<std::mutex> lk(slow->mu);
        CHECK(slow->seqs.size() >= 5);
        bool saw_skip = false;
        for (size_t i = 1; i < slow->seqs.size(); ++i) {
            CHECK(slow->seqs[i] > slow->seqs[i - 1]);
            if (slow->seqs[i] > slow->seqs[i - 1] + 1) saw_skip = true;
        }
        CHECK(saw_skip);
    }

    {
        std::lock_guard<std::mutex> lk(pmu);
        release_loop2 = true;
    }
    pcv.notify_all();
    rt.stop();
    w.stop();
    std::printf("file_source: n2 slow-infer drop (dropped=%llu) & bad-file add reject OK\n",
                static_cast<unsigned long long>(d_before));
}

// 4. Fast 1.0s x 100-loop H.264+AAC barcode soak + same-phase VmRSS & FD check (n1).
void test_100_loop_soak(const fs::path& allow_dir) {
    const fs::path clip = allow_dir / "soak_1s_10fps.mp4";
    make_barcode_mp4(clip, /*fps=*/10, /*n_frames=*/10, /*audio_first=*/true);

    vb::StreamSpec sp;
    sp.url = "file://" + clip.string();
    std::string err;
    auto src = vb::make_gst_source(sp, err);
    CHECK(src != nullptr);

    uint64_t expect_seq = 0;
    std::vector<int> sample_loops;
    std::vector<double> sample_rss_kib;
    std::vector<int> sample_fds;
    struct SoakRow { int loop; uint64_t seq; int fds; double rss_kib; };
    std::vector<SoakRow> all_rows;
    all_rows.reserve(100);

    for (int loop = 1; loop <= 100; ++loop) {
        CHECK(src->open_until(steady_now_s() + 5.0, err));
        int got = 0;
        bool eof = false;
        vb::FrameBuf f;
        for (int tries = 0; tries < 200; ++tries) {
            int rc = src->read(f, 500);
            if (rc == vb::FrameSource::kReadFrame) {
                CHECK(f.seq == expect_seq++);
                const int bc = decode_barcode(f);
                if (bc != got) {
                    std::fprintf(stderr, "soak barcode mismatch loop=%d got=%d bc=%d\n",
                                 loop, got, bc);
                }
                CHECK(bc == got);
                if (got == 0) {
                    const double rss = read_vm_rss_kib();
                    const int fds = count_open_fds();
                    all_rows.push_back({loop, f.seq, fds, rss});
                    if (loop % 10 == 0) {
                        sample_loops.push_back(loop);
                        sample_rss_kib.push_back(rss);
                        sample_fds.push_back(fds);
                    }
                }
                ++got;
            } else if (rc == vb::FrameSource::kReadEof) {
                eof = true;
                break;
            } else if (rc < 0) {
                CHECK(false);
            }
        }
        CHECK(got == 10 && eof);
        src->close();
    }
    src->shutdown();
    CHECK(expect_seq == 1000);
    CHECK(all_rows.size() == 100);
    CHECK(sample_loops.size() == 10);  // loops 10, 20, ..., 100
    if (const char* csv_path = std::getenv("VB_SOAK_CSV"); csv_path && *csv_path) {
        std::ofstream cf(csv_path);
        cf << "loop,seq,fd_count,vm_rss_kib\n";
        for (const auto& r : all_rows) {
            cf << r.loop << "," << r.seq << "," << r.fds << "," << r.rss_kib << "\n";
        }
        CHECK(cf.good());
    }

    const int fd10 = sample_fds.front();
    const int fd100 = sample_fds.back();
    const double rss10 = sample_rss_kib.front();
    const double rss100 = sample_rss_kib.back();
    const double rss_delta_kib = rss100 - rss10;
    const double rss_limit_kib = std::max(8192.0, 0.05 * rss10);

    // OLS slope over loops 20..100 (indices 1..9), in MiB/loop.
    double sx = 0, sy = 0, sxx = 0, sxy = 0;
    const int m = 9;
    for (int i = 1; i < 10; ++i) {
        const double x = static_cast<double>(sample_loops[static_cast<size_t>(i)]);
        const double y = sample_rss_kib[static_cast<size_t>(i)] / 1024.0;
        sx += x; sy += y; sxx += x * x; sxy += x * y;
    }
    const double slope_mib = (m * sxy - sx * sy) / (m * sxx - sx * sx);

    std::printf("file_source 100-loop soak: seq=0..999 fd(10->100)=%d->%d "
                "VmRSS(10->100)=%.1f->%.1f KiB (delta=%.1f KiB, slope=%.5f MiB/loop)\n",
                fd10, fd100, rss10, rss100, rss_delta_kib, slope_mib);
    CHECK(fd100 - fd10 <= 0);
    CHECK(rss_delta_kib <= rss_limit_kib);
    CHECK(slope_mib <= 0.1);
}

// 5. B1: Real GstSource concurrent read() vs close() barriers for BOTH exact
//    interleavings (session acquired before close completes; local dual refs
//    acquired before close completes) + fresh gen-2 open/read.
void test_b1_concurrent_read_and_close_barriers() {
    struct Gate {
        std::mutex mu; std::condition_variable cv; bool open = false;
        void signal() { std::lock_guard<std::mutex> lk(mu); open = true; cv.notify_all(); }
        void wait() { std::unique_lock<std::mutex> lk(mu); cv.wait(lk, [&] { return open; }); }
    };
    ::unsetenv("VB_PRODUCTION");
    for (int seq = 0; seq < 2; ++seq) {
        vb::StreamSpec sp;
        sp.url = "videotestsrc is-live=true ! video/x-raw,width=64,height=48,framerate=30/1";
        std::string err;
        auto src = vb::make_gst_source(sp, err);
        CHECK(src != nullptr && src->open(err));
        vb::FrameBuf f;
        CHECK(src->read(f, 2000) == vb::FrameSource::kReadFrame);
        const uint64_t gen1_seq = f.seq;

        Gate hit_barrier, release_barrier;
        std::atomic<bool> armed{true};
        if (seq == 0) {
            vb::set_gst_read_hooks_for_test(
                [&] { if (armed.exchange(false)) { hit_barrier.signal(); release_barrier.wait(); } },
                nullptr);
        } else {
            vb::set_gst_read_hooks_for_test(
                nullptr,
                [&](void*) { if (armed.exchange(false)) { hit_barrier.signal(); release_barrier.wait(); } });
        }
        int read_rc = 999;
        std::thread reader([&] { vb::FrameBuf rf; read_rc = src->read(rf, 1000); });
        hit_barrier.wait();
        src->close();
        release_barrier.signal();
        reader.join();
        vb::set_gst_read_hooks_for_test(nullptr, nullptr);
        if (seq == 0) CHECK(read_rc == vb::FrameSource::kReadError);
        else CHECK(read_rc <= 0);

        CHECK(src->open(err));
        vb::FrameBuf f2;
        CHECK(src->read(f2, 2000) == vb::FrameSource::kReadFrame);
        CHECK(f2.seq > gen1_seq && f2.w == 64 && f2.h == 48);
        src->shutdown();
    }
    std::printf("file_source: B1 concurrent read/close barriers (both sequences + gen2) OK\n");
}

// 6. M3: Real GstSource bus ERROR vs EOS priority in BOTH orders after final frame.
void test_m3_bus_error_beats_eos_both_orders() {
    ::unsetenv("VB_PRODUCTION");
    for (bool error_first : {true, false}) {
        vb::StreamSpec sp;
        sp.url = "videotestsrc is-live=true num-buffers=1 ! video/x-raw,width=64,height=48,framerate=60/1";
        std::string err;
        auto src = vb::make_gst_source(sp, err);
        CHECK(src != nullptr && src->open(err));
        vb::FrameBuf f;
        CHECK(src->read(f, 2000) == vb::FrameSource::kReadFrame);

        std::atomic<bool> injected{false};
        vb::set_gst_read_hooks_for_test(nullptr, [&](void* pl_ptr) {
            if (!injected.exchange(true)) {
                auto* pl = GST_ELEMENT(pl_ptr);
                GstBus* bus = gst_element_get_bus(pl);
                CHECK(bus != nullptr);
                GError* gerr = g_error_new_literal(GST_STREAM_ERROR, GST_STREAM_ERROR_FAILED,
                                                   "injected terminal bus error");
                GstMessage* m_err = gst_message_new_error(GST_OBJECT(pl), gerr, "m3 test");
                g_error_free(gerr);
                GstMessage* m_eos = gst_message_new_eos(GST_OBJECT(pl));
                if (error_first) { gst_bus_post(bus, m_err); gst_bus_post(bus, m_eos); }
                else { gst_bus_post(bus, m_eos); gst_bus_post(bus, m_err); }
                gst_object_unref(bus);
            }
        });
        int rc = src->read(f, 2000);
        vb::set_gst_read_hooks_for_test(nullptr, nullptr);
        CHECK(rc == vb::FrameSource::kReadError);
        CHECK(src->read(f, 200) == vb::FrameSource::kReadError);
        src->shutdown();
    }
    std::printf("file_source: M3 bus ERROR beats EOS in both orders OK\n");
}

}  // namespace

int main() {
    std::string tmpl = "/tmp/vb_file_source_XXXXXX";
    std::vector<char> tbuf(tmpl.begin(), tmpl.end());
    tbuf.push_back('\0');
    char* td = ::mkdtemp(tbuf.data());
    CHECK(td != nullptr);
    const fs::path base(td);
    const fs::path allow_dir = base / "allow";
    const fs::path outside_dir = base / "outside";
    fs::create_directories(allow_dir);
    fs::create_directories(outside_dir);

    ::setenv("VB_ALLOW_FILE_DIR", allow_dir.c_str(), 1);
    std::string err;
    CHECK(vb::reload_allow_file_dir(&err));

    test_b1_concurrent_read_and_close_barriers();
    test_m3_bus_error_beats_eos_both_orders();
    test_read_fd_pre_open_swap_barrier(allow_dir, outside_dir);
    test_cadence_and_zero_drop(allow_dir);
    test_slow_infer_drop_and_bad_files(allow_dir);
    test_100_loop_soak(allow_dir);

    ::unsetenv("VB_ALLOW_FILE_DIR");
    vb::reload_allow_file_dir();
    fs::remove_all(base);
    std::printf("test_file_source: all checks passed\n");
    return 0;
}
