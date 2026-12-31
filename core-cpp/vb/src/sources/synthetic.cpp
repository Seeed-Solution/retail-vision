// Synthetic frame source + inference backend (spec BASE-1 §8 M1.7).
//
// URL: synthetic://?w=1280&h=720&fps=15&boxes=3[&fail_at_seq=N]
//   - deterministic pixel pattern, seq increments monotonically and survives
//     close()/open() (so a forced failure at fail_at_seq happens once);
//   - fail_at_seq: read() returns -1 once when seq reaches that value
//     (used by test_pool to exercise the reconnect path).
#include <cerrno>
#include <climits>
#include <algorithm>
#include <condition_variable>
#include <mutex>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <thread>

#include "sources/synthetic.h"
#include "sources/offline_source.h"
#include <optional>
#include "dev_tensor.h"
#include "vb/json.h"
#include "vb/letterbox.h"

namespace vb {

namespace {

double now_s() {
    using namespace std::chrono;
    return duration_cast<duration<double>>(steady_clock::now().time_since_epoch()).count();
}

double now_ms_epoch() {
    using namespace std::chrono;
    return duration<double, std::milli>(system_clock::now().time_since_epoch()).count();
}

// Minimal query-string parser for the synthetic URL (after '?').
std::map<std::string, std::string> parse_query(const std::string& url) {
    std::map<std::string, std::string> q;
    size_t pos = url.find('?');
    if (pos == std::string::npos) return q;
    size_t start = pos + 1;
    while (start <= url.size()) {
        size_t amp = url.find('&', start);
        if (amp == std::string::npos) amp = url.size();
        if (amp > start) {
            std::string kv = url.substr(start, amp - start);
            size_t eq = kv.find('=');
            if (eq == std::string::npos) q[kv] = "";
            else q[kv.substr(0, eq)] = kv.substr(eq + 1);
        }
        start = amp + 1;
    }
    return q;
}

long query_int(const std::map<std::string, std::string>& q, const char* key, long dflt) {
    auto it = q.find(key);
    if (it == q.end() || it->second.empty()) return dflt;
    char* end = nullptr;
    long v = std::strtol(it->second.c_str(), &end, 10);
    return (end && *end == '\0') ? v : dflt;
}

// Narrow a parsed value into int without wrapping: a url carrying a value
// beyond int range must end up out of bounds (and be refused), not folded into
// a small positive size.
int query_int32(const std::map<std::string, std::string>& q, const char* key, int dflt) {
    const long v = query_int(q, key, dflt);
    if (v > INT_MAX) return INT_MAX;
    if (v < INT_MIN) return INT_MIN;
    return static_cast<int>(v);
}

struct SyntheticParams {
    int w = 1280, h = 720, fps = 15, boxes = 3;
    int open_delay_ms = 0, read_delay_ms = 0;  // deterministic test controls
    uint64_t fail_at_seq = 0;  // 0 = never fail

    static SyntheticParams from_url(const std::string& url) {
        auto q = parse_query(url);
        SyntheticParams p;
        p.w = query_int32(q, "w", p.w);
        p.h = query_int32(q, "h", p.h);
        p.fps = query_int32(q, "fps", p.fps);
        p.boxes = query_int32(q, "boxes", p.boxes);
        p.open_delay_ms = std::max(0, query_int32(q, "open_delay_ms", 0));
        p.read_delay_ms = std::max(0, query_int32(q, "read_delay_ms", 0));
        p.fail_at_seq = static_cast<uint64_t>(query_int(q, "fail_at_seq", 0));
        if (p.w <= 0) p.w = 1280;
        if (p.h <= 0) p.h = 720;
        if (p.fps <= 0) p.fps = 15;
        if (p.fps > 1000) p.fps = 1000;
        if (p.boxes < 0) p.boxes = 3;
        return p;
    }
};

class SyntheticSource : public FrameSource {
public:
    explicit SyntheticSource(SyntheticParams p) : p_(p) {}

    bool open(std::string& err) override {
        std::unique_lock<std::mutex> lk(mu_);
        if (is_shutdown()) {
            err = "source shut down";
            return false;
        }
        // If close() arrived before the first open() ever succeeded (e.g.
        // Runtime::stop() cancelling an in-flight add), fail immediately.
        // After a prior successful open, close()+open() is a reconnect.
        if (closed_ && !ever_opened_) {
            err = "source closed";
            return false;
        }
        closed_ = false;
        if (p_.open_delay_ms > 0) {
            if (cv_.wait_for(lk, std::chrono::milliseconds(p_.open_delay_ms),
                             [this] { return closed_ || is_shutdown(); })) {
                err = is_shutdown() ? "source shut down" : "source closed";
                return false;
            }
        }
        if (is_shutdown()) {
            err = "source shut down";
            return false;
        }
        ever_opened_ = true;
        next_tick_s_ = now_s();
        delay_target_s_ = 0.0;
        return true;
    }

    int read(FrameBuf& out, int timeout_ms) override {
        uint64_t seq = 0;
        {
            std::unique_lock<std::mutex> lk(mu_);
            if (closed_ || is_shutdown()) return -1;
            const double slice_limit_s =
                timeout_ms > 0 ? now_s() + static_cast<double>(timeout_ms) / 1000.0 : 0.0;

            if (p_.read_delay_ms > 0) {
                if (delay_target_s_ <= 0.0) {
                    delay_target_s_ = now_s() + static_cast<double>(p_.read_delay_ms) / 1000.0;
                }
                const double now = now_s();
                if (delay_target_s_ > now) {
                    const bool sliced = timeout_ms > 0 && slice_limit_s < delay_target_s_;
                    const double wait_until = sliced ? slice_limit_s : delay_target_s_;
                    if (cv_.wait_for(lk, std::chrono::duration<double>(std::max(0.0, wait_until - now)),
                                     [this] { return closed_ || is_shutdown(); })) {
                        return -1;
                    }
                    if (sliced) {
                        return 0;  // timeout_ms elapsed before read_delay_ms completed
                    }
                }
                delay_target_s_ = 0.0;
            }

            const double now = now_s();
            if (next_tick_s_ > now) {
                const bool sliced = timeout_ms > 0 && slice_limit_s < next_tick_s_;
                const double wait_until = sliced ? slice_limit_s : next_tick_s_;
                if (cv_.wait_for(lk, std::chrono::duration<double>(std::max(0.0, wait_until - now)),
                                 [this] { return closed_ || is_shutdown(); })) {
                    return -1;
                }
                if (sliced) {
                    return 0;  // timeout_ms elapsed before next frame tick
                }
            }
            if (closed_ || is_shutdown()) return -1;
            next_tick_s_ += 1.0 / static_cast<double>(p_.fps);
            seq = seq_++;
            if (p_.fail_at_seq != 0 && seq == p_.fail_at_seq) return -1;
        }
        // Re-checked here as well as at add time: the allocation below must
        // never be sized by an overflowing product.
        const size_t row_bytes = static_cast<size_t>(p_.w) * 3;
        const size_t rows = static_cast<size_t>(p_.h);
        if (row_bytes == 0 || rows == 0 ||
            rows > kSyntheticMaxFrameBytes / row_bytes)
            return -1;
        const size_t bytes = row_bytes * rows;
        auto pixels = std::make_shared<std::vector<uint8_t>>(bytes);
        for (size_t i = 0; i < pixels->size(); ++i)
            (*pixels)[i] = static_cast<uint8_t>((seq * 31 + i) & 0xff);
        out.stream_index = 0;
        out.seq = seq;
        out.wall_ms = now_ms_epoch();
        out.t_mono_s = now_s();
        out.w = p_.w;
        out.h = p_.h;
        out.stride = p_.w * 3;
        out.fmt = PixFmt::RGB888;
        out.mem = Mem::Host;
        out.host = pixels->data();
        out.full_host = out.host;
        out.full_stride = out.stride;
        out.full_w = p_.w;
        out.full_h = p_.h;
        out.hold = pixels;
        return 1;
    }

    void close() override {
        {
            std::lock_guard<std::mutex> lk(mu_);
            closed_ = true;
            delay_target_s_ = 0.0;
        }
        cv_.notify_all();
    }
    const char* decode_path() const override { return "synthetic"; }

private:
    SyntheticParams p_;
    std::mutex mu_;
    std::condition_variable cv_;
    bool closed_ = false;
    bool ever_opened_ = false;
    uint64_t seq_ = 0;
    double next_tick_s_ = 0;
    double delay_target_s_ = 0;
};

class SyntheticContext : public InferenceContext, public RawTensorSource {
public:
    SyntheticContext(int model_w, int model_h, int boxes, double infer_ms,
                     bool raw, Align align)
        : model_w_(model_w), model_h_(model_h), boxes_(boxes), infer_ms_(infer_ms),
          raw_(raw), align_(align) {}

    // §6.12: raw outputs of the most recent infer() (frames[0]).
    bool last_raw_tensors(std::vector<DevTensor>& out) override {
        std::lock_guard<std::mutex> lk(raw_mu_);
        out = last_raw_;
        return !out.empty();
    }

    int infer(const FrameBuf* const* frames, size_t n, float score, float nms,
              DetectionResult* out, std::string& err) override {
        (void)score;
        (void)nms;
        (void)err;
        if (infer_ms_ > 0)
            std::this_thread::sleep_for(std::chrono::duration<double>(infer_ms_ / 1000.0));
        for (size_t i = 0; i < n; ++i) {
            const FrameBuf& f = *frames[i];
            DetectionResult& r = out[i];
            r.geom = LetterboxGeom::fit(f.w, f.h, model_w_, model_h_, align_);
            r.dets.clear();
            r.kpts.clear();
            for (int k = 0; k < boxes_; ++k) {
                double s = static_cast<double>(f.seq);
                float cx = static_cast<float>(
                    0.10 + 0.003 * s + 0.25 * k - std::floor(0.10 + 0.003 * s + 0.25 * k));
                float cy = static_cast<float>(0.5 + 0.05 * std::sin(0.1 * s + k));
                Detection d;
                d.cx = cx;
                d.cy = cy;
                d.w = 0.12f;
                d.h = 0.20f;
                d.score = 0.90f;
                d.class_id = k;
                r.dets.push_back(d);
            }
            if (raw_) {
                // §6.12 dev mode: keep the would-be decoded boxes as one raw
                // f32 [boxes, 5] tensor (cx, cy, w, h, score rows), and decode
                // nothing (VBR1 n_det = 0, like the shared "raw" decoder).
                if (i == 0) {
                    DevTensor t;
                    t.name = "output0";
                    t.dims = {boxes_, 5};
                    t.data.resize(static_cast<size_t>(boxes_) * 5 * sizeof(float));
                    float* dst = reinterpret_cast<float*>(t.data.data());
                    for (int k = 0; k < boxes_; ++k) {
                        const Detection& d = r.dets[static_cast<size_t>(k)];
                        dst[k * 5 + 0] = d.cx;
                        dst[k * 5 + 1] = d.cy;
                        dst[k * 5 + 2] = d.w;
                        dst[k * 5 + 3] = d.h;
                        dst[k * 5 + 4] = d.score;
                    }
                    std::lock_guard<std::mutex> lk(raw_mu_);
                    last_raw_.assign(1, std::move(t));
                }
                r.dets.clear();
            }
            r.preprocess_ms = 0;
            r.inference_ms = static_cast<float>(infer_ms_);
            r.postprocess_ms = 0;
        }
        return 0;
    }

private:
    int model_w_, model_h_, boxes_;
    double infer_ms_;
    bool raw_;
    Align align_ = Align::Center;
    std::mutex raw_mu_;
    std::vector<DevTensor> last_raw_;
};

class SyntheticBackend : public Backend {
public:
    explicit SyntheticBackend(const std::string& json) {
        if (!json.empty()) {
            std::string err;
            Json j = json_parse(json);
            if (j.contains("max_batch"))
                max_batch_ = std::min(8, std::max(1, j.at("max_batch").get<int>()));
            if (j.contains("model_w")) model_w_ = j.at("model_w").get<int>();
            if (j.contains("model_h")) model_h_ = j.at("model_h").get<int>();
            if (j.contains("boxes")) boxes_ = std::max(0, j.at("boxes").get<int>());
            if (j.contains("infer_ms")) infer_ms_ = j.at("infer_ms").get<double>();
            auto aj = j.find("align");
            if (aj != j.end() && aj->is_string()) {
                align_ = align_from_string(aj->get<std::string>());
            }
            auto dj = j.find("decoder");
            if (dj != j.end() && dj->is_object())
                raw_ = dj->value("type", std::string()) == "raw";  // §6.12
        }
    }

    const char* name() const override { return "synthetic"; }
    Caps caps() const override {
        Caps c;
        c.max_contexts = 8;
        c.max_batch = max_batch_;
        c.keypoints = 0;
        c.exclusive_device = false;
        return c;
    }
    std::pair<int, int> model_hw() const override { return {model_w_, model_h_}; }
    std::string model_sha256() const override {
        return "0000000000000000000000000000000000000000000000000000000000synthetic";
    }
    std::unique_ptr<FrameSource> create_source(const StreamSpec& s,
                                               std::string& err) override {
        if (s.url.rfind("synthetic://", 0) != 0) {
            err = "synthetic backend cannot open url: " + s.url;
            return nullptr;
        }
        SyntheticParams p = SyntheticParams::from_url(s.url);
        if (!synthetic_dims_ok(p.w, p.h, err)) return nullptr;
        return std::make_unique<SyntheticSource>(p);
    }
    std::unique_ptr<InferenceContext> create_context(int index,
                                                     std::string& err) override {
        (void)index;
        (void)err;
        return std::make_unique<SyntheticContext>(model_w_, model_h_, boxes_, infer_ms_,
                                                  raw_, align_);
    }

private:
    int max_batch_ = 2, model_w_ = 640, model_h_ = 640, boxes_ = 3;
    double infer_ms_ = 0;
    bool raw_ = false;
    Align align_ = Align::Center;
};

}  // namespace

bool synthetic_dims_ok(int w, int h, std::string& err) {
    if (w <= 0 || h <= 0 || w > kSyntheticMaxDim || h > kSyntheticMaxDim) {
        err = "synthetic source size out of range (1.." +
              std::to_string(kSyntheticMaxDim) + "): " + std::to_string(w) + "x" +
              std::to_string(h);
        return false;
    }
    const std::size_t row_bytes = static_cast<std::size_t>(w) * 3;
    if (static_cast<std::size_t>(h) > kSyntheticMaxFrameBytes / row_bytes) {
        err = "synthetic frame too large: " + std::to_string(w) + "x" +
              std::to_string(h);
        return false;
    }
    return true;
}

std::unique_ptr<Backend> make_synthetic_backend(const std::string& backend_json,
                                                std::string& err) {
    std::string dec;
    if (!validate_synthetic_backend_json(backend_json, dec, err)) return nullptr;
    return std::make_unique<SyntheticBackend>(backend_json);
}

bool validate_synthetic_backend_json(const std::string& json, std::string& dec_out, std::string& err, bool offline_strict) {
    try {
        if (json.empty()) return true;
        Json j = json_parse(json); if (!j.is_object()) { err = "synthetic backend json must be object"; return false; }
        auto chk_int = [&](const char* k, bool pos_dim) {
            auto it = j.find(k); if (it == j.end()) return true;
            int v = 0; bool ok = it->is_number_integer() && (it->is_number_unsigned() ? (it->get<uint64_t>() <= static_cast<uint64_t>(INT_MAX) && ((v = static_cast<int>(it->get<uint64_t>())), true)) : (it->get<int64_t>() >= INT_MIN && it->get<int64_t>() <= INT_MAX && ((v = static_cast<int>(it->get<int64_t>())), true)));
            if (!ok) { err = std::string("backend.") + k + " must be integer"; return false; }
            if (offline_strict && pos_dim && (v <= 0 || v > kSyntheticMaxDim)) { err = std::string("backend.") + k + " out of range"; return false; }
            return true;
        };
        if (!chk_int("max_batch", false) || !chk_int("model_w", true) || !chk_int("model_h", true) || !chk_int("boxes", false)) return false;
        if (auto it = j.find("infer_ms"); it != j.end() && (!it->is_number() || !std::isfinite(it->get<double>()) || (offline_strict && (it->get<double>() < 0.0 || it->get<double>() > 60000.0)))) { err = "backend.infer_ms invalid"; return false; }
        if (auto dj = j.find("decoder"); dj != j.end() && !dj->is_null()) {
            if (!dj->is_object()) { err = "backend.decoder must be object"; return false; }
            if (auto t = dj->find("type"); t != dj->end()) { if (!t->is_string()) { err = "backend.decoder.type must be string"; return false; } dec_out = t->get<std::string>(); }
        }
        return true;
    } catch (const std::exception& e) { err = e.what(); return false; }
}

namespace {
bool parse_strict_long(const std::string& s, long& out) {
    if (s.empty()) return false;
    char* end = nullptr; errno = 0; long v = std::strtol(s.c_str(), &end, 10);
    if (errno != 0 || !end || *end != '\0') return false;
    out = v; return true;
}
class SyntheticOfflineSource : public OfflineSource {
public:
    SyntheticOfflineSource(SyntheticParams p, uint64_t n) : p_(p), total_frames_(n) {}
    bool open(const OfflineStopCheck& stop, std::string& err) override {
        if (!sleep_check(p_.open_delay_ms, stop)) return false;
        if (total_frames_ == 0) { err = "synthetic source has 0 frames"; return false; }
        next_seq_ = 0; first_frame_.reset();
        OfflineFrame f; if (!build_frame(0, f, err)) return false;
        next_seq_ = 1; first_frame_ = std::move(f); return true;
    }
    OfflineReadStatus read(OfflineFrame& out, int, const OfflineStopCheck& stop, std::string& err) override {
        if ((stop && stop()) || !sleep_check(p_.read_delay_ms, stop)) return OfflineReadStatus::Cancelled;
        if (first_frame_) { out = std::move(*first_frame_); first_frame_.reset(); return OfflineReadStatus::Frame; }
        if (next_seq_ >= total_frames_) return OfflineReadStatus::Eof;
        const uint64_t seq = next_seq_++;
        if (p_.fail_at_seq != 0 && seq == p_.fail_at_seq) { err = "synthetic forced failure"; return OfflineReadStatus::Error; }
        return build_frame(seq, out, err) ? OfflineReadStatus::Frame : OfflineReadStatus::Error;
    }
    void close() override { first_frame_.reset(); }
    const char* decode_path() const override { return "synthetic"; }
    const char* pts_source() const override { return "synthetic_generated"; }
private:
    static bool sleep_check(int ms, const OfflineStopCheck& stop) {
        if (stop && stop()) return false;
        while (ms > 0) { std::this_thread::sleep_for(std::chrono::milliseconds(std::min(ms, 20))); ms -= 20; if (stop && stop()) return false; }
        return true;
    }
    bool build_frame(uint64_t seq, OfflineFrame& out, std::string& err) const {
        if (!synthetic_dims_ok(p_.w, p_.h, err)) return false;
        const size_t n = static_cast<size_t>(p_.w) * static_cast<size_t>(p_.h) * 3;
        auto px = std::make_shared<std::vector<uint8_t>>(n);
        for (size_t i = 0; i < n; ++i) (*px)[i] = static_cast<uint8_t>((seq * 31 + i) & 0xff);
        out = OfflineFrame{}; out.buf.seq = seq; out.buf.w = out.buf.full_w = out.orig_w = p_.w; out.buf.h = out.buf.full_h = out.orig_h = p_.h;
        out.buf.stride = out.buf.full_stride = p_.w * 3; out.buf.fmt = PixFmt::RGB888; out.buf.mem = Mem::Host;
        out.buf.host = out.buf.full_host = px->data(); out.buf.hold = std::move(px);
        out.media_pts_ns = static_cast<int64_t>((seq * 1000000000ULL) / static_cast<uint64_t>(p_.fps));
        out.presentation_index = seq; return true;
    }
    SyntheticParams p_; uint64_t total_frames_ = 0, next_seq_ = 0; std::optional<OfflineFrame> first_frame_;
};
}  // namespace
bool synthetic_offline_url_ok(const std::string& url, std::string& err) {
    if (url.rfind("synthetic://", 0) != 0) { err = "expected synthetic:// url"; return false; }
    auto q = parse_query(url); long n = -1;
    if (auto it = q.find("frames"); it == q.end() || !parse_strict_long(it->second, n) || n < 0) { err = "synthetic:// requires frames=N"; return false; }
    SyntheticParams p = SyntheticParams::from_url(url); return synthetic_dims_ok(p.w, p.h, err);
}
std::unique_ptr<OfflineSource> make_synthetic_offline_source(const OfflineSourceSpec& spec, std::string& err) {
    if (!synthetic_offline_url_ok(spec.url, err)) return nullptr;
    auto q = parse_query(spec.url); long n = 0; parse_strict_long(q["frames"], n);
    return std::make_unique<SyntheticOfflineSource>(SyntheticParams::from_url(spec.url), static_cast<uint64_t>(n));
}

}  // namespace vb
