// Hailo (Pi 5 + Hailo-8) inference backend (spec BASE-1 §M2.3).
//
// One BatchedHailoRunner per process (one VDevice, exclusive) backs every
// InferenceContext; caps.max_batch comes from the copied batch policy. Frames
// arrive as tightly packed RGB888 model canvas from hailo_source.cpp; the
// context copies them into the runner's pre-allocated batch slots (fall
// newSample did the same copy), zero-pads a partial batch, runs once, and
// hands the dequantised outputs to the §6.11 yolo_pose decoder as TensorView.
//
// Output layouts (Hailo Model Zoo yolov8s_pose, one set per stride): box
// [H*W][64] UINT8, score [H*W][1] UINT8, kpt [H*W][51] UINT16 — cell-major,
// features innermost (the HEF reports them as FCR/NHWC(20x20x64) etc.). The
// shared split decoder consumes planar [C][H][W] with box 4*reg_max=64, cls
// nc=1 and kpt 3*keypoints=51 (channel j*3: x, y, conf), so the dequantiser
// below transposes as it converts width.
//
// The cell-major order is not inferred from the vstream names: both shipped
// decoders for this HEF index it that way —
// fall platforms/rpi-hailo/src/hailo_pose_decoder.cpp:29-45 reads
// `cell*64 + q*16 + n` and `cell*51 + j*3`, and the Python reference
// evaluation/reports/rpi-hailo8-python-vs-cpp-20260926/round1/bench_b.py:53-65
// reshapes the same buffers as (-1, 64) and (-1, 51). Feeding the raw buffer
// as planar made the score plane look right (one feature is layout-invariant)
// while the box and keypoint planes decoded to garbage, which is what the
// M2.3 parity run measured.
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

#include "batch_policy.h"
#include "batched_hailo_runner.h"
#include "hailo_backend.h"
#include "hailo_source.h"
#include "model_sha256.h"

#include "vb/decoder.h"
#include "vb/json.h"
#include "vb/post.h"

namespace vb {
namespace {

double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

bool is_sha256_hex(const std::string& s) {
    if (s.size() != 64) return false;
    for (char c : s)
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') ||
              (c >= 'A' && c <= 'F')))
            return false;
    return true;
}

std::string lower_ascii(std::string s) {
    for (char& c : s)
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    return s;
}

bool read_model_file(const std::string& path, std::vector<uint8_t>& bytes,
                     std::string& err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err = "hailo backend: cannot open model: " + path;
        return false;
    }
    bytes.assign(std::istreambuf_iterator<char>(f),
                 std::istreambuf_iterator<char>());
    if (bytes.empty()) {
        err = "hailo backend: empty model file: " + path;
        return false;
    }
    return true;
}

// Dequantised scratch for one frame's 9 outputs, in TensorView-ready form.
struct FrameViews {
    std::vector<float> data;
    std::vector<TensorView> views;
};

void dequantize(const std::vector<RawTensor>& tensors, FrameViews& dst) {
    size_t total = 0;
    for (const auto& t : tensors)
        total += static_cast<size_t>(t.info.features) * t.info.height * t.info.width;
    dst.data.assign(total, 0.0f);
    dst.views.clear();
    dst.views.reserve(tensors.size());
    size_t off = 0;
    for (const auto& t : tensors) {
        const size_t feats = static_cast<size_t>(t.info.features);
        const size_t cells = static_cast<size_t>(t.info.height) * t.info.width;
        const size_t elems = feats * cells;
        float* out = dst.data.data() + off;
        const float scale = t.info.qp_scale;
        const float zpf = static_cast<float>(t.info.qp_zp);
        // cell-major -> planar: out[c][cell] = in[cell][c]. A one-feature head
        // (the score plane) is unchanged by the transpose.
        if (t.info.format_type == kHailoFormatUint16) {
            const auto* in = reinterpret_cast<const uint16_t*>(t.data);
            for (size_t cell = 0; cell < cells; ++cell)
                for (size_t c = 0; c < feats; ++c)
                    out[c * cells + cell] =
                        (static_cast<float>(in[cell * feats + c]) - zpf) * scale;
        } else {
            for (size_t cell = 0; cell < cells; ++cell)
                for (size_t c = 0; c < feats; ++c)
                    out[c * cells + cell] =
                        (static_cast<float>(t.data[cell * feats + c]) - zpf) * scale;
        }
        TensorView v;
        v.data = out;
        v.count = elems;
        v.dims = {t.info.features, t.info.height, t.info.width};
        dst.views.push_back(std::move(v));
        off += elems;
    }
}

class HailoContext : public InferenceContext {
public:
    HailoContext(BatchedHailoRunner* runner, Decoder* decoder, int model_w,
                 int model_h)
        : runner_(runner), decoder_(decoder), model_w_(model_w), model_h_(model_h) {}

    int infer(const FrameBuf* const* frames, size_t n, float score, float nms_th,
              DetectionResult* out, std::string& err) override {
        if (n == 0 || static_cast<int>(n) > runner_->batch_size()) {
            err = "hailo backend: batch size " + std::to_string(n) +
                  " outside 1.." + std::to_string(runner_->batch_size());
            return -1;
        }
        const size_t input_bytes = static_cast<size_t>(model_w_) * model_h_ * 3;
        const double t0 = now_ms();
        std::vector<BatchFrame> batch(n);
        for (size_t i = 0; i < n; ++i) {
            const FrameBuf& f = *frames[i];
            if (f.mem != Mem::Host || f.fmt != PixFmt::RGB888 || f.host == nullptr ||
                f.w != model_w_ || f.h != model_h_) {
                err = "hailo backend requires RGB888 host frames on the model "
                      "canvas (got mem=" +
                      std::to_string(static_cast<int>(f.mem)) + " fmt=" +
                      std::to_string(static_cast<int>(f.fmt)) + " " +
                      std::to_string(f.w) + "x" + std::to_string(f.h) + ")";
                return -1;
            }
            if (static_cast<size_t>(f.stride) != static_cast<size_t>(f.w) * 3) {
                err = "hailo backend requires tightly packed RGB rows";
                return -1;
            }
            if (f.letterboxed && (!std::isfinite(f.geom.scale) || !(f.geom.scale > 0.0f) ||
                                  f.geom.src_w <= 0 || f.geom.src_h <= 0 ||
                                  f.geom.model_w != model_w_ || f.geom.model_h != model_h_)) {
                err = "hailo backend: invalid letterbox geometry on frame";
                return -1;
            }
            batch[i].stream = static_cast<int>(i);
            batch[i].seq = f.seq;
            batch[i].rgb.assign(f.host, f.host + input_bytes);
        }
        const double t1 = now_ms();
        std::vector<std::vector<RawTensor>> tensors;
        if (runner_->infer(batch, n, tensors, err) != 0) return -1;
        const double t2 = now_ms();
        for (size_t i = 0; i < n; ++i) {
            DetectionResult& res = out[i];
            res.dets.clear();
            res.kpts.clear();
            dequantize(tensors[i], views_);
            if (decoder_) {
                if (!decoder_->decode(views_.views.data(), views_.views.size(),
                                      model_w_, model_h_, score, nms_th, res, err))
                    return -1;
            } else {
                // No decoder configured: the raw pose head is not a YOLOX
                // output; refusing beats emitting garbage.
                err = "hailo backend requires backend.decoder (yolo_pose)";
                return -1;
            }
            res.geom = frames[i]->letterboxed
                           ? frames[i]->geom
                           : LetterboxGeom::fit(model_w_, model_h_, model_w_, model_h_,
                                                Align::Center);
            res.preprocess_ms = static_cast<float>(t1 - t0);
            res.inference_ms = static_cast<float>(t2 - t1);
            res.postprocess_ms = static_cast<float>(now_ms() - t2);
        }
        return 0;
    }

private:
    BatchedHailoRunner* runner_;
    Decoder* decoder_;
    int model_w_, model_h_;
    FrameViews views_;  // per-context scratch (one context per worker thread)
};

struct HailoParsedCfg {
    std::string model_path, want_sha, dec = "yolo_pose", decoder_json = R"({"type":"yolo_pose","keypoints":17})";
    BatchConfig batch{BatchMode::Auto, 1}; int streams = 1, batch_wait_ms = 20, max_contexts = 1;
    hailo_source::RtspSettings rtsp{};
};
bool parse_hailo_config(const Json& j, HailoParsedCfg& out, std::string& err, bool check_dec = true) {
    if (!j.is_object()) { err = "hailo backend config must be object"; return false; }
    if (auto mp = j.find("model_path"); mp == j.end() || !mp->is_string() || mp->get<std::string>().empty()) { err = "hailo backend requires backend.model_path"; return false; }
    else out.model_path = mp->get<std::string>();
    if (auto sh = j.find("model_sha256"); sh != j.end() && !sh->is_null()) {
        if (!sh->is_string()) { err = "backend.model_sha256 must be string"; return false; }
        out.want_sha = sh->get<std::string>();
        if (!out.want_sha.empty() && !is_sha256_hex(out.want_sha)) { err = "backend.model_sha256 must be 64 hex characters"; return false; }
    }
    if (auto dj = j.find("decoder"); dj != j.end() && !dj->is_null()) {
        if (!dj->is_object()) { err = "backend.decoder must be object"; return false; }
        if (!dj->empty()) {
            if (auto t = dj->find("type"); t != dj->end()) { if (!t->is_string()) { err = "backend.decoder.type must be string"; return false; } out.dec = t->get<std::string>(); }
            out.decoder_json = dj->dump(); if (check_dec && !make_decoder(out.decoder_json, err)) return false;
        }
    }
    auto i_in = [](const Json& v, int64_t lo, int64_t hi, int& o) {
        if (!v.is_number_integer()) return false;
        if (v.is_number_unsigned()) { uint64_t u = v.get<uint64_t>(); if (u > static_cast<uint64_t>(hi)) return false; o = static_cast<int>(u); return o >= lo; }
        int64_t s = v.get<int64_t>(); if (s < lo || s > hi) return false; o = static_cast<int>(s); return true;
    };
    if (auto bj = j.find("batch"); bj != j.end() && !bj->is_null()) {
        if (!bj->is_object()) { err = "backend.batch must be object"; return false; }
        if (auto mj = bj->find("mode"); mj != bj->end() && !mj->is_null()) {
            if (!mj->is_string()) { err = "backend.batch.mode must be string"; return false; }
            try { out.batch = parseBatchMode(mj->get<std::string>()); } catch (const std::exception& e) { err = std::string("backend.batch.mode: ") + e.what(); return false; }
        }
        if (auto sj = bj->find("streams"); sj != bj->end() && !sj->is_null() && !i_in(*sj, 1, 64, out.streams)) { err = "backend.batch.streams must be in 1..64"; return false; }
        if (auto wj = bj->find("wait_ms"); wj != bj->end() && !wj->is_null() && !i_in(*wj, 0, 1000, out.batch_wait_ms)) { err = "backend.batch.wait_ms must be in 0..1000"; return false; }
    }
    if (auto rj = j.find("rtsp"); rj != j.end() && !rj->is_null()) {
        if (!rj->is_object()) { err = "backend.rtsp must be object"; return false; }
        if (auto lj = rj->find("latency_ms"); lj != rj->end() && !lj->is_null() && !i_in(*lj, 0, INT_MAX, out.rtsp.latency_ms)) { err = "backend.rtsp.latency_ms must be >= 0"; return false; }
        if (auto drj = rj->find("drop_on_latency"); drj != rj->end() && !drj->is_null()) {
            if (!drj->is_boolean()) { err = "backend.rtsp.drop_on_latency must be boolean"; return false; }
            out.rtsp.drop_on_latency = drj->get<bool>();
        }
        if (auto cj = rj->find("codec"); cj != rj->end() && !cj->is_null()) {
            if (!cj->is_string()) { err = "backend.rtsp.codec must be string"; return false; }
            out.rtsp.codec = cj->get<std::string>();
        }
    }
    try { out.rtsp.validate(); } catch (const std::exception& e) { err = std::string("backend.rtsp: ") + e.what(); return false; }
    if (auto mc = j.find("max_contexts"); mc != j.end() && !mc->is_null() && !i_in(*mc, 1, 64, out.max_contexts)) { err = "backend.max_contexts must be in 1..64"; return false; }
    return true;
}

class HailoBackend : public Backend {
public:
    explicit HailoBackend(const std::string& json, std::string& err) {
        Json j;
        try {
            j = json.empty() ? Json::object() : json_parse(json);
        } catch (const std::exception& e) {
            err = std::string("hailo backend json: ") + e.what();
            return;
        }
        HailoParsedCfg pc;
        if (!parse_hailo_config(j, pc, err, false)) return;
        model_path_ = pc.model_path;
        const std::string& want_sha = pc.want_sha;
        decoder_ = make_decoder(pc.decoder_json, err);
        if (!decoder_) return;
        const BatchConfig batch = pc.batch;
        const int streams = pc.streams;
        batch_wait_ms_ = pc.batch_wait_ms;
        rtsp_ = pc.rtsp;
        const int max_contexts = pc.max_contexts;

        // Model digest before the session: a mismatch must refuse without
        // touching the device.
        std::vector<uint8_t> bytes;
        if (read_model_file(model_path_, bytes, err)) {
            sha256_ = hailo_detail::sha256_hex(bytes);
            if (!want_sha.empty() && lower_ascii(want_sha) != sha256_) {
                err = "model sha256 mismatch: expected " + lower_ascii(want_sha) +
                      ", got " + sha256_;
                return;
            }
        } else if (!want_sha.empty()) {
            return;  // read_model_file already set err
        } else {
            err.clear();  // stub builds may name a path that is not a file
        }

        // Hailo session (exclusive VDevice): created here, shared by contexts.
        try {
            HefContextInfo info = BatchedHailoRunner::inspectHef(model_path_);
            BatchDecision decision = chooseBatch(batch, info.network_groups,
                                                 info.multi_context, streams);
            batch_size_ = decision.batch_size;
            batcher_ = std::make_unique<FrameBatcher>(1, batch_size_, batch_wait_ms_, 2);
            // The worker path stays available (start/stop); the backend uses
            // the synchronous infer() entry, so the batcher is never fed.
            runner_ = std::make_unique<BatchedHailoRunner>(
                model_path_, batch_size_, *batcher_, HailoResultHandler(),
                [](const std::string& e) {
                    std::fprintf(stderr, "hailo runner: %s\n", e.c_str());
                });
            model_w_ = 640;
            model_h_ = 640;  // the runner validates RGB UINT8 640x640 input
            std::fprintf(stderr,
                         "hailo backend: hef=%s groups=%d multi_context=%d "
                         "batch=%d streams=%d rtsp_codec=%s\n",
                         model_path_.c_str(), info.network_groups,
                         info.multi_context ? 1 : 0, batch_size_, streams,
                         rtsp_.codec.c_str());
        } catch (const std::exception& e) {
            err = std::string("hailo backend: ") + e.what();
            return;
        }

        max_contexts_ = max_contexts;
        ok_ = true;
    }

    bool ok() const { return ok_; }

    const char* name() const override { return "hailo"; }

    Caps caps() const override {
        Caps c;
        c.max_contexts = max_contexts_;
        c.max_batch = batch_size_;
        c.keypoints = decoder_ ? decoder_->keypoints() : 0;
        c.exclusive_device = true;
#ifdef VB_WITH_GST
        c.file_source = true;
#else
        c.file_source = false;
#endif
        return c;
    }

    std::pair<int, int> model_hw() const override { return {model_w_, model_h_}; }
    std::string model_sha256() const override { return sha256_; }

    std::unique_ptr<FrameSource> create_source(const StreamSpec& s,
                                               std::string& err) override {
#ifdef VB_WITH_GST
        return make_hailo_source(s, rtsp_, err);
#else
        (void)s;
        err = "hailo backend requires VB_WITH_GST=ON for frame sources";
        return nullptr;
#endif
    }

    std::unique_ptr<InferenceContext> create_context(int index,
                                                     std::string& err) override {
        if (index < 0 || index >= max_contexts_) {
            err = "hailo backend: context index " + std::to_string(index) +
                  " outside 0.." + std::to_string(max_contexts_ - 1);
            return nullptr;
        }
        // One exclusive runner serves every context; contexts are thin decode
        // adapters (the HEF batch was configured once, on the runner).
        return std::make_unique<HailoContext>(runner_.get(), decoder_.get(),
                                              model_w_, model_h_);
    }

private:
    std::string model_path_, sha256_;
    hailo_source::RtspSettings rtsp_{};
    std::unique_ptr<Decoder> decoder_;
    std::unique_ptr<FrameBatcher> batcher_;
    std::unique_ptr<BatchedHailoRunner> runner_;
    int batch_size_ = 1, batch_wait_ms_ = 20;
    int model_w_ = 0, model_h_ = 0, max_contexts_ = 1;
    bool ok_ = false;
};

}  // namespace

std::unique_ptr<Backend> make_hailo_backend(const std::string& backend_json,
                                            std::string& err) {
    err.clear();
    auto b = std::make_unique<HailoBackend>(backend_json, err);
    if (!err.empty() || !b->ok()) return nullptr;
    return b;
}

bool hailo_effective_preprocess(const std::string& backend_json,
                                EffectivePreprocess& out, std::string& err) {
    try {
        HailoParsedCfg pc;
        const Json j = backend_json.empty() ? Json::object() : json_parse(backend_json);
        if (!parse_hailo_config(j, pc, err, true)) return false;
        out = EffectivePreprocess{};
        out.color_order = "rgb";
        out.divide_tag = "in_hef_model_unknown";
        out.align = "center";
        out.pad_value = 114;
        out.decoder_type = pc.dec;
        return true;
    } catch (const std::exception& e) {
        err = std::string("hailo backend json: ") + e.what();
        return false;
    }
}

}  // namespace vb
