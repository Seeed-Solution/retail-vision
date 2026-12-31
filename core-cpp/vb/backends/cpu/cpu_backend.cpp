// CPU inference backend (spec BASE-1 §8 M1.9).
//
// ONNX Runtime C API (1.20.1). No accelerator: letterbox, colour conversion
// and scaling are plain C++ loops; the YOLOX head decode + NMS are the
// shared src/post implementations. One OrtSession per backend; ORT sessions
// are safe for concurrent Run() calls, so every InferenceContext shares it.
#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <limits>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <thread>

#include <onnxruntime_c_api.h>

#include "cpu_backend.h"
#include "dev_tensor.h"
#include "sha256.h"
#include "sources/gst_source.h"
#include "sources/offline_source.h"
#include "sources/synthetic.h"
#include "vb/decoder.h"
#include "vb/json.h"
#include "vb/letterbox.h"
#include "vb/post.h"

namespace vb {
namespace {

double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

const OrtApi* ort() {
    static const OrtApi* api = OrtGetApiBase()->GetApi(ORT_API_VERSION);
    return api;
}

// Every ORT C API call that returns OrtStatus* is ORT_MUST_USE_RESULT: a
// non-null status must be inspected and released or ORT leaks it. Centralize
// that here so no call site can silently discard an error.
bool ort_check(OrtStatus* st, const char* what, std::string& err) {
    if (st == nullptr) return true;
    const char* msg = ort()->GetErrorMessage(st);
    err = std::string("ort: ") + what + ": " + (msg ? msg : "?");
    ort()->ReleaseStatus(st);
    return false;
}

OrtEnv* ort_env(std::string& err) {
    static OrtEnv* env = nullptr;
    static std::string init_err;
    static std::once_flag once;
    std::call_once(once, [] {
        std::string e;
        if (!ort_check(ort()->CreateEnv(ORT_LOGGING_LEVEL_WARNING, "vb-cpu", &env), "CreateEnv", e)) {
            init_err = e;
            env = nullptr;
        }
    });
    if (!env && err.empty()) err = init_err.empty() ? "ort: CreateEnv failed" : init_err;
    return env;
}

// Reads the whole model into memory once, refusing anything larger than
// kCpuMaxModelBytes. The same buffer is hashed and handed to ORT, so a file
// swapped between the two steps cannot be verified against the loaded bytes.
bool read_model_file(const std::string& path, std::vector<uint8_t>& bytes,
                     std::string& err) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        err = "cannot open model: " + path;
        return false;
    }
    const long end = std::fseek(f, 0, SEEK_END) == 0 ? std::ftell(f) : -1;
    if (end >= 0 && static_cast<unsigned long long>(end) > kCpuMaxModelBytes) {
        std::fclose(f);
        err = "model file too large: " + path + " (" + std::to_string(end) +
              " bytes > " + std::to_string(kCpuMaxModelBytes) + ")";
        return false;
    }
    if (end >= 0) std::fseek(f, 0, SEEK_SET);
    char buf[65536];
    size_t r;
    while ((r = std::fread(buf, 1, sizeof buf, f)) > 0) {
        if (bytes.size() + r > kCpuMaxModelBytes) {
            std::fclose(f);
            bytes.clear();
            err = "model file too large: " + path;
            return false;
        }
        bytes.insert(bytes.end(), buf, buf + r);
    }
    std::fclose(f);
    if (bytes.empty()) {
        err = "empty model file: " + path;
        return false;
    }
    return true;
}

bool is_sha256_hex(const std::string& s) {
    if (s.size() != 64) return false;
    for (char c : s)
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F')))
            return false;
    return true;
}

std::string lower_ascii(std::string s) {
    for (char& c : s)
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    return s;
}

int python_round_to_int(float v) {
    const float f = std::floor(v);
    const float r = v - f;
    if (r > 0.5f) return static_cast<int>(f) + 1;
    if (r < 0.5f) return static_cast<int>(f);
    return (static_cast<int>(f) % 2 == 0) ? static_cast<int>(f)
                                           : static_cast<int>(f) + 1;
}

// ---- Letterbox + source/model colour-order conversion (plain loops) ----
void preprocess(const FrameBuf& f, const LetterboxGeom& g,
                const InputSpec& in, std::vector<float>& nchw) {
    const int mw = g.model_w, mh = g.model_h;
    const int iw0 = static_cast<int>(g.pad_x);
    const int ih0 = static_cast<int>(g.pad_y);
    // letterbox_fit uses Python's round() and integer floor division for the
    // centered pad. Use the same rounded resized rectangle when deciding
    // whether a model pixel is padding; clamping first would turn padding
    // into a copy of the nearest source edge.
    const int iw = python_round_to_int(static_cast<float>(f.w) * g.scale);
    const int ih = python_round_to_int(static_cast<float>(f.h) * g.scale);
    const float pad = 114.0f / in.divide;
    nchw.assign(static_cast<size_t>(mw) * mh * 3, pad);
    float* plane_r = nchw.data();
    float* plane_g = plane_r + static_cast<size_t>(mw) * mh;
    float* plane_b = plane_g + static_cast<size_t>(mw) * mh;
    const int sw = f.w, sh = f.h, stride = f.stride;
    const uint8_t* src = f.host;
    for (int y = 0; y < mh; ++y) {
        if (y < ih0 || y >= ih0 + ih) continue;
        float sy = (y - ih0 + 0.5f) / g.scale - 0.5f;
        int y0 = static_cast<int>(std::floor(sy));
        float fy = sy - y0;
        if (y0 < 0) { y0 = 0; fy = 0; }
        if (y0 > sh - 1) { y0 = sh - 1; fy = 0; }
        int y1 = std::min(y0 + 1, sh - 1);
        for (int x = 0; x < mw; ++x) {
            if (x < iw0 || x >= iw0 + iw) continue;
            float sx = (x - iw0 + 0.5f) / g.scale - 0.5f;
            int x0 = static_cast<int>(std::floor(sx));
            float fx = sx - x0;
            if (x0 < 0) { x0 = 0; fx = 0; }
            if (x0 > sw - 1) { x0 = sw - 1; fx = 0; }
            int x1 = std::min(x0 + 1, sw - 1);
            const uint8_t* p00 = src + static_cast<size_t>(y0) * stride + x0 * 3;
            const uint8_t* p01 = src + static_cast<size_t>(y0) * stride + x1 * 3;
            const uint8_t* p10 = src + static_cast<size_t>(y1) * stride + x0 * 3;
            const uint8_t* p11 = src + static_cast<size_t>(y1) * stride + x1 * 3;
            float ch[3];
            for (int semantic = 0; semantic < 3; ++semantic) {
                // Convert the source memory order to semantic R/G/B first;
                // only then arrange the three planes for the model order.
                const int c = f.fmt == PixFmt::RGB888 ? semantic : 2 - semantic;
                float v = (p00[c] * (1 - fx) + p01[c] * fx) * (1 - fy) +
                          (p10[c] * (1 - fx) + p11[c] * fx) * fy;
                ch[semantic] = v / in.divide;
            }
            if (in.color_order == ColorOrder::BGR) std::swap(ch[0], ch[2]);
            size_t off = static_cast<size_t>(y) * mw + x;
            plane_r[off] = ch[0];
            plane_g[off] = ch[1];
            plane_b[off] = ch[2];
        }
    }
}

struct CpuParsedCfg { InputSpec in; std::string dec = "yolox", model_path, want_sha; int intra_threads = 2; };
bool parse_cpu_config(const Json& j, CpuParsedCfg& out, std::string& err, bool check_dec = true) {
    try {
        if (!j.is_object()) { err = "cpu backend json must be object"; return false; }
        auto mp = j.find("model_path");
        if (mp == j.end() || !mp->is_string() || mp->get<std::string>().empty()) { err = "cpu backend requires backend.model_path"; return false; }
        out.model_path = mp->get<std::string>();
        if (auto it = j.find("intra_threads"); it != j.end()) {
            int t = 0; bool ok = it->is_number_integer() && (it->is_number_unsigned() ? (it->get<uint64_t>() <= static_cast<uint64_t>(INT_MAX) && ((t = static_cast<int>(it->get<uint64_t>())), true)) : (it->get<int64_t>() >= INT_MIN && it->get<int64_t>() <= INT_MAX && ((t = static_cast<int>(it->get<int64_t>())), true)));
            if (!ok) { err = "backend.intra_threads must be integer"; return false; }
            out.intra_threads = std::max(1, t);
        }
        if (auto sh = j.find("model_sha256"); sh != j.end()) {
            if (!sh->is_string()) { err = "backend.model_sha256 must be string"; return false; }
            out.want_sha = sh->get<std::string>();
            if (!out.want_sha.empty() && !is_sha256_hex(out.want_sha)) { err = "backend.model_sha256 must be 64 hex characters"; return false; }
        }
        if (auto dj = j.find("decoder"); dj != j.end() && !dj->is_null()) {
            if (dj->is_object()) {
                if (auto t = dj->find("type"); t != dj->end()) { if (!t->is_string()) { err = "backend.decoder.type must be string"; return false; } out.dec = t->get<std::string>(); }
                if (check_dec && !make_decoder(dj->dump(), err)) return false;
            } else if (dj->is_string()) { out.dec = dj->get<std::string>(); if (out.dec != "yolox") { err = "cpu backend: unsupported decoder '" + out.dec + "'"; return false; } }
            else { err = "backend.decoder must be object or string"; return false; }
        }
        out.in = InputSpec::default_for_decoder(out.dec);
        if (auto aj = j.find("align"); aj != j.end() && !aj->is_null()) {
            if (!aj->is_string()) { err = "backend.align must be center or top_left"; return false; }
            try { out.in.align = align_from_string(aj->get<std::string>()); } catch (const std::invalid_argument&) { err = "backend.align must be center or top_left"; return false; }
        }
        if (auto ij = j.find("input"); ij != j.end() && !ij->is_null()) {
            if (!ij->is_object()) { err = "backend.input must be object"; return false; }
            if (auto cj = ij->find("color_order"); cj != ij->end() && !cj->is_null()) {
                if (!cj->is_string()) { err = "backend.input.color_order must be bgr or rgb"; return false; }
                const std::string co = cj->get<std::string>();
                if (co == "bgr") out.in.color_order = ColorOrder::BGR; else if (co == "rgb") out.in.color_order = ColorOrder::RGB;
                else { err = "backend.input.color_order must be bgr or rgb"; return false; }
            }
            if (auto dvj = ij->find("divide"); dvj != ij->end() && !dvj->is_null()) {
                if (!dvj->is_number()) { err = "backend.input.divide must be number"; return false; }
                const double dv = dvj->get<double>(); const float fv = static_cast<float>(dv);
                const double max_px = (fv > 0.0f) ? (255.0 / static_cast<double>(fv)) : -1.0;
                if (!std::isfinite(dv) || !std::isfinite(fv) || !(fv > 0.0f) || !std::isfinite(max_px) || max_px > static_cast<double>(std::numeric_limits<float>::max())) { err = "backend.input.divide must be finite positive float32"; return false; }
                out.in.divide = fv;
            }
        }
        return true;
    } catch (const std::exception& e) { err = e.what(); return false; }
}

class CpuBackend;

class CpuContext : public InferenceContext, public RawTensorSource {
public:
    CpuContext(class CpuBackend* b) : b_(b) {}

    int infer(const FrameBuf* const* frames, size_t n, float score, float nms_th,
              DetectionResult* out, std::string& err) override;

    // §6.12 dev mode: raw outputs of the most recent infer(), only populated
    // when backend.decoder.type == "raw". Defined after CpuBackend.
    bool last_raw_tensors(std::vector<DevTensor>& out) override;

private:
    class CpuBackend* b_;
    std::vector<DevTensor> raw_;  // this context's copy, taken under run_mu_
};

class CpuBackend : public Backend {
public:
    explicit CpuBackend(const std::string& json, std::string& err) {
        Json j;
        try {
            j = json.empty() ? Json::object() : json_parse(json);
        } catch (const std::exception& e) {
            err = std::string("cpu backend json: ") + e.what();
            return;
        }
        if (!j.contains("model_path")) {
            err = "cpu backend requires backend.model_path";
            return;
        }
        CpuParsedCfg pc;
        if (!parse_cpu_config(j, pc, err, false)) return;
        auto dj = j.find("decoder");
        if (dj != j.end() && dj->is_object()) {
            // §6.11 M1.15: backend.decoder object selects the shared decoder.
            decoder_ = make_decoder(dj->dump(), err);
            if (!decoder_) return;
            decoder_is_raw_ = dj->value("type", std::string()) == "raw";  // §6.12
        }
        input_ = pc.in; model_path_ = pc.model_path; int threads = pc.intra_threads;
        const std::string want_sha = pc.want_sha;
        if (!want_sha.empty() && !is_sha256_hex(want_sha)) {
            err = "backend.model_sha256 must be 64 hex characters";
            return;
        }

        std::vector<uint8_t> bytes;
        if (!read_model_file(model_path_, bytes, err)) return;
        sha256_ = sha256_hex(bytes);
        if (!want_sha.empty() && lower_ascii(want_sha) != sha256_) {
            err = "model sha256 mismatch: expected " + lower_ascii(want_sha) +
                  ", got " + sha256_;
            return;
        }
        // Keep the verified bytes alive for the session's lifetime: ORT loads
        // from this exact buffer instead of re-reading the path.
        model_bytes_ = std::move(bytes);

        OrtSessionOptions* so = nullptr;
        if (!ort_check(ort()->CreateSessionOptions(&so), "CreateSessionOptions", err)) return;
        if (!ort_check(ort()->SetIntraOpNumThreads(so, std::max(1, threads)),
                       "SetIntraOpNumThreads", err)) {
            ort()->ReleaseSessionOptions(so);
            return;
        }
        if (!ort_check(ort()->SetSessionGraphOptimizationLevel(so, ORT_ENABLE_ALL),
                       "SetSessionGraphOptimizationLevel", err)) {
            ort()->ReleaseSessionOptions(so);
            return;
        }
        OrtEnv* env = ort_env(err);
        if (!env) {
            ort()->ReleaseSessionOptions(so);
            return;
        }
        bool loaded = ort_check(
            ort()->CreateSessionFromArray(env, model_bytes_.data(), model_bytes_.size(),
                                          so, &session_),
            "load model", err);
        ort()->ReleaseSessionOptions(so);
        if (!loaded) {
            session_ = nullptr;
            return;
        }

        size_t n_in = 0, n_out = 0;
        if (!ort_check(ort()->SessionGetInputCount(session_, &n_in), "SessionGetInputCount", err))
            return;
        if (!ort_check(ort()->SessionGetOutputCount(session_, &n_out), "SessionGetOutputCount", err))
            return;
        if (n_in != 1 || n_out < 1 || (!decoder_ && n_out != 1)) {
            err = "cpu backend expects a single-input model with one output "
                  "(multi-output only with backend.decoder)";
            return;
        }
        OrtAllocator* alloc = nullptr;
        if (!ort_check(ort()->GetAllocatorWithDefaultOptions(&alloc),
                       "GetAllocatorWithDefaultOptions", err))
            return;
        char* iname = nullptr;
        if (!ort_check(ort()->SessionGetInputName(session_, 0, alloc, &iname),
                       "SessionGetInputName", err))
            return;
        input_name_ = iname ? iname : "";
        if (iname && !ort_check(ort()->AllocatorFree(alloc, iname), "AllocatorFree(input name)", err))
            return;
        char* oname = nullptr;
        if (!ort_check(ort()->SessionGetOutputName(session_, 0, alloc, &oname),
                       "SessionGetOutputName", err))
            return;
        output_name_ = oname ? oname : "";
        if (oname && !ort_check(ort()->AllocatorFree(alloc, oname), "AllocatorFree(output name)", err))
            return;
        if (decoder_) {  // all output names, §6.11 multi-output decoders
            for (size_t oi = 0; oi < n_out; ++oi) {
                char* nm = nullptr;
                if (!ort_check(ort()->SessionGetOutputName(session_, oi, alloc, &nm),
                               "SessionGetOutputName", err))
                    return;
                out_names_.push_back(nm ? nm : "");
                if (nm &&
                    !ort_check(ort()->AllocatorFree(alloc, nm), "AllocatorFree", err))
                    return;
            }
        }
        // Input shape [1, 3, H, W].
        OrtTypeInfo* ti = nullptr;
        if (!ort_check(ort()->SessionGetInputTypeInfo(session_, 0, &ti),
                       "SessionGetInputTypeInfo", err))
            return;
        const OrtTensorTypeAndShapeInfo* shape = nullptr;
        if (!ort_check(ort()->CastTypeInfoToTensorInfo(ti, &shape), "CastTypeInfoToTensorInfo", err)) {
            ort()->ReleaseTypeInfo(ti);
            return;
        }
        size_t ndim = 0;
        if (!ort_check(ort()->GetDimensionsCount(shape, &ndim), "GetDimensionsCount", err)) {
            ort()->ReleaseTypeInfo(ti);
            return;
        }
        std::vector<int64_t> dims(ndim);
        bool dims_ok = ort_check(ort()->GetDimensions(shape, dims.data(), ndim), "GetDimensions", err);
        ort()->ReleaseTypeInfo(ti);
        if (!dims_ok) return;
        if (ndim != 4 || dims[1] != 3) {
            err = "cpu backend expects an NCHW RGB input";
            return;
        }
        // Validate in int64 before narrowing: H/W drive the preprocess float
        // buffer (3 * H * W * 4 bytes), so they are bounded, not just positive.
        const int64_t mh = dims[2], mw = dims[3];
        if (mh <= 0 || mw <= 0) {
            err = "model input must have static H/W";
            return;
        }
        if (mh > kCpuMaxModelDim || mw > kCpuMaxModelDim) {
            err = "model input too large: " + std::to_string(mw) + "x" +
                  std::to_string(mh) + " (max " + std::to_string(kCpuMaxModelDim) +
                  " per side)";
            return;
        }
        const int64_t input_bytes = 3 * mh * mw * 4;  // bounded by the check above
        if (input_bytes > kCpuMaxInputBytes) {
            err = "model input tensor too large: " + std::to_string(input_bytes) +
                  " bytes";
            return;
        }
        model_h_ = static_cast<int>(mh);
        model_w_ = static_cast<int>(mw);
        ok_ = true;
    }

    ~CpuBackend() override {
        if (session_) ort()->ReleaseSession(session_);
    }

    bool ok() const { return ok_; }

    // Runs one frame through the session; returns false with err on failure.
    bool run(const FrameBuf& f, float score, float nms_th, DetectionResult& out,
             std::string& err) {
        double t0 = now_ms();
        if (f.mem != Mem::Host || !f.host ||
            (f.fmt != PixFmt::RGB888 && f.fmt != PixFmt::BGR888)) {
            err = "cpu backend requires host RGB888/BGR888 frames";
            return false;
        }
        if (f.w <= 0 || f.h <= 0 || f.stride <= 0 ||
            static_cast<size_t>(f.stride) < static_cast<size_t>(f.w) * 3) {
            err = "cpu backend frame dimensions/stride invalid";
            return false;
        }
        out.geom = LetterboxGeom::fit(f.w, f.h, model_w_, model_h_, input_.align);
        std::vector<float> nchw;
        preprocess(f, out.geom, input_, nchw);
        double t1 = now_ms();

        const int64_t in_shape[4] = {1, 3, model_h_, model_w_};
        OrtMemoryInfo* meminfo = nullptr;
        if (!ort_check(ort()->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &meminfo),
                       "CreateCpuMemoryInfo", err))
            return false;
        OrtValue* in = nullptr;
        bool in_ok = ort_check(
            ort()->CreateTensorWithDataAsOrtValue(meminfo, nchw.data(), nchw.size() * sizeof(float),
                                                  in_shape, 4, ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                                                  &in),
            "CreateTensorWithDataAsOrtValue", err);
        ort()->ReleaseMemoryInfo(meminfo);
        if (!in_ok || !in) {
            if (in_ok) err = "ort: input tensor creation returned null";
            return false;
        }
        const char* in_names[1] = {input_name_.c_str()};
        // Decoder path: the complete output list, exactly once. Prepending
        // output_name_ here duplicated output 0, which made every decoder run
        // fetch the first tensor twice (and pushed a single ~9 MiB output over
        // the 16 MiB VBT1 cap as soon as it was copied twice).
        std::vector<const char*> onames;
        if (decoder_) {
            for (const auto& nm : out_names_) onames.push_back(nm.c_str());
        } else {
            onames.push_back(output_name_.c_str());
        }
        std::vector<OrtValue*> outs(onames.size(), nullptr);
        bool run_ok = ort_check(
            ort()->Run(session_, nullptr, in_names, &in, 1, onames.data(), onames.size(),
                       outs.data()),
            "Run", err);
        ort()->ReleaseValue(in);
        if (!run_ok) return false;
        double t2 = now_ms();

        auto tensor_shape = [&](OrtValue* v, std::vector<int64_t>& dims,
                                ONNXTensorElementDataType& elem_type) -> bool {
            OrtTypeInfo* ti = nullptr;
            if (!ort_check(ort()->GetTypeInfo(v, &ti), "GetTypeInfo", err)) return false;
            const OrtTensorTypeAndShapeInfo* shape = nullptr;
            if (!ort_check(ort()->CastTypeInfoToTensorInfo(ti, &shape),
                           "CastTypeInfoToTensorInfo", err)) {
                ort()->ReleaseTypeInfo(ti);
                return false;
            }
            size_t ndim = 0;
            if (!ort_check(ort()->GetDimensionsCount(shape, &ndim), "GetDimensionsCount", err)) {
                ort()->ReleaseTypeInfo(ti);
                return false;
            }
            dims.resize(ndim);
            bool ok = ort_check(ort()->GetDimensions(shape, dims.data(), ndim), "GetDimensions", err);
            if (ok)
                ok = ort_check(ort()->GetTensorElementType(shape, &elem_type),
                               "GetTensorElementType", err);
            ort()->ReleaseTypeInfo(ti);
            return ok;
        };

        if (decoder_) {
            // §6.11 M1.15: shared decoder over all outputs (batch assumed 1).
            std::vector<TensorView> views(outs.size());
            std::vector<ONNXTensorElementDataType> elem_types(outs.size(),
                                                              ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT);
            for (size_t oi = 0; oi < outs.size(); ++oi) {
                std::vector<int64_t> dims;
                if (!tensor_shape(outs[oi], dims, elem_types[oi])) {
                    for (OrtValue* v : outs) ort()->ReleaseValue(v);
                    return false;
                }
                float* data = nullptr;
                if (!ort_check(
                        ort()->GetTensorMutableData(outs[oi], reinterpret_cast<void**>(&data)),
                        "GetTensorMutableData", err)) {
                    for (OrtValue* v : outs) ort()->ReleaseValue(v);
                    return false;
                }
                size_t elem = 1;
                for (int64_t d : dims) elem *= static_cast<size_t>(d);
                views[oi].data = data;
                views[oi].count = elem;
                if (!dims.empty() && dims[0] == 1) dims.erase(dims.begin());  // drop batch
                views[oi].dims = std::move(dims);
                views[oi].name = onames[oi];
            }
            if (decoder_is_raw_) {
                // §6.12 dev mode: copy the raw outputs for VBT1 passthrough.
                std::vector<DevTensor> cap;
                for (size_t oi = 0; oi < views.size(); ++oi) {
                    const TensorView& v = views[oi];
                    if (v.dims.size() > 4) continue;  // VBT1 carries up to 4 dims
                    uint8_t dtype = 0;
                    size_t elem_bytes = 0;
                    // A raw model output is not necessarily float32: refuse
                    // (loudly) rather than copy it at an assumed width.
                    if (!cpu_vbt1_dtype(static_cast<int32_t>(elem_types[oi]), dtype,
                                        elem_bytes, err)) {
                        for (OrtValue* ov : outs) ort()->ReleaseValue(ov);
                        return false;
                    }
                    DevTensor t;
                    t.dtype = dtype;
                    t.name = v.name;
                    for (int64_t d : v.dims) t.dims.push_back(static_cast<int32_t>(d));
                    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(v.data);
                    t.data.assign(bytes, bytes + v.count * elem_bytes);
                    cap.push_back(std::move(t));
                }
                std::lock_guard<std::mutex> lk(raw_mu_);
                last_raw_ = std::move(cap);
            }
            out.dets.clear();
            out.kpts.clear();
            bool ok = decoder_->decode(views.data(), views.size(), model_w_, model_h_,
                                       score, nms_th, out, err);
            for (OrtValue* v : outs) ort()->ReleaseValue(v);
            if (!ok) return false;
            double t3 = now_ms();
            out.preprocess_ms = static_cast<float>(t1 - t0);
            out.inference_ms = static_cast<float>(t2 - t1);
            out.postprocess_ms = static_cast<float>(t3 - t2);
            return true;
        }

        // Output assumed [1, A, 5 + n_cls] (batch 1). It is read as floats, so
        // a quantised output is refused instead of reinterpreted at the wrong
        // element width (same root cause as the raw-passthrough copy above).
        std::vector<int64_t> dims;
        ONNXTensorElementDataType elem_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
        if (!tensor_shape(outs[0], dims, elem_type)) {
            ort()->ReleaseValue(outs[0]);
            return false;
        }
        if (elem_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
            err = "cpu backend: output element type " +
                  std::to_string(static_cast<int32_t>(elem_type)) +
                  " is not float32 (quantised models need backend.decoder)";
            ort()->ReleaseValue(outs[0]);
            return false;
        }
        const size_t ndim = dims.size();
        size_t elem = 1;
        for (int64_t d : dims) elem *= static_cast<size_t>(d);
        float* data = nullptr;
        if (!ort_check(ort()->GetTensorMutableData(outs[0], reinterpret_cast<void**>(&data)),
                       "GetTensorMutableData", err)) {
            ort()->ReleaseValue(outs[0]);
            return false;
        }
        int anchors = 0, n_cls = 0;
        if (ndim == 3 && dims[0] == 1) {
            // YOLOX head: [1, A, 5+C] (standard export) or [1, 5+C, A]
            // (transposed). Channels dim is the one <= 200 (COCO-80+5 fits;
            // anchor counts are in the thousands).
            if (dims[2] >= 6 && dims[2] <= 200) {  // [1, A, 5+C]
                anchors = static_cast<int>(dims[1]);
                n_cls = static_cast<int>(dims[2] - 5);
            } else if (dims[1] >= 6 && dims[1] <= 200) {  // [1, 5+C, A]
                anchors = static_cast<int>(dims[2]);
                n_cls = static_cast<int>(dims[1] - 5);
                transposed_ = true;
            }
        }
        if (!data || anchors <= 0 || n_cls <= 0 ||
            elem < static_cast<size_t>(anchors) * (n_cls + 5)) {
            ort()->ReleaseValue(outs[0]);
            err = "cpu backend: unexpected output shape";
            return false;
        }
        out.dets.clear();
        out.kpts.clear();
        if (transposed_) {
            // Materialize [A, 5+C] rows from [5+C, A].
            tmp_.resize(static_cast<size_t>(anchors) * (n_cls + 5));
            const size_t row = static_cast<size_t>(n_cls) + 5;
            for (int i = 0; i < anchors; ++i)
                for (size_t c = 0; c < row; ++c)
                    tmp_[i * row + c] = data[c * anchors + i];
            yolox_decode(tmp_.data(), anchors, n_cls, model_w_, model_h_, score, out.dets);
        } else {
            yolox_decode(data, anchors, n_cls, model_w_, model_h_, score, out.dets);
        }
        ort()->ReleaseValue(outs[0]);
        nms(out.dets, out.kpts, nms_th, true);
        double t3 = now_ms();
        out.preprocess_ms = static_cast<float>(t1 - t0);
        out.inference_ms = static_cast<float>(t2 - t1);
        out.postprocess_ms = static_cast<float>(t3 - t2);
        return true;
    }

    const char* name() const override { return "cpu"; }
    Caps caps() const override {
        Caps c;
        unsigned n = std::thread::hardware_concurrency();
        c.max_contexts = static_cast<int>(std::min<unsigned>(n ? n : 4, 8));
        c.max_batch = 1;
        c.keypoints = decoder_ ? decoder_->keypoints() : 0;
        c.exclusive_device = false;
#if defined(VB_WITH_GST)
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
        if (s.url.rfind("synthetic://", 0) == 0) {
            // Deterministic dev/test frames through the synthetic adapter.
            std::string e2;
            auto syn = make_synthetic_backend("{}", e2);
            return syn->create_source(s, err);
        }
#if defined(VB_WITH_GST)
        return make_gst_source(s, err);
#else
        (void)s;
        err = "cpu backend: no frame source for url (built without VB_WITH_GST)";
        return nullptr;
#endif
    }

    std::unique_ptr<InferenceContext> create_context(int index,
                                                     std::string& err) override {
        (void)index;
        (void)err;
        return std::make_unique<CpuContext>(this);
    }

    std::unique_ptr<Stage2Context> create_stage2(const Stage2Spec& spec,
                                                 std::string& err) override {
        return make_cpu_stage2(spec, err);
    }

private:
    friend class CpuContext;

    std::string model_path_, sha256_, input_name_, output_name_;
    std::vector<uint8_t> model_bytes_;  // verified bytes ORT loaded from
    std::unique_ptr<Decoder> decoder_;  // §6.11 backend.decoder (may be null)
    bool decoder_is_raw_ = false;       // §6.12 dev-mode raw passthrough
    InputSpec input_;                  // backend.input, else decoder default
    std::mutex raw_mu_;                 // guards last_raw_
    std::vector<DevTensor> last_raw_;   // dev-mode raw outputs (§6.12)
    std::vector<std::string> out_names_;  // all outputs when decoder_ is set
    OrtSession* session_ = nullptr;
    int model_w_ = 0, model_h_ = 0;
    bool transposed_ = false;
    std::vector<float> tmp_;  // transposed-decode scratch (contexts share the backend)
    std::mutex run_mu_;       // guards tmp_
    bool ok_ = false;
};

bool CpuContext::last_raw_tensors(std::vector<DevTensor>& out) {
    out = raw_;
    return !out.empty();
}

int CpuContext::infer(const FrameBuf* const* frames, size_t n, float score, float nms_th,
                      DetectionResult* out, std::string& err) {
    if (n != 1) {
        err = "cpu backend max_batch is 1";
        return -1;
    }
    std::lock_guard<std::mutex> lk(b_->run_mu_);
    if (!b_->run(*frames[0], score, nms_th, out[0], err)) return -1;
    // The backend-wide buffer is overwritten by the next context's run(), so
    // copy it while run_mu_ still pins it to this frame (§6.12).
    if (b_->decoder_is_raw_) {
        std::lock_guard<std::mutex> rk(b_->raw_mu_);
        raw_ = b_->last_raw_;
    }
    return 0;
}

}  // namespace

const OrtApi* cpu_ort_api() { return ort(); }
OrtEnv* cpu_ort_env(std::string& err) { return ort_env(err); }

std::unique_ptr<Backend> make_cpu_backend(const std::string& backend_json,
                                          std::string& err) {
    err.clear();
    auto b = std::make_unique<CpuBackend>(backend_json, err);
    if (!err.empty() || !b->ok()) return nullptr;
    return b;
}

bool cpu_effective_preprocess(const std::string& backend_json, EffectivePreprocess& out, std::string& err) {
    try {
        CpuParsedCfg pc;
        if (!parse_cpu_config(backend_json.empty() ? Json::object() : json_parse(backend_json), pc, err)) return false;
        out = EffectivePreprocess{}; out.color_order = (pc.in.color_order == ColorOrder::RGB) ? "rgb" : "bgr";
        out.divide = static_cast<double>(pc.in.divide); out.align = (pc.in.align == Align::TopLeft) ? "top_left" : "center";
        out.pad_value = 114; out.decoder_type = pc.dec; return true;
    } catch (const std::exception& e) { err = std::string("cpu backend json: ") + e.what(); return false; }
}

}  // namespace vb
