// Internal offline frame source & effective-preprocess registry (M0-PR2).
#pragma once
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include "vb/backend.h"
namespace vb {
enum class OfflineReadStatus : int { Frame = 1, Timeout = 0, Eof = -1, Error = -2, Cancelled = -3 };
struct OfflineFrame {
    FrameBuf buf; int64_t media_pts_ns = -1; uint64_t presentation_index = 0; int32_t orig_w = 0, orig_h = 0;
};
struct OfflineSourceSpec { std::string url, backend_name; int in_fd = -1, model_w = 0, model_h = 0; };
using OfflineStopCheck = std::function<bool()>;
class OfflineSource {
public:
    virtual ~OfflineSource() = default;
    virtual bool open(const OfflineStopCheck& stop_check, std::string& err) = 0;
    virtual OfflineReadStatus read(OfflineFrame& out, int timeout_ms, const OfflineStopCheck& stop_check, std::string& err) = 0;
    virtual void close() = 0;
    virtual const char* decode_path() const = 0;
    virtual const char* pts_source() const = 0;
};
struct EffectivePreprocess {
    std::string color_order = "rgb", divide_tag, align = "center", decoder_type = "yolox", model_id;
    double divide = 255.0; int pad_value = 114; bool model_sha256_null = false;
};
using OfflineSourceFactory = std::unique_ptr<OfflineSource> (*)(const OfflineSourceSpec&, std::string&);
using EffectivePreprocessFn = bool (*)(const std::string&, EffectivePreprocess&, std::string&);
bool register_offline_source(const char* name, OfflineSourceFactory fn);
std::unique_ptr<OfflineSource> create_offline_source(const OfflineSourceSpec& spec, std::string& err);
bool register_effective_preprocess(const char* name, EffectivePreprocessFn fn);
bool inspect_effective_preprocess(const std::string& name, const std::string& json, EffectivePreprocess& out, std::string& err);
std::unique_ptr<OfflineSource> make_synthetic_offline_source(const OfflineSourceSpec&, std::string&);
bool synthetic_offline_url_ok(const std::string& url, std::string& err);
bool validate_synthetic_backend_json(const std::string& json, std::string& dec_out, std::string& err, bool offline_strict = false);
#if defined(VB_WITH_GST)
std::unique_ptr<OfflineSource> make_cpu_gst_offline_source(const OfflineSourceSpec&, std::string&);
#endif
}  // namespace vb
