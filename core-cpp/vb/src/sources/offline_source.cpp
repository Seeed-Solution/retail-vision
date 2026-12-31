// Offline source & effective-preprocess registries (M0-PR2).
#include "sources/offline_source.h"
#include <map>
#include <mutex>
#include "vb/json.h"
namespace vb {
namespace {
std::mutex& reg_mu() { static std::mutex m; return m; }
auto& src_reg() { static std::map<std::string, OfflineSourceFactory> r; return r; }
auto& prep_reg() { static std::map<std::string, EffectivePreprocessFn> r; return r; }
std::unique_ptr<OfflineSource> make_cpu_offline(const OfflineSourceSpec& s, std::string& err) {
    if (s.url.rfind("synthetic://", 0) == 0) return make_synthetic_offline_source(s, err);
    if (s.url.rfind("file://", 0) != 0) { err = "cpu offline supports file:// or synthetic://"; return nullptr; }
#if defined(VB_WITH_GST)
    return make_cpu_gst_offline_source(s, err);
#else
    err = "cpu offline file:// requires VB_WITH_GST=ON"; return nullptr;
#endif
}
bool syn_prep(const std::string& json, EffectivePreprocess& out, std::string& err) {
    out = EffectivePreprocess{}; out.decoder_type = "synthetic"; out.model_id = "synthetic"; out.model_sha256_null = true;
    try {
        if (!json.empty()) {
            Json j = json_parse(json);
            if (auto d = j.find("decoder"); d != j.end() && !d->is_null()) {
                if (!d->is_object()) { err = "decoder must be object"; return false; }
                if (auto t = d->find("type"); t != d->end() && !t->is_null()) {
                    if (!t->is_string()) { err = "decoder.type must be string"; return false; }
                    out.decoder_type = t->get<std::string>();
                }
            }
        }
        return true;
    } catch (const std::exception& e) { err = e.what(); return false; }
}
const bool kReg = [] {
    register_offline_source("synthetic", &make_synthetic_offline_source);
    register_offline_source("cpu", &make_cpu_offline);
    register_effective_preprocess("synthetic", &syn_prep);
    return true;
}();
}  // namespace
bool register_offline_source(const char* n, OfflineSourceFactory f) {
    if (!n || !*n || !f) return false; std::lock_guard<std::mutex> lk(reg_mu()); return src_reg().emplace(n, f).second;
}
std::unique_ptr<OfflineSource> create_offline_source(const OfflineSourceSpec& s, std::string& err) {
    OfflineSourceFactory f = nullptr;
    { std::lock_guard<std::mutex> lk(reg_mu()); if (auto it = src_reg().find(s.backend_name); it != src_reg().end()) f = it->second; }
    if (!f) { err = "no offline source for backend: " + s.backend_name; return nullptr; }
    return f(s, err);
}
bool register_effective_preprocess(const char* n, EffectivePreprocessFn f) {
    if (!n || !*n || !f) return false; std::lock_guard<std::mutex> lk(reg_mu()); return prep_reg().emplace(n, f).second;
}
bool inspect_effective_preprocess(const std::string& n, const std::string& j, EffectivePreprocess& o, std::string& err) {
    EffectivePreprocessFn f = nullptr;
    { std::lock_guard<std::mutex> lk(reg_mu()); if (auto it = prep_reg().find(n); it != prep_reg().end()) f = it->second; }
    if (!f) { err = "no effective preprocess for backend: " + n; return false; }
    return f(j, o, err);
}
}  // namespace vb
